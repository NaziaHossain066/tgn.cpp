#!/usr/bin/env python3
"""TGB dataset -> TGUF, with bounded memory (--mem_gb) for large datasets.

Link-prediction datasets (tgbl-*) are converted from TGB's processed files, one file at a time, without
TGB's loader:
  ml_<name>.pkl          edges (u, i, ts): unpickled with its column arrays memory-mapped from the file
  ml_<name>_edge.pkl     edge features: memory-mapped, read batch by batch
  <name>_val_ns.pkl      evaluation negatives {(src, dst, t): array}: streamed in two processes (val and
  <name>_test_ns.pkl     test in parallel) into compact on-disk tables, then looked up batch by batch
If the processed files are missing, TGB downloads and preprocesses the dataset first, in a separate
process whose memory is released before the conversion starts. Node-property datasets (tgbn-*) are read
with TGB's loader, as before, and written in batches.

Output is the same as the original converter: same schema (splits from TGB's timestamp quantiles,
negatives_per_edge = the smallest number of negatives over all evaluation queries, negatives from the
first validation edge on, -1 rows before it) and the same batches.

  python tgb_to_tguf.py --name tgbl-wiki --output data/tgbl-wiki.tguf
  python tgb_to_tguf.py --name tgbl-gdelt --input_dir /scratch/$USER/tgb/tgbl_gdelt --output /scratch/$USER/tguf/ \
         --mem_gb 32 --threads 8 --processes 2
"""
import argparse
import multiprocessing as mp
import os
import pickle
import shutil
import sys
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
cpath= os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,cpath)
try:
    import lazy_pickle as lazy_pickle  # noqa: E402  (must sit next to this script)
except ImportError:
    raise SystemExit(f"lazy_pickle.py not found next to {os.path.abspath(__file__)}: copy it into that folder")
if not all(hasattr(lazy_pickle, f) for f in ("lazy_load", "iter_dict_items", "load_columns")):
    raise SystemExit(f"{lazy_pickle.__file__} is not the expected helper (no lazy_load/iter_dict_items): replace it")

GB = 1 << 30


# ----------------------------------------------------------------------------- memory
def anon_rss():
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("RssAnon:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def default_mem_gb():
    for v in ("SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU"):
        if os.environ.get(v):
            mb = int(os.environ[v]) * (int(os.environ.get("SLURM_CPUS_ON_NODE", "1")) if v.endswith("CPU") else 1)
            return 0.8 * mb / 1024
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return 0.8 * int(line.split()[1]) / (1 << 20)
    except OSError:
        pass
    return 16.0


class Mem:
    def __init__(self, budget):
        self.budget, self.peak = int(budget), 0
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            time.sleep(0.2)
            self.peak = max(self.peak, anon_rss())

    def avail(self):
        return max(64 << 20, self.budget - anon_rss())


def log(msg):
    print(f"{time.strftime('%H:%M:%S')}  {msg}", flush=True)


def chunks(n, size):
    size = max(1, int(size))
    return [(i, min(i + size, n)) for i in range(0, n, size)]


# ----------------------------------------------------------------------------- locating TGB files
def tgb_paths(name, root, folder=None):
    try:
        from tgb.utils.info import DATA_VERSION_DICT
    except ImportError:
        DATA_VERSION_DICT = {}
    folder = folder or os.path.join(root, name.replace("-", "_"))
    ver = DATA_VERSION_DICT.get(name, 1)
    sfx = f"_v{ver}" if ver > 1 else ""

    def pick(*cands):
        for c in cands:
            p = os.path.join(folder, c)
            if os.path.exists(p):
                return p
        return os.path.join(folder, cands[0])

    return {
        "folder": folder,
        "df": pick(f"ml_{name}{sfx}.pkl", f"ml_{name}.pkl"),
        "edge": pick(f"ml_{name}_edge{sfx}.pkl", f"ml_{name}_edge.pkl"),
        "val_ns": pick(f"{name}_val_ns{sfx}.pkl", f"{name}_val_ns.pkl"),
        "test_ns": pick(f"{name}_test_ns{sfx}.pkl", f"{name}_test_ns.pkl"),
    }


def _download(name, root):
    import tgb.linkproppred.dataset as D
    from tgb.linkproppred.dataset import LinkPropPredDataset
    try:
        import tgb_custom
        tgb_custom.register(name)
    except Exception:
        pass
    D.PROJ_DIR = ""
    ds = LinkPropPredDataset(name=name, root=root, preprocess=True)
    ds.load_val_ns()
    ds.load_test_ns()


def ensure_downloaded(name, root, input_dir=None):
    p = tgb_paths(name, root, input_dir)
    if all(os.path.exists(p[k]) for k in ("df", "val_ns", "test_ns")):
        return p
    if input_dir:
        missing = [p[k] for k in ("df", "val_ns", "test_ns") if not os.path.exists(p[k])]
        raise SystemExit(f"--input_dir {input_dir}: missing TGB files {missing} (nothing is downloaded with --input_dir)")
    log(f"{name}: processed files not found in {p['folder']}: letting TGB download and preprocess it "
        f"(in a separate process; this step uses TGB's own memory)")
    pr = mp.get_context("spawn").Process(target=_download, args=(name, root))
    pr.start()
    pr.join()
    if pr.exitcode != 0:
        raise SystemExit(f"TGB download/preprocess of {name} failed (exit code {pr.exitcode})")
    p = tgb_paths(name, root)
    missing = [p[k] for k in ("df", "val_ns", "test_ns") if not os.path.exists(p[k])]
    if missing:
        raise SystemExit(f"after TGB's preprocessing these files are still missing: {missing}")
    return p


# ----------------------------------------------------------------------------- splits (TGB's formula)
def _np_lerp(a, b, t):
    diff = b - a
    return (b - diff * (1 - t)) if t >= 0.5 else (a + diff * t)


def split_starts(ts):
    """val_start, test_start = first index of TGB's val / test masks (generate_splits, 70/15/15 quantiles)."""
    n = len(ts)
    sorted_ = all(bool(np.all(ts[i0 + 1:i1] >= ts[i0:i1 - 1])) and (i0 == 0 or ts[i0] >= ts[i0 - 1])
                  for i0, i1 in chunks(n, 20_000_000))
    if sorted_:
        cuts = []
        for q in (0.70, 0.85):                      # np.quantile(ts, q), linear method, without a copy
            v = np.float64(q) * (n - 1)
            lo = int(np.floor(v))
            hi = min(lo + 1, n - 1)
            cuts.append(float(_np_lerp(ts[lo], ts[hi], v - lo)))
        vt, tt = cuts
        a = int(np.searchsorted(ts, vt, side="right"))      # first edge with t > vt
        b = int(np.searchsorted(ts, tt, side="right"))      # first edge with t > tt
        # np.argmax of an all-False mask is 0, as in the original converter
        return (a if a < b else 0), (b if b < n else 0), vt, tt
    log("timestamps are not sorted: computing TGB's quantiles on a copy")
    vt, tt = np.quantile(np.asarray(ts), [0.70, 0.85])
    first = lambda m: next((i0 + int(np.argmax(m(ts[i0:i1]))) for i0, i1 in chunks(n, 20_000_000)
                            if m(ts[i0:i1]).any()), 0)
    return first(lambda x: (x > vt) & (x <= tt)), first(lambda x: x > tt), vt, tt


# ----------------------------------------------------------------------------- negatives: pass 1 (per split process)
def _ns_pass1(path, out_dir, split, budget):
    """Read one *_ns.pkl dict (fully with C pickle when it fits, else streamed) into on-disk tables:
    keys (src, dst, t), offsets, flat negative ids. Writes <split>_meta.npy = [n_items, min_len, max_len]."""
    def write(items_iter):
        fk = open(os.path.join(out_dir, f"{split}_keys.bin"), "wb")
        fo = open(os.path.join(out_dir, f"{split}_off.bin"), "wb")
        fn = open(os.path.join(out_dir, f"{split}_neg.bin"), "wb")
        n, pos, lmin, lmax = 0, 0, None, 0
        fo.write(np.zeros(1, np.int64).tobytes())
        KT = np.dtype([("s", "<i8"), ("d", "<i8"), ("t", "<f8")])
        for items in items_iter:
            k = np.empty(len(items), KT)
            lens = np.empty(len(items), np.int64)
            negs = []
            for j, (key, v) in enumerate(items):
                k[j] = (int(key[0]), int(key[1]), float(key[2]))
                v = np.asarray(v)
                lens[j] = len(v)
                negs.append(v.astype(np.int64, copy=False))
            fk.write(k.tobytes())
            fn.write(np.concatenate(negs).tobytes() if negs else b"")
            fo.write((pos + np.cumsum(lens)).tobytes())
            pos += int(lens.sum())
            n += len(items)
            if len(lens):
                lmin = int(lens.min()) if lmin is None else min(lmin, int(lens.min()))
                lmax = max(lmax, int(lens.max()))
        for f in (fk, fo, fn):
            f.close()
        np.save(os.path.join(out_dir, f"{split}_meta.npy"), np.array([n, lmin or 0, lmax], np.int64))

    size = os.path.getsize(path)
    if size * 6 < budget:                      # whole dict fits: C unpickler is ~50x faster
        with open(path, "rb") as f:
            d = pickle.load(f)
        items = list(d.items())
        del d
        write(items[i:i + 200_000] for i in range(0, len(items), 200_000))
    else:
        write(lazy_pickle.iter_dict_items(path, batch=20_000))


class NegTable:
    """Lookup of evaluation negatives by (src, dst, t), backed by the pass-1 files (memory-mapped)."""

    def __init__(self, out_dir, splits):
        KT = np.dtype([("s", "<i8"), ("d", "<i8"), ("t", "<f8")])
        keys, offs, negs, bases = [], [], [], []
        self.lmin, self.lmax, total = None, 0, 0
        for sp in splits:
            n, lmin, lmax = np.load(os.path.join(out_dir, f"{sp}_meta.npy"))
            if n == 0:
                continue
            keys.append(np.memmap(os.path.join(out_dir, f"{sp}_keys.bin"), KT, "r", shape=(int(n),)))
            offs.append(np.memmap(os.path.join(out_dir, f"{sp}_off.bin"), np.int64, "r", shape=(int(n) + 1,)))
            negs.append(os.path.join(out_dir, f"{sp}_neg.bin"))
            self.lmin = int(lmin) if self.lmin is None else min(self.lmin, int(lmin))
            self.lmax = max(self.lmax, int(lmax))
            total += int(n)
        self.parts = list(zip(keys, offs, negs))
        # one sorted index over both splits: key -> (part, item)
        allk = np.concatenate([np.asarray(k) for k in keys]) if keys else np.zeros(0, KT)
        self.part_of = np.concatenate([np.full(len(k), i, np.int8) for i, k in enumerate(keys)]) if keys else np.zeros(0, np.int8)
        self.item_of = np.concatenate([np.arange(len(k)) for k in keys]) if keys else np.zeros(0, np.int64)
        o = np.argsort(allk, kind="stable")
        # TGB queries a dict; if the same key is in both splits, the lookup of each split uses its own file.
        self.keys, self.part_of, self.item_of = allk[o], self.part_of[o], self.item_of[o]
        self.neg_maps = [np.memmap(p, np.int64, "r") for p in negs]

    def lookup(self, s, d, t, n_neg, split_part):
        """(len(s), n_neg) int64: the first n_neg negatives of each query (key must exist in split_part)."""
        KT = self.keys.dtype
        q = np.empty(len(s), KT)
        q["s"], q["d"], q["t"] = s, d, np.asarray(t, np.float64)
        lo = np.searchsorted(self.keys, q, side="left")
        hi = np.searchsorted(self.keys, q, side="right")
        out = np.empty((len(s), n_neg), np.int64)
        # usually one match; if the key is in both files, use the one of this query's split
        idx = lo.copy()
        multi = np.flatnonzero(hi - lo > 1)
        for r in multi:
            for c in range(lo[r], hi[r]):
                if self.part_of[c] == split_part[r]:
                    idx[r] = c
                    break
        found = (lo < len(self.keys)) & (hi > lo)
        if not found.all():
            r = int(np.flatnonzero(~found)[0])
            raise KeyError(f"no negatives for query ({s[r]}, {d[r]}, {t[r]}) in the TGB ns files")
        parts, items = self.part_of[idx], self.item_of[idx]
        for p in np.unique(parts):
            m = parts == p
            off = np.asarray(self.parts[p][1][items[m]])
            out[m] = self.neg_maps[p][off[:, None] + np.arange(n_neg)[None, :]]
        return out


# ----------------------------------------------------------------------------- main conversion
def convert_link(args, mem):
    import tguf
    p = ensure_downloaded(args.name, args.root, args.input_dir)
    t0 = time.time()

    log(f"edges: {p['df']} (columns memory-mapped)")
    try:        # column arrays straight from the pickle: works whichever pandas version wrote / reads it
        cols = lazy_pickle.load_columns(p["df"])
    except Exception as e:
        log(f"  could not read the columns directly ({e}); trying pandas")
        df = lazy_pickle.lazy_load(p["df"])
        cols = {c: df[c].to_numpy() for c in df.columns}
    missing = [c for c in ("u", "i", "ts") if c not in cols]
    if missing:
        raise SystemExit(f"{p['df']}: no column(s) {missing} (found {list(cols)})")
    src, dst, ts = cols["u"], cols["i"], cols["ts"]
    n_edges = len(src)
    ef = lazy_pickle.lazy_load(p["edge"]) if os.path.exists(p["edge"]) else None
    if ef is not None:
        ef = ef.reshape(ef.shape[0], -1)
        if ef.shape[0] != n_edges:
            raise SystemExit(f"{p['edge']} has {ef.shape[0]} rows for {n_edges} edges")
    m_dim = ef.shape[1] if ef is not None else 0
    log(f"{n_edges:,} edges, edge features {None if ef is None else ef.shape}, memory {anon_rss() / GB:.2f} GB")

    val_start, test_start, vt, tt = split_starts(ts)
    log(f"TGB splits: val from edge {val_start:,} (t > {vt:.0f}), test from edge {test_start:,} (t > {tt:.0f})")

    tmp = tempfile.mkdtemp(prefix="tgb2tguf_", dir=args.tmp_dir)
    try:
        ctx = mp.get_context("spawn")
        per_proc = 400 << 20                              # interpreter + numpy + one streamed batch of items
        avail = mem.avail()
        parallel = args.processes >= 2 and avail >= 2 * per_proc + (256 << 20)
        share = (avail / 2 if parallel else avail) * 0.8   # what one reader may use (decides fast vs streamed)
        log(f"negatives pass 1: reading the val and test ns files "
            f"{'in two parallel processes' if parallel else ('one after the other' + ('' if args.processes < 2 else ' (budget too small for two processes)'))}")
        jobs = [(p[f"{sp}_ns"], tmp, sp, share) for sp in ("val", "test")]
        groups = [jobs] if parallel else [[j] for j in jobs]
        for g in groups:
            procs = [ctx.Process(target=_ns_pass1, args=j) for j in g]
            for pr in procs:
                pr.start()
            for pr in procs:
                pr.join()
                if pr.exitcode != 0:
                    raise SystemExit(f"reading negatives failed (exit code {pr.exitcode})")
        table = NegTable(tmp, ("val", "test"))
        n_neg = table.lmin or 0
        log(f"negatives: {len(table.keys):,} queries, {table.lmin}..{table.lmax} per query -> negatives_per_edge = {n_neg}")

        neg_start_e_id = val_start if n_neg > 0 else 0
        schema = tguf.TGUFSchema(
            path=str(args.output), edge_capacity=n_edges, msg_dim=m_dim, label_dim=0, label_capacity=0,
            negatives_per_edge=n_neg, negatives_start_e_id=neg_start_e_id,
            val_start=val_start, test_start=test_start)
        builder = tguf.TGUFBuilder(schema)

        per_edge = 3 * 8 + m_dim * (4 + (ef.dtype.itemsize if ef is not None else 0)) + n_neg * 8 * 2 + 64
        bs = args.batch_size or int(min(1 << 20, max(1024, mem.avail() * 0.5 / (args.threads + 2) / per_edge)))
        parts = chunks(n_edges, bs)
        log(f"writing {len(parts)} batches of up to {bs:,} edges with {args.threads} preparation threads")

        def prep(rng):
            i, end = rng
            msg = (np.ascontiguousarray(ef[i:end], dtype=np.float32) if ef is not None
                   else np.zeros((end - i, 0), np.float32))
            neg = None
            if n_neg > 0:
                neg = np.full((end - i, n_neg), -1, np.int64)
                lo = max(i, val_start)
                if lo < end:
                    sl = slice(lo, end)
                    split_part = np.where(np.arange(lo, end) >= test_start, 1, 0).astype(np.int8)
                    neg[lo - i:] = table.lookup(np.asarray(src[sl]), np.asarray(dst[sl]), np.asarray(ts[sl]),
                                                n_neg, split_part)
            return tguf.Batch(src=np.ascontiguousarray(src[i:end], dtype="int64"),
                              dst=np.ascontiguousarray(dst[i:end], dtype="int64"),
                              time=np.ascontiguousarray(ts[i:end], dtype="int64"),
                              msg=msg, neg_dst=neg)

        done, last = 0, time.time()
        with ThreadPoolExecutor(max_workers=args.threads) as ex:
            q = deque()
            it = iter(parts)
            for rng in it:
                q.append(ex.submit(prep, rng))
                if len(q) > args.threads:
                    builder.append_edges(q.popleft().result())
                    done = min(n_edges, done + bs)
                    if time.time() - last > 10:
                        log(f"  {done:,}/{n_edges:,} edges ({done / n_edges:.0%}), memory {anon_rss() / GB:.2f} GB")
                        last = time.time()
            while q:
                builder.append_edges(q.popleft().result())
        builder.finalize()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log(f"done: {args.output} in {time.time() - t0:.0f}s, peak memory {mem.peak / GB:.2f} GB of {mem.budget / GB:.1f} GB")


def convert_node(args, mem):
    """tgbn-*: TGB's loader (as before), written in batches; labels built without Python row lists."""
    import tguf
    from tgb.nodeproppred.dataset import NodePropPredDataset
    log(f"Downloading/loading {args.name} with TGB...")
    import tgb.nodeproppred.dataset as ND
    if args.input_dir or os.environ.get("TGB_ROOT") or args.root_given:
        ND.PROJ_DIR = ""                       # use the given folder as is
        root = os.path.dirname(args.input_dir.rstrip("/")) if args.input_dir else args.root
        ds = NodePropPredDataset(name=args.name, root=root)
    else:
        ds = NodePropPredDataset(name=args.name)
    data = ds.full_data
    src, dst, ts = data["sources"], data["destinations"], data["timestamps"]
    ef = data["edge_feat"]
    m_dim = ef.shape[1] if ef is not None else 0
    n_edges = len(src)

    lab = data["node_label_dict"]
    n_labels = sum(len(v) for v in lab.values())
    l_dim = len(next(iter(next(iter(lab.values())).values()))) if n_labels else 0
    lt = np.empty(n_labels, np.int64); ln = np.empty(n_labels, np.int64); ly = np.empty((n_labels, l_dim), np.float32)
    r = 0
    for t, node_dict in lab.items():
        for node_id, y in node_dict.items():
            lt[r], ln[r], ly[r] = t, node_id, y
            r += 1

    val_start, test_start = int(np.argmax(ds.val_mask)), int(np.argmax(ds.test_mask))
    schema = tguf.TGUFSchema(path=str(args.output), edge_capacity=n_edges, msg_dim=m_dim, label_dim=l_dim,
                             label_capacity=n_labels, negatives_per_edge=0, negatives_start_e_id=0,
                             val_start=val_start, test_start=test_start)
    builder = tguf.TGUFBuilder(schema)
    bs = args.batch_size or 16384
    for i in range(0, n_edges, bs):
        end = i + bs
        builder.append_edges(tguf.Batch(
            src=np.ascontiguousarray(src[i:end], dtype="int64"), dst=np.ascontiguousarray(dst[i:end], dtype="int64"),
            time=np.ascontiguousarray(ts[i:end], dtype="int64"),
            msg=(np.ascontiguousarray(ef[i:end], dtype="float32") if ef is not None else np.zeros((len(src[i:end]), 0), np.float32)),
            neg_dst=None))
    for i in range(0, n_labels, bs):
        builder.append_labels(time=lt[i:i + bs], n_id=ln[i:i + bs], target=ly[i:i + bs])
    builder.finalize()
    log(f"done: {args.output}, peak memory {mem.peak / GB:.2f} GB")


def main():
    ap = argparse.ArgumentParser(description="TGB dataset -> TGUF with bounded memory",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--name", type=str, required=True, help="TGB dataset (e.g., tgbl-wiki)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--input_dir", type=str, default=None,
                     help="local folder of this dataset's TGB files (ml_<name>.pkl, ml_<name>_edge.pkl, "
                          "<name>_val_ns.pkl, <name>_test_ns.pkl); read as is, never downloaded")
    src.add_argument("--root", type=str, default=None,
                     help="TGB datasets folder holding <name with _>/ (default: $TGB_ROOT, else TGB's "
                          "<PROJ_DIR>/datasets); downloaded there if missing")
    ap.add_argument("--output", type=Path, required=True,
                    help="output .tguf file, or an existing/trailing-slash folder to write <name>.tguf into")
    ap.add_argument("--mem_gb", type=float, default=None, help="memory budget in GB (default: 80%% of Slurm/available RAM)")
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1),
                    help="threads preparing batches (reading features, looking up negatives)")
    ap.add_argument("--processes", type=int, default=2,
                    help="processes reading the val/test negative files (1 = one after the other, 2 = in "
                         "parallel when the budget allows; each file is read by one process)")
    ap.add_argument("--batch_size", type=int, default=0, help="edges per batch (0 = from the memory budget)")
    ap.add_argument("--tmp_dir", type=str, default=None, help="scratch for the negatives tables ($SLURM_TMPDIR is fastest)")
    ap.add_argument("--workers", type=int, default=None, help=argparse.SUPPRESS)      # old name of --threads
    args = ap.parse_args()
    if args.workers is not None:
        args.threads = args.workers

    args.root_given = args.root is not None
    if args.input_dir:
        args.input_dir = os.path.abspath(os.path.expanduser(args.input_dir))
        if not os.path.isdir(args.input_dir):
            raise SystemExit(f"--input_dir {args.input_dir} is not a folder")
        args.root = os.path.dirname(args.input_dir)
    elif args.root is None:
        if os.environ.get("TGB_ROOT"):
            args.root = os.environ["TGB_ROOT"]
        else:
            from tgb.utils.info import PROJ_DIR
            args.root = os.path.join(PROJ_DIR, "datasets")
    args.root = os.path.abspath(os.path.expanduser(args.root))
    if args.output.is_dir() or str(args.output).endswith(os.sep):
        args.output = args.output / f"{args.name}.tguf"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mem = Mem((args.mem_gb or default_mem_gb()) * GB)
    log(f"{args.name}: {args.input_dir or os.path.join(args.root, args.name.replace('-', '_'))} -> {args.output}  "
        f"(budget {mem.budget / GB:.1f} GB, {args.threads} threads, {args.processes} processes)")

    ok = False
    try:
        if args.name.startswith("tgbl-"):
            convert_link(args, mem)
        elif args.name.startswith("tgbn-"):
            convert_node(args, mem)
        else:
            raise SystemExit(f"Unsupported tgb dataset: {args.name}")
        ok = True
    finally:
        if not ok and args.output.exists():
            log(f"conversion failed: removing the partial {args.output}")
            if args.output.is_dir():
                shutil.rmtree(args.output, ignore_errors=True)
            else:
                args.output.unlink()


if __name__ == "__main__":
    main()