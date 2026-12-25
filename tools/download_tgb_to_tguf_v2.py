import argparse
import os
import pickle
import platform
import queue
import subprocess
import struct
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from tgb.linkproppred.dataset import LinkPropPredDataset
from tgb.linkproppred.negative_sampler import NegativeEdgeSampler
from tgb.nodeproppred.dataset import NodePropPredDataset
from tgb.utils.info import DATA_VERSION_DICT, PROJ_DIR
from tgb.utils.utils import load_pkl
from tqdm import tqdm

import tguf

parser = argparse.ArgumentParser(
    description="Download TGB dataset directly to TGUF",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument(
    "--name", type=str, required=True, help="TGB dataset (e.g., tgbl-wiki)"
)
parser.add_argument("--output", type=Path, required=True, help="Output .tguf path")
parser.add_argument(
    "--chunk_mb",
    type=int,
    default=256,
    help="Size of each chunk streamed to the builder, in MiB (bounds the working memory)",
)
parser.add_argument(
    "--test",
    action="store_true",
    help="Verify the written .tguf against the TGB source after conversion",
)
parser.add_argument(
    "--test_samples",
    type=int,
    default=10000,
    help="Rows sampled for the msg, negatives and label checks in --test mode",
)
parser.add_argument(
    "--neg_loader",
    choices=["stream", "dict"],
    default="stream",
    help="stream: read the evaluation pickles entry by entry (lowest memory); "
    "dict: load one split's pickle at a time with TGB (faster, needs ~1 split in RAM)",
)
parser.add_argument(
    "--neg_workers",
    type=int,
    default=2,
    help="Processes reading the val and test negatives in parallel (stream loader; 1 = sequential)",
)
parser.add_argument(
    "--loader",
    choices=["stream", "tgb"],
    default="stream",
    help="stream: low-memory loading for every dataset (TGB's processed pickles "
    "memory-mapped; tgbn-token/reddit straight from CSV); "
    "tgb: TGB's own dataset classes, everything in RAM (the old behaviour)",
)
parser.add_argument(
    "--csv_rows",
    type=int,
    default=1_000_000,
    help="CSV rows read per chunk by the streaming node loader",
)
parser.add_argument(
    "--log_dir",
    type=Path,
    default=Path("logs"),
    help="Directory for the run log <dataset>_<YYYYmmdd-HHMMSS>.log and its .json profile",
)
parser.add_argument(
    "--log_json",
    type=Path,
    default=None,
    help="Write the JSON profile here instead of next to the log file",
)
parser.add_argument(
    "--mem_interval",
    type=float,
    default=0.05,
    help="Seconds between memory samples taken by the profiler",
)


def main() -> None:
    args = parser.parse_args()

    stamp = time.strftime("%Y%m%d-%H%M%S")
    log_path = args.log_dir / f"{args.name}_{stamp}.log"
    if args.log_json is None:
        args.log_json = log_path.with_suffix(".json")

    with TeeLog(log_path):
        print(f"Run started  : {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
        print(f"Command      : {' '.join(sys.argv)}")
        print(f"Host         : {platform.node()} ({platform.system()} {platform.release()}), "
              f"Python {platform.python_version()}, numpy {np.__version__}")
        print(f"Dataset      : {args.name} -> {args.output}")
        print(f"Log file     : {log_path}\n")

        prof = StepProfiler(interval=args.mem_interval)
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            convert(args, prof)
        except BaseException:
            prof.failed = True
            traceback.print_exc()  # goes into the log before it closes
        finally:
            prof.close()
            prof.report(args.log_json)
            print(f"Run finished : {time.strftime('%Y-%m-%d %H:%M:%S %Z')} "
                  f"({'FAILED' if prof.failed else 'OK'})")
    print(f"Log written to {log_path}")
    if prof.failed:
        sys.exit(1)


class TeeLog:
    """Copies everything written to stdout and stderr into a log file, while it
    still shows on the terminal. Works at the file-descriptor level, so the C++
    builder's log lines are captured too. tqdm redraws (carriage returns) are
    collapsed so the log keeps only each progress bar's final state."""

    def __init__(self, path: Path):
        self.path = path

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.path, "w", encoding="utf-8", errors="replace")
        sys.stdout.flush()
        sys.stderr.flush()
        self.saved = (os.dup(1), os.dup(2))
        r, w = os.pipe()
        os.dup2(w, 1)
        os.dup2(w, 2)
        os.close(w)
        self.reader = threading.Thread(target=self._pump, args=(r,), daemon=True)
        self.reader.start()
        return self

    def _pump(self, r: int) -> None:
        term = self.saved[0]
        line = b""
        while True:
            data = os.read(r, 65536)
            if not data:
                break
            os.write(term, data)
            line += data
            *done, line = line.split(b"\n")
            for ln in done:
                self.file.write(ln.rsplit(b"\r", 1)[-1].decode("utf-8", "replace") + "\n")
            self.file.flush()
        if line:
            self.file.write(line.rsplit(b"\r", 1)[-1].decode("utf-8", "replace") + "\n")
        os.close(r)

    def __exit__(self, *exc):
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(self.saved[0], 1)  # closes the pipe's write end, so _pump sees EOF
        os.dup2(self.saved[1], 2)
        self.reader.join()
        for fd in self.saved:
            os.close(fd)
        self.file.close()
        return False


def convert(args, prof: "StepProfiler") -> None:
    chunk_bytes = args.chunk_mb << 20
    is_link = args.name.startswith("tgbl-")

    with prof.step("load dataset"):
        source = open_source(args)
    if isinstance(source, CsvNodeSource):
        with prof.step("edges: scan CSV (ids, timestamps)"):
            source.scan()
    n_edges, m_dim = source.n_edges, source.m_dim
    val_start, test_start = source.val_start, source.test_start
    print(f"{type(source).__name__}: {n_edges} edges, msg_dim {m_dim}, "
          f"val_start {val_start}, test_start {test_start}")

    # ---- Negatives (link prediction) ------------------------------------
    streamed = is_link and args.neg_loader == "stream"
    neg, n_neg = None, 0
    if is_link:
        NegativeEdgeSampler(dataset_name=args.name)  # makes TGB fetch the pickles if missing
        neg = StreamedNegatives(args.name) if streamed else NegativeStream(args.name)
        if streamed:
            # One pass over each split's pickle, val and test in parallel workers:
            # negatives go to a temporary file per split, copied in after finalize.
            ranges = {"val": (val_start, test_start), "test": (test_start, n_edges)}
            tmp_dir = args.output.parent
            with prof.step(f"negatives: read val+test ({args.neg_workers} workers)"):
                n_neg = neg.prefetch(ranges, source.keys, tmp_dir, args.output.name,
                                     args.neg_workers)
        else:
            for split in ("val", "test"):
                with prof.step(f"negatives: count {split}"):
                    n_neg = neg.min_count(split, n_neg)
        print(f"Negatives per evaluation edge: {n_neg} (minimum over val and test)")
    neg_start_e_id = val_start if is_link else 0

    # ---- Labels (node prediction): count only, stream later ---------------
    labels = source.labels
    n_labels, l_dim = 0, 0
    if labels is not None:
        with prof.step("labels: count"):
            n_labels, l_dim = labels.count()

    try:
        with prof.step("builder: create file"):
            schema = tguf.TGUFSchema(
                path=str(args.output),
                edge_capacity=n_edges,
                msg_dim=m_dim,
                label_dim=l_dim,
                label_capacity=n_labels,
                negatives_per_edge=n_neg,
                negatives_start_e_id=neg_start_e_id,
                val_start=val_start,
                test_start=test_start,
            )
            builder = tguf.TGUFBuilder(schema)

        no_negs = np.empty((0, n_neg), dtype=np.int64)  # rows without negatives

        def write_edges(lo: int, hi: int, split: str | None, desc: str) -> None:
            row_bytes = 24 + 4 * m_dim + (8 * n_neg if split else 0)
            step = max(1, chunk_bytes // row_bytes)
            buf = np.empty((min(step, hi - lo), n_neg), dtype=np.int64) if split else None
            with tqdm(total=hi - lo, desc=desc, unit="edge", unit_scale=True) as pbar:
                for _, c_src, c_dst, c_t, c_msg in source.chunks(step, lo, hi):
                    negs = None
                    if is_link:
                        negs = no_negs
                        if split:
                            negs = buf[: len(c_src)]
                            neg.fill(split, c_src, c_dst, c_t, negs)
                    builder.append_edges(tguf.Batch(
                        src=c_src, dst=c_dst, time=c_t, msg=c_msg, neg_dst=negs))
                    pbar.update(len(c_src))

        if is_link and not streamed:
            with prof.step("edges: train"):
                write_edges(0, val_start, None, "Edges (train)")
            for split, lo, hi in (("val", val_start, test_start), ("test", test_start, n_edges)):
                with prof.step(f"negatives: load {split} set"):
                    neg.load(split)
                with prof.step(f"edges+negatives: {split}"):
                    write_edges(lo, hi, split, f"Edges+negatives ({split})")
                with prof.step(f"negatives: free {split} set"):
                    neg.free(split)
        else:
            # Streamed negatives are scattered into the finished file below.
            with prof.step("edges: all"):
                write_edges(0, n_edges, None, "Edges")

        if n_labels:
            with prof.step("labels: append"):
                rows = max(1, chunk_bytes // (16 + 4 * l_dim))
                with tqdm(total=n_labels, desc="Labels", unit="label", unit_scale=True) as pbar:
                    for t_c, id_c, y_c in labels.chunks(rows):
                        builder.append_labels(n_id=id_c, time=t_c, target=y_c)
                        pbar.update(len(id_c))

        with prof.step("builder: finalize (msync)"):
            builder.finalize()
            del builder

        if streamed:
            with prof.step("negatives: copy into file"):
                neg.copy_into(args.output, read_tguf_header(args.output), chunk_bytes)
        print(f"Download complete: {args.output}")
    except BaseException:
        # Do not leave a half-written file that looks like a valid dataset.
        args.output.unlink(missing_ok=True)
        prof.failed = True
        if streamed:
            neg.cleanup()
        raise

    prof.info["dataset"] = args.name
    prof.info["loader"] = type(source).__name__
    prof.info["edges"] = n_edges
    prof.info["labels"] = n_labels
    prof.info["negatives_per_edge"] = n_neg
    prof.info["file_size_gib"] = round(args.output.stat().st_size / 2**30, 3)

    if args.test:
        with prof.step("test (verify file)", counts_in_total=False):
            ok = verify_tguf(
                path=args.output,
                n_edges=n_edges,
                m_dim=m_dim,
                edge_chunks=lambda: source.chunks(max(1, chunk_bytes // (24 + 4 * m_dim))),
                n_neg=n_neg,
                neg_start_e_id=neg_start_e_id,
                neg_lookup=(lambda idx: neg.lookup(idx, source.keys, val_start, test_start, n_edges, n_neg))
                if is_link else None,
                n_labels=n_labels,
                l_dim=l_dim,
                label_chunks=(lambda: labels.chunks(max(1, chunk_bytes // (16 + 4 * l_dim))))
                if n_labels else None,
                val_start=val_start,
                test_start=test_start,
                n_samples=args.test_samples,
            )
        prof.info["test"] = "PASSED" if ok else "FAILED"
        prof.failed = not ok


# ---------------------------------------------------------------------------
# Edge sources. Each gives n_edges, m_dim, val_start, test_start, labels and
#   chunks(rows, lo, hi) -> (row, src i64, dst i64, time i64, msg f32) chunks
#   keys(lo, hi)        -> (src, dst, time) int64 for rows [lo, hi) (link only)
# with exactly the values TGB's own dataset classes would give.
# ---------------------------------------------------------------------------
def open_source(args):
    if not args.name.startswith(("tgbl-", "tgbn-")):
        raise ValueError(f"Unsupported tgb dataset: {args.name}")
    if args.loader == "tgb":
        return TgbSource(args.name)
    if args.name in STREAMED_NODE_DATASETS:
        return CsvNodeSource(args.name, csv_rows=args.csv_rows)
    return ProcessedSource(args.name)


def _i64(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.int64)


class TgbSource:
    """--loader tgb: TGB's own LinkPropPredDataset / NodePropPredDataset (all in RAM)."""

    def __init__(self, name: str):
        ds = download_dataset(name)
        d = ds.full_data
        self.src, self.dst, self.ts, self.msg = d["sources"], d["destinations"], d["timestamps"], d["edge_feat"]
        self.n_edges = len(self.src)
        self.m_dim = self.msg.shape[1] if self.msg is not None else 0
        self.val_start, self.test_start = split_starts(ds.val_mask, ds.test_mask, self.n_edges)
        nl = d.get("node_label_dict") if name.startswith("tgbn-") else None
        self.labels = DictLabels(nl) if nl else None

    def chunks(self, rows, lo=0, hi=None):
        hi = self.n_edges if hi is None else hi
        for i in range(lo, hi, rows):
            j = min(i + rows, hi)
            msg = (np.ascontiguousarray(self.msg[i:j], dtype=np.float32) if self.m_dim
                   else np.empty((j - i, 0), np.float32))
            yield i, _i64(self.src[i:j]), _i64(self.dst[i:j]), _i64(self.ts[i:j]), msg

    def keys(self, lo, hi):
        return _i64(self.src[lo:hi]), _i64(self.dst[lo:hi]), _i64(self.ts[lo:hi])


class ProcessedSource:
    """Default for tgbl-* and tgbn-genre / tgbn-trade.

    Reads TGB's processed pickles (ml_<name>.pkl edges DataFrame, edge features,
    node-label dict) memory-mapped: the arrays stay in the page cache as file
    pages and are never copied into anonymous memory. Reproduces TGB's
    pre_process(): int casts and edge features for link datasets, split ratios.
    The node-label dict is streamed one timestamp at a time.
    If TGB has not processed the dataset yet, TGB does it once in a child process.
    """

    def __init__(self, name: str):
        self.name = name
        self.is_link = name.startswith("tgbl-")
        cls = LinkPropPredDataset if self.is_link else NodePropPredDataset
        meta = tgb_meta(cls, name)
        root = meta.root
        f_df, f_ef = f"{root}/ml_{name}.pkl", f"{root}/ml_{name}_edge.pkl"
        f_nl = None if self.is_link else f"{root}/ml_{name}_node.pkl"
        need = [f_df, f_ef] + ([f_nl] if f_nl else [])
        stale = self.is_link and not getattr(meta, "version_passed", True)
        if stale or not all(os.path.exists(f) for f in need):
            mod = "linkproppred" if self.is_link else "nodeproppred"
            print(f"TGB has not processed {name} yet; running TGB's processing once "
                  "(child process, its memory is not counted here)...")
            subprocess.run([sys.executable, "-c",
                            f"from tgb.{mod}.dataset import {cls.__name__} as C; C(name={name!r})"],
                           check=True)

        df = mmap_pickle(f_df)
        self.edge_feat = mmap_pickle(f_ef)
        self.src, self.dst, self.ts = (df[c].to_numpy() for c in ("u", "i", "ts"))
        self.w = df["w"].to_numpy() if self.is_link else None
        self._df = df  # keeps the mapped blocks alive
        self.n_edges = len(self.src)

        if self.is_link:
            if name in ("tgbl-coin", "tgbl-review"):
                self.m_dim = 1
            elif name == "tgbl-comment":
                self.m_dim = self.edge_feat.shape[1] + 1
            else:
                self.m_dim = self.edge_feat.shape[1] if self.edge_feat is not None else 0
            # TGB link: timestamps.astype(int), ratios 0.1/0.1 for yago, else 0.15/0.15
            ratio = 0.10 if "yago" in name else 0.15
            ts_int = self.ts.astype(int)
            _, vm, tm = meta.generate_splits({"timestamps": ts_int}, val_ratio=ratio, test_ratio=ratio)
            del ts_int
        else:
            self.m_dim = self.edge_feat.shape[1] if self.edge_feat is not None else 0
            _, vm, tm = meta.generate_splits({"timestamps": self.ts})
        self.val_start, self.test_start = split_starts(vm, tm, self.n_edges)
        del vm, tm
        self.labels = PickleLabels(f_nl) if f_nl else None

    def _msg(self, i, j):
        if self.is_link and self.name in ("tgbl-coin", "tgbl-review"):
            m = self.w[i:j].reshape(-1, 1)
        elif self.is_link and self.name == "tgbl-comment":
            m = np.concatenate((self.edge_feat[i:j], self.w[i:j].reshape(-1, 1)), axis=1)
        elif self.m_dim:
            m = self.edge_feat[i:j]
        else:
            return np.empty((j - i, 0), np.float32)
        return np.ascontiguousarray(m, dtype=np.float32)

    def chunks(self, rows, lo=0, hi=None):
        hi = self.n_edges if hi is None else hi
        for i in range(lo, hi, rows):
            j = min(i + rows, hi)
            # astype(int64) = TGB's astype(int) for link; plain cast for node (as before)
            yield i, self.src[i:j].astype(np.int64), self.dst[i:j].astype(np.int64), \
                self.ts[i:j].astype(np.int64), self._msg(i, j)

    def keys(self, lo, hi):
        return (self.src[lo:hi].astype(np.int64), self.dst[lo:hi].astype(np.int64),
                self.ts[lo:hi].astype(np.int64))


class _MmapUnpickler(pickle._Unpickler):
    """Unpickles with large byte payloads (array data) mapped from the file
    instead of read into memory. Works for numpy arrays and pandas DataFrames
    pickled with protocol 5 (TGB's save_pkl / DataFrame.to_pickle default)."""

    dispatch = dict(pickle._Unpickler.dispatch)

    def __init__(self, f, path, min_bytes=1 << 20):
        super().__init__(f)
        self._f, self._path, self._min = f, path, min_bytes

    def _payload(self, n, kind):
        if self._unframer.current_frame is None and n >= self._min:
            pos = self._f.tell()
            self._f.seek(pos + n)
            # copy-on-write: pages stay file-backed unless something writes to them
            return np.memmap(self._path, dtype=np.uint8, mode="c", offset=pos, shape=(n,))
        data = self.read(n)
        return bytearray(data) if kind == "ba" else data

    def _binbytes(self):
        self.append(self._payload(struct.unpack("<I", self.read(4))[0], "b"))

    def _binbytes8(self):
        self.append(self._payload(struct.unpack("<Q", self.read(8))[0], "b"))

    def _bytearray8(self):
        self.append(self._payload(struct.unpack("<Q", self.read(8))[0], "ba"))

    dispatch[pickle.BINBYTES[0]] = _binbytes
    dispatch[pickle.BINBYTES8[0]] = _binbytes8
    dispatch[pickle.BYTEARRAY8[0]] = _bytearray8


def tgb_meta(cls, name: str):
    """A TGB dataset object that has run TGB's download, path and version
    checks but loaded no data. (TGB's own preprocess=False crashes for link
    datasets: its __init__ reads _full_data afterwards.)"""

    class _Meta(cls):
        def pre_process(self):
            self._full_data = {"destinations": np.zeros(1, dtype=np.int64)}

    return _Meta(name=name)


def mmap_pickle(path: str):
    with open(path, "rb") as f:
        return _MmapUnpickler(f, path).load()


class PickleLabels:
    """TGB's cached node-label pickle {t: {node: vector}} read one timestamp at a
    time (streaming unpickler in a background thread, bounded queue)."""

    def __init__(self, path: str):
        self.path = path
        self._count = None

    def _items(self):
        q: "queue.Queue" = queue.Queue(maxsize=2)
        done = object()

        def run():
            try:
                stream_eval_set(self.path, lambda k, v: q.put((k, v)))
                q.put(done)
            except BaseException as e:  # hand the error to the consumer
                q.put(e)

        th = threading.Thread(target=run, daemon=True)
        th.start()
        while (item := q.get()) is not done:
            if isinstance(item, BaseException):
                raise item
            yield item
        th.join()

    def count(self):
        if self._count is not None:
            return self._count
        n, l_dim = 0, 0
        for _, nodes in self._items():
            n += len(nodes)
            if not l_dim and nodes:
                l_dim = len(next(iter(nodes.values())))
        self._count = (n, l_dim)
        return self._count

    def chunks(self, rows):
        n, l_dim = self.count()
        return iter_label_chunks(self._items(), n, l_dim, rows)


class _StreamMemo(dict):
    """Unpickler memo that keeps only small shared objects (classes, functions,
    dtypes, strings) and the top-level dict. Everything else (arrays, scalars,
    tuples, inner dicts, byte buffers) is not stored at all, otherwise the memo
    would grow with every value in the file. len() still counts every slot,
    because the MEMOIZE opcode uses it as the next index."""

    def __init__(self, reader):
        super().__init__()
        self.reader = reader
        self.slots = 0

    def __setitem__(self, k, v):
        self.slots = max(self.slots, k + 1)
        if v is self.reader.top or (
                not isinstance(v, dict) and (isinstance(v, (str, type, np.dtype)) or callable(v))):
            dict.__setitem__(self, k, v)

    def __len__(self):
        return self.slots


class _EvalSetReader(pickle._Unpickler):
    """Reads TGB's evaluation pickle ({(src, dst, t): np.ndarray}) one entry at a
    time and hands each (key, negatives) pair to `on_item` instead of building
    the dict. Memory stays at one pickle batch (<= 1000 entries)."""

    dispatch = dict(pickle._Unpickler.dispatch)

    def __init__(self, f, on_item):
        super().__init__(f)
        self.top = None
        self.top_items = None  # stack holding the top dict's pending (key, value)s
        self.memo = _StreamMemo(self)
        self.on_item = on_item

    def _empty_dict(self):
        d = {}
        if self.top is None:
            self.top = d  # the evaluation set itself
        elif self.stack is self.top_items:
            # A new top-level value (an inner dict) starts, so every earlier
            # (key, value) on this stack is complete: hand them over now instead
            # of waiting for the batch of up to 1000 to close.
            st = self.stack
            while len(st) >= 3:
                k, v = st[0], st[1]
                del st[:2]
                self.on_item(k, v)
        self.append(d)

    def _mark(self):
        at_top = self.top is not None and bool(self.stack) and self.stack[-1] is self.top
        self._orig_mark()
        if at_top:
            self.top_items = self.stack

    _orig_mark = pickle._Unpickler.dispatch[pickle.MARK[0]]
    dispatch[pickle.MARK[0]] = _mark

    def _setitem(self):
        v = self.stack.pop()
        k = self.stack.pop()
        d = self.stack[-1]
        if d is self.top:
            self.on_item(k, v)
        else:
            d[k] = v

    def _setitems(self):
        items = self.pop_mark()
        d = self.stack[-1]
        if d is self.top:
            for i in range(0, len(items), 2):
                self.on_item(items[i], items[i + 1])
        else:
            for i in range(0, len(items), 2):
                d[items[i]] = items[i + 1]

    dispatch[pickle.EMPTY_DICT[0]] = _empty_dict
    dispatch[pickle.SETITEM[0]] = _setitem
    dispatch[pickle.SETITEMS[0]] = _setitems

    def _wrap_get(orig):
        def get(self):
            try:
                orig(self)
            except pickle.UnpicklingError:  # the object was not kept in the memo
                raise RuntimeError(
                    "evaluation pickle reuses an object the streaming reader dropped; "
                    "rerun with --neg_loader dict"
                )
        return get

    for _op in (pickle.GET, pickle.BINGET, pickle.LONG_BINGET):
        dispatch[_op[0]] = _wrap_get(dispatch[_op[0]])
    del _op, _wrap_get


def stream_eval_set(path: str, on_item) -> None:
    with open(path, "rb") as f:
        _EvalSetReader(f, on_item).load()


class EdgeIndex:
    """Matches evaluation keys (src, dst, t) to the rows of one split, in batches.

    Each row's (src, dst, t) is replaced by its rank among the split's distinct
    values and the three ranks are packed into one uint64, which is sorted once.
    A batch of keys is then matched with vectorised searchsorted calls, so the
    cost does not depend on how many edges share a timestamp (tgbl-flight has
    tens of thousands per day). If the ranks need more than 64 bits, the keys
    are compared as 24-byte big-endian strings instead (same order, no limit).
    Memory: a few int64 arrays the size of the split.
    """

    def __init__(self, src, dst, ts, lo: int):
        """src, dst, ts: int64 arrays for rows [lo, lo + len(src))."""
        self.lo = lo
        self.filled = np.zeros(len(src), dtype=bool)
        self.unmatched = 0
        cols = []
        self.uniq = []
        for col in (ts, src, dst):
            u, inv = np.unique(col, return_inverse=True)
            self.uniq.append(u)
            cols.append(inv.astype(np.uint64))
        self.bits = [max(1, (len(u) - 1).bit_length()) for u in self.uniq]
        key = self._pack(*cols)
        self.order = np.argsort(key, kind="stable")
        self.sorted_key = key[self.order]

    def _pack(self, rt, rs, rd):
        if sum(self.bits) <= 64:
            b_s, b_d = self.bits[1], self.bits[2]
            return (rt << np.uint64(b_s + b_d)) | (rs << np.uint64(b_d)) | rd
        k = np.empty((len(rt), 3), dtype=">u8")
        k[:, 0], k[:, 1], k[:, 2] = rt, rs, rd
        return k.view("S24").ravel()

    def match(self, s, d, t):
        """For key arrays s, d, t: returns (item, row) pairs, row in file rows."""
        ranks, ok = [], np.ones(len(s), dtype=bool)
        for u, q in zip(self.uniq, (t, s, d)):
            i = np.searchsorted(u, q)
            i_c = np.minimum(i, len(u) - 1)
            ok &= (i < len(u)) & (u[i_c] == q)
            ranks.append(i_c.astype(np.uint64))
        key = self._pack(*ranks)
        left = np.searchsorted(self.sorted_key, key, "left")
        right = np.searchsorted(self.sorted_key, key, "right")
        cnt = np.where(ok, right - left, 0)
        self.unmatched += int((cnt == 0).sum())
        item = np.repeat(np.arange(len(s)), cnt)
        start = np.repeat(left, cnt)
        offs = np.arange(len(item)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        rows = self.order[start + offs]
        self.filled[rows] = True
        return item, rows + self.lo


class _KeyBatcher:
    """Collects streamed (key, negatives) pairs and hands them over in batches.

    With q=None the width is the first entry's length; shorter entries are
    padded with -1 and the minimum length seen is kept in `min_len` (the final
    negatives_per_edge can only be <= the first entry's length)."""

    def __init__(self, q, flush, size: int = 1 << 16):
        self.q, self.flush_fn, self.size = q, flush, size
        self.keys, self.negs = [], []
        self.min_len = None

    def __call__(self, key, negs):
        n = len(negs)
        if self.q is None:
            self.q = n
        if self.min_len is None or n < self.min_len:
            self.min_len = n
        self.keys.append(key)
        self.negs.append(negs[: self.q])
        if len(self.keys) >= self.size:
            self.flush()

    def flush(self):
        if not self.keys:
            return
        k = np.array(self.keys)
        if all(len(v) == self.q for v in self.negs):
            n = np.stack(self.negs).astype(np.int64, copy=False)
        else:
            n = np.full((len(self.negs), self.q), -1, dtype=np.int64)
            for i, v in enumerate(self.negs):
                n[i, : len(v)] = v
        self.keys, self.negs = [], []
        self.flush_fn(k[:, 0], k[:, 1], k[:, 2], n)


# Set by StreamedNegatives.prefetch before forking its workers.
_PREFETCH: dict = {}


def _prefetch_split(split: str) -> dict:
    """Worker: one pass over a split's pickle, negatives into a temp file."""
    ctx = _PREFETCH
    lo, hi = ctx["ranges"][split]
    index = EdgeIndex(*ctx["keys"](lo, hi), lo)
    st = {"out": None}

    def write(s, d, t, negs):
        if st["out"] is None:
            st["out"] = np.memmap(ctx["tmp"][split], dtype=np.int64, mode="w+",
                                  shape=(hi - lo, negs.shape[1]))
        item, rows = index.match(s, d, t)
        o = np.argsort(rows, kind="stable")
        st["out"][rows[o] - lo] = negs[item[o]]

    batch = _KeyBatcher(None, write)
    stream_eval_set(ctx["paths"][split], batch)
    batch.flush()
    width = batch.q or 0
    if st["out"] is not None:
        st["out"].flush()
        del st["out"]
    return {"split": split, "width": width, "min_len": batch.min_len or 0,
            "missing": int((~index.filled).sum()), "unmatched": index.unmatched}


class StreamedNegatives:
    """Default loader: never holds a split's evaluation set in memory.

    Pass 1 (count): stream each pickle to find the minimum negatives per edge.
    Pass 2 (scatter): after the builder has written the file, stream each pickle
    again and copy every edge's negatives straight into the memory-mapped
    neg_dst section. Those pages are file-backed, not anonymous memory.
    """

    def __init__(self, name: str):
        self.paths = eval_set_paths(name)
        self.parts = {}

    def prefetch(self, ranges, keys, tmp_dir, stem, workers=2) -> int:
        """Reads both splits (in parallel when workers > 1); returns q, the
        minimum number of negatives per evaluation edge."""
        tmp = {sp: str(Path(tmp_dir) / f".{stem}.{sp}.negtmp") for sp in ranges}
        _PREFETCH.update(ranges=ranges, keys=keys, tmp=tmp, paths=self.paths)
        try:
            if workers > 1:
                import multiprocessing as mp
                from concurrent.futures import ProcessPoolExecutor
                with ProcessPoolExecutor(min(workers, len(ranges)),
                                         mp_context=mp.get_context("fork")) as ex:
                    res = list(ex.map(_prefetch_split, ranges))
            else:
                res = [_prefetch_split(sp) for sp in ranges]
        except BaseException:
            self.parts = {sp: (tmp[sp], *ranges[sp], 0) for sp in ranges}
            self.cleanup()
            raise
        for r in res:  # register every temp file first, so cleanup() removes all
            self.parts[r["split"]] = (tmp[r["split"]], *ranges[r["split"]], r["width"])
        for r in res:
            sp = r["split"]
            print(f"  {sp}: {ranges[sp][1] - ranges[sp][0]} edges, min {r['min_len']} negatives")
            if r["missing"] or r["unmatched"]:
                self.cleanup()
                raise ValueError(f"{sp}: {r['missing']} edges got no negatives and "
                                 f"{r['unmatched']} evaluation keys matched no edge")
        return min(r["min_len"] for r in res)

    def copy_into(self, path, header, chunk_bytes) -> None:
        """Copies the first q columns of each temp file into the neg_dst section."""
        q, e0 = header["negatives_per_edge"], header["negatives_start_e_id"]
        out = np.memmap(path, dtype=np.int64, mode="r+", offset=header["neg_dst_offset"],
                        shape=(header["num_edges"] - e0, q))
        try:
            for sp, (tmp, lo, hi, width) in self.parts.items():
                src = np.memmap(tmp, dtype=np.int64, mode="r", shape=(hi - lo, width))
                step = max(1, chunk_bytes // (8 * width))
                for a in range(0, hi - lo, step):
                    b = min(a + step, hi - lo)
                    out[lo - e0 + a: lo - e0 + b] = src[a:b, :q]
                del src
            out.flush()
        finally:
            del out
            self.cleanup()

    def cleanup(self) -> None:
        for tmp, *_ in self.parts.values():
            Path(tmp).unlink(missing_ok=True)
        self.parts = {}

    def min_count(self, split: str, current: int) -> int:
        m = [np.iinfo(np.int64).max]

        def on_item(_key, negs):
            if len(negs) < m[0]:
                m[0] = len(negs)

        stream_eval_set(self.paths[split], on_item)
        return m[0] if current == 0 else min(current, m[0])

    def scatter(self, split, path, header, keys, lo, pbar=None) -> None:
        q, e0 = header["negatives_per_edge"], header["negatives_start_e_id"]
        out = np.memmap(path, dtype=np.int64, mode="r+", offset=header["neg_dst_offset"],
                        shape=(header["num_edges"] - e0, q))
        index = EdgeIndex(*keys, lo)

        def write(s, d, t, negs):
            item, rows = index.match(s, d, t)
            o = np.argsort(rows, kind="stable")  # write in file order
            out[rows[o] - e0] = negs[item[o]]
            if pbar is not None:
                pbar.update(len(rows))  # edge rows filled

        batch = _KeyBatcher(q, write)
        stream_eval_set(self.paths[split], batch)
        batch.flush()
        out.flush()
        del out
        missing = int((~index.filled).sum())
        if missing or index.unmatched:
            raise ValueError(
                f"{split}: {missing} edges got no negatives and {index.unmatched} "
                f"evaluation keys matched no edge"
            )

    def lookup(self, idx, keys, val_start, test_start, n_edges, q) -> np.ndarray:
        """Expected negatives for sampled edge ids `idx` (test mode), streamed."""
        out = np.full((len(idx), q), -1, dtype=np.int64)
        pos = {int(e): i for i, e in enumerate(idx)}
        for split, lo, hi in (("val", val_start, test_start), ("test", test_start, n_edges)):
            if not np.any((idx >= lo) & (idx < hi)):
                continue
            index = EdgeIndex(*keys(lo, hi), lo)
            want = np.asarray(sorted(pos))

            def take(s, d, t, negs):
                item, rows = index.match(s, d, t)
                hit = np.isin(rows, want)
                for it, r in zip(item[hit], rows[hit]):
                    out[pos[int(r)]] = negs[it]

            batch = _KeyBatcher(q, take)
            stream_eval_set(self.paths[split], batch)
            batch.flush()
        return out


def eval_set_paths(name: str) -> dict:
    v = ""
    if DATA_VERSION_DICT.get(name, 1) > 1:
        v = f"_v{DATA_VERSION_DICT[name]}"
    return {
        split: f"{PROJ_DIR}datasets/{name.replace('-', '_')}/{name}_{split}_ns{v}.pkl"
        for split in ("val", "test")
    }


class NegativeStream:
    """--neg_loader dict: TGB's own loader, one split's dict in memory at a time.

    Reads TGB's evaluation negatives one split at a time, without query_batch().

    The lookup key is (src, dst, t) built from the same numpy arrays TGB uses,
    so it matches TGB's query_batch() exactly; only the Python-int lists are gone.
    """

    def __init__(self, name: str):
        self.ns = NegativeEdgeSampler(dataset_name=name)
        self.paths = eval_set_paths(name)

    def load(self, split: str) -> dict:
        self.ns.load_eval_set(fname=self.paths[split], split_mode=split)
        return self.ns.eval_set[split]

    def free(self, split: str) -> None:
        self.ns.eval_set[split] = None
        release_memory()

    def min_count(self, split: str, current: int) -> int:
        d = self.load(split)
        m = min(len(v) for v in d.values())
        self.free(split)
        return m if current == 0 else min(current, m)

    def fill(self, split, s, d, t, out: np.ndarray) -> None:
        """Write the first out.shape[1] negatives of each edge into `out` (int64)."""
        table = self.ns.eval_set[split]
        q = out.shape[1]
        for i, key in enumerate(zip(s, d, t)):
            try:
                out[i] = table[key][:q]
            except KeyError:
                raise ValueError(f"edge {key} is not in the '{split}' evaluation set") from None

    def lookup(self, idx, keys, val_start, test_start, n_edges, q) -> np.ndarray:
        """Expected negatives for edge ids `idx` (test mode), one split loaded at a time."""
        out = np.empty((len(idx), q), dtype=np.int64)
        for split, lo, hi in (("val", val_start, test_start), ("test", test_start, n_edges)):
            sel = np.flatnonzero((idx >= lo) & (idx < hi))
            if sel.size:
                self.load(split)
                e = idx[sel]
                s, d, t = keys(lo, hi)
                part = out[sel]
                self.fill(split, s[e - lo], d[e - lo], t[e - lo], part)
                out[sel] = part
                self.free(split)
        return out


def split_starts(val_mask: np.ndarray, test_mask: np.ndarray, n_edges: int):
    val_start = int(np.argmax(val_mask))
    test_start = int(np.argmax(test_mask))
    assert val_mask.sum() == test_start - val_start, "val split is not contiguous"
    assert test_mask.sum() == n_edges - test_start, "test split is not contiguous"
    return val_start, test_start


class DictLabels:
    """Labels from TGB's in-memory {t: {node: vector}} dict (--loader tgb)."""

    def __init__(self, label_dict):
        self.d = label_dict

    def count(self):
        n = sum(len(v) for v in self.d.values())
        first = next(iter(next(iter(self.d.values())).values()))
        return n, len(first)

    def chunks(self, rows):
        n, l_dim = self.count()
        return iter_label_chunks(self.d.items(), n, l_dim, rows)


# Datasets whose TGB loader rebuilds dense label vectors on every load.
# feat(cols) -> float64 edge features, exactly as TGB computes them.
STREAMED_NODE_DATASETS = {
    # [timestamp, user_address, token_address, value, IsSender]; TGB then takes log(value)
    "tgbn-token": dict(feat_cols=[3, 4], log_first=True),
    # [ts, src, subreddit, num_words, score]; feature = float(score)
    "tgbn-reddit": dict(feat_cols=[4], log_first=False),
}


def _read_csv(path, usecols, dtype, rows):
    """Chunked CSV reader that skips the header like TGB (first row ignored)."""
    return pd.read_csv(
        path, header=None, skiprows=1, usecols=usecols, dtype=dtype,
        chunksize=rows, na_filter=False, float_precision="round_trip", engine="c",
    )


def _count_rows(path) -> int:
    n, last = 0, b"\n"
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            n += block.count(b"\n")
            last = block[-1:]
    return n + (last != b"\n") - 1  # minus the header row


def _map_ids(col: pd.Series, table: dict, what: str) -> np.ndarray:
    out = col.map(table)
    if out.isna().any():
        missing = col[out.isna()].iloc[0]
        raise KeyError(f"{what} {missing!r} has no id (not in TGB's mapping)")
    return out.to_numpy(dtype=np.int64)


class CsvNodeSource:
    """tgbn-token / tgbn-reddit read straight from TGB's CSV files.

    Gives the same node ids, edge order, edge features, splits and labels as
    TGB's NodePropPredDataset, without building its dense float64 label dict.
    Memory: one float64 timestamp per edge (for the split quantiles) plus one
    CSV chunk at a time.
    """

    def __init__(self, name: str, csv_rows: int = 1_000_000):
        meta = tgb_meta(NodePropPredDataset, name)
        self.name, self.csv_rows = name, csv_rows
        self.spec = STREAMED_NODE_DATASETS[name]
        self.edge_csv = meta.meta_dict["fname"]
        self.label_csv = meta.meta_dict["nodefile"]
        self.node_uid0 = meta._num_classes  # TGB: node ids start after the classes
        self.m_dim = len(self.spec["feat_cols"])
        self._split = lambda ts: meta.generate_splits({"timestamps": ts})
        # Reuse TGB's id mapping if it has processed this dataset before.
        root = meta.root
        f_df = f"{root}/ml_{name}.pkl"
        f_nodes, f_labels = f"{root}/ml_{name}_node.pkl", f"{root}/ml_{name}_label.pkl"
        self.node_ids = self.rd_dict = None
        self.labels = None  # set by scan(), once the id mapping is known
        if all(os.path.exists(f) for f in (f_df, f_nodes, f_labels)):
            print(f"Using TGB's cached id mapping from {root}")
            self.node_ids, self.rd_dict = load_pkl(f_nodes), load_pkl(f_labels)

    def scan(self) -> None:
        """Pass 1: timestamps (for the splits) and, if not cached, the id mapping
        TGB would build: ids in order of first appearance, users from
        num_classes, labels from 0."""
        n = _count_rows(self.edge_csv)
        ts = np.empty(n, dtype=np.float64)
        build = self.node_ids is None
        if build:
            self.node_ids, self.rd_dict = {}, {}
        k = 0
        for c in tqdm(_read_csv(self.edge_csv, [0, 1, 2], {0: np.float64, 1: str, 2: str}, self.csv_rows),
                      desc="Scan edges", unit="chunk"):
            m = len(c)
            ts[k:k + m] = c[0].to_numpy()
            if build:
                for col, table, start in ((c[1], self.node_ids, self.node_uid0), (c[2], self.rd_dict, 0)):
                    for key in pd.unique(col):
                        if key not in table:
                            table[key] = start + len(table)
            k += m
        assert k == n, f"read {k} edge rows, counted {n}"
        _, val_mask, test_mask = self._split(ts)
        self.n_edges = n
        self.val_start, self.test_start = split_starts(val_mask, test_mask, n)
        del ts, val_mask, test_mask
        self.labels = CsvLabels(self.label_csv, self.node_ids, self.rd_dict, self.csv_rows)

    def keys(self, lo, hi):
        raise NotImplementedError("CSV source is for node datasets only")

    def chunks(self, rows: int, lo: int = 0, hi: int | None = None):
        """Pass 2: yields (row, src, dst, time, msg) with TGUF dtypes."""
        assert lo == 0 and hi in (None, self.n_edges), "CSV source streams the whole file"
        cols = [0, 1, 2] + self.spec["feat_cols"]
        dtype = {0: np.float64, 1: str, 2: str, **{c: np.float64 for c in self.spec["feat_cols"]}}
        k = 0
        for c in _read_csv(self.edge_csv, cols, dtype, rows):
            feat = c[self.spec["feat_cols"]].to_numpy(dtype=np.float64)
            if self.spec["log_first"]:
                feat[:, 0] = np.log(feat[:, 0])
            yield (k,
                   _map_ids(c[1], self.node_ids, "node"),
                   _map_ids(c[2], self.rd_dict, "label"),
                   c[0].to_numpy().astype(np.int64),
                   np.ascontiguousarray(feat, dtype=np.float32))
            k += len(c)


class CsvLabels:
    """Labels streamed from TGB's node-label CSV [ts, node, label, weight].

    Produces the rows of TGB's {ts: {node: dense vector}} in the same order
    (timestamps, then nodes in order of first appearance), one chunk at a time.
    Requires the CSV to be grouped by timestamp, which TGB's files are.
    """

    def __init__(self, path, node_ids, rd_dict, csv_rows=1_000_000):
        self.path, self.node_ids, self.rd, self.csv_rows = path, node_ids, rd_dict, csv_rows
        self.l_dim = len(rd_dict)

    def _groups(self):
        """Yields (ts, node ids in first-appearance order, row->node index, label idx, weight)."""
        carry = None
        last_ts = None
        for c in _read_csv(self.path, [0, 1, 2, 3], {0: np.int64, 1: str, 2: str, 3: np.float64},
                           self.csv_rows):
            cur = (c[0].to_numpy(), _map_ids(c[1], self.node_ids, "node"),
                   _map_ids(c[2], self.rd, "label"), c[3].to_numpy())
            if carry is not None:
                cur = tuple(np.concatenate([a, b]) for a, b in zip(carry, cur))
            t = cur[0]
            cuts = np.flatnonzero(t[1:] != t[:-1]) + 1
            bounds = np.concatenate([[0], cuts])
            for a, b in zip(bounds[:-1], bounds[1:]):
                last_ts = self._check(t[a], last_ts)
                yield self._group(*(x[a:b] for x in cur))
            carry = tuple(x[bounds[-1]:] for x in cur)  # last group may continue
        if carry is not None and len(carry[0]):
            self._check(carry[0][0], last_ts)
            yield self._group(*carry)

    @staticmethod
    def _check(t, last_ts):
        if last_ts is not None and t <= last_ts:
            raise ValueError(
                f"label CSV is not grouped by timestamp (saw {t} after {last_ts}); "
                "rerun with --node_loader tgb"
            )
        return t

    @staticmethod
    def _group(t, u, v, w):
        uniq, first, inv = np.unique(u, return_index=True, return_inverse=True)
        order = np.argsort(first, kind="stable")
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        return int(t[0]), uniq[order], rank[inv], v, w

    def count(self):
        return sum(len(g[1]) for g in self._groups()), self.l_dim

    def chunks(self, rows: int):
        t_buf = np.empty(rows, dtype=np.int64)
        id_buf = np.empty(rows, dtype=np.int64)
        y_buf = np.empty((rows, self.l_dim), dtype=np.float32)
        k = 0
        for t, ids, inv, v, w in self._groups():
            a, n = 0, len(ids)
            while a < n:
                take = min(n - a, rows - k)
                sel = (inv >= a) & (inv < a + take)
                y_buf[k:k + take] = 0
                y_buf[k + inv[sel] - a, v[sel]] = w[sel]  # last write wins, like TGB
                t_buf[k:k + take] = t
                id_buf[k:k + take] = ids[a:a + take]
                k += take
                a += take
                if k == rows:
                    yield t_buf, id_buf, y_buf
                    k = 0
        if k:
            yield t_buf[:k], id_buf[:k], y_buf[:k]


def iter_label_chunks(items, n_labels: int, l_dim: int, rows: int):
    """Yield (time, n_id, target) chunks of at most `rows` labels, in file order.

    Replaces the old list of Python floats (~32 B per value, then a float64
    copy) with one float32 buffer of `rows` labels that is reused.
    """
    t_buf = np.empty(rows, dtype=np.int64)
    id_buf = np.empty(rows, dtype=np.int64)
    y_buf = np.empty((rows, l_dim), dtype=np.float32)
    k = 0
    for t, node_dict in items:
        for node_id, y_true in node_dict.items():
            t_buf[k] = t
            id_buf[k] = node_id
            y_buf[k] = y_true
            k += 1
            if k == rows:
                yield t_buf, id_buf, y_buf
                k = 0
    if k:
        yield t_buf[:k], id_buf[:k], y_buf[:k]


def release_memory() -> None:
    """Return freed heap pages to the OS so RSS drops after a split is done."""
    import gc
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


# ---------------------------------------------------------------------------
# Step profiler: wall time, CPU time / utilisation and memory per step.
# Memory is sampled from /proc/self/status by a background thread, so a peak
# that happens inside a C++ call (TGB, the builder) is still seen.
#   rss   = anon + file + shmem: everything resident for this process.
#   anon  = heap memory (numpy arrays, Python objects). This is what the
#           conversion actually needs; file pages are the mmap'd output file,
#           which the kernel can write back and drop under memory pressure
#           (counted as shmem instead when the output is on /dev/shm).
# ---------------------------------------------------------------------------
import json
import resource
import threading
import time
from contextlib import contextmanager

_GIB = 2**30
_STATUS_KEYS = {"VmRSS": "rss", "RssAnon": "anon", "RssFile": "file", "RssShmem": "shmem"}


_PSS_KEYS = {"Pss_Anon": "anon", "Pss_File": "file", "Pss_Shmem": "shmem"}


def _children() -> list:
    pids = []
    try:
        for tid in os.listdir("/proc/self/task"):
            with open(f"/proc/self/task/{tid}/children") as f:
                pids += f.read().split()
    except OSError:
        pass
    return pids


def _pss(pid) -> dict | None:
    out = {"anon": 0, "file": 0, "shmem": 0}
    try:
        with open(f"/proc/{pid}/smaps_rollup") as f:
            for line in f:
                key = line.split(":", 1)[0]
                if key in _PSS_KEYS:
                    out[_PSS_KEYS[key]] = int(line.split()[1]) * 1024
    except OSError:
        return None
    return out


def read_mem() -> dict:
    """Current memory in bytes (Linux /proc; RSS-only fallback).

    With worker processes running, memory is summed over this process and its
    children using PSS (shared pages split between the processes), so pages a
    forked worker shares with the parent are not counted twice."""
    kids = _children()
    if kids:
        tot = {"anon": 0, "file": 0, "shmem": 0}
        for pid in ["self"] + kids:
            m = _pss(pid)
            if m:
                for k in tot:
                    tot[k] += m[k]
        if tot["anon"] or tot["file"]:
            tot["rss"] = tot["anon"] + tot["file"] + tot["shmem"]
            return tot
    out = {"rss": 0, "anon": 0, "file": 0, "shmem": 0}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                key = line.split(":", 1)[0]
                if key in _STATUS_KEYS:
                    out[_STATUS_KEYS[key]] = int(line.split()[1]) * 1024
    except OSError:  # macOS: only the lifetime peak is available
        out["rss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return out


def cpu_seconds() -> float:
    t = os.times()  # includes finished child processes (e.g. worker pools)
    return t.user + t.system + t.children_user + t.children_system


class StepProfiler:
    def __init__(self, interval: float = 0.05):
        self.interval = interval
        self.n_cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        self.steps: list[dict] = []
        self.info: dict = {}
        self.failed = False
        self._lock = threading.Lock()
        self._peak = read_mem()          # peak inside the current step
        self._global_peak = dict(self._peak)
        self._t0 = time.perf_counter()
        self._cpu0 = cpu_seconds()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def _sample(self) -> None:
        while not self._stop.wait(self.interval):
            self._update(read_mem())

    def _update(self, m: dict) -> None:
        with self._lock:
            for k, v in m.items():
                self._peak[k] = max(self._peak[k], v)
                self._global_peak[k] = max(self._global_peak[k], v)

    @contextmanager
    def step(self, name: str, counts_in_total: bool = True):
        start = read_mem()
        with self._lock:
            self._peak = dict(start)
        t0, c0 = time.perf_counter(), cpu_seconds()
        status = "ok"
        try:
            yield
        except BaseException:
            status = "error"
            raise
        finally:
            wall = time.perf_counter() - t0
            cpu = cpu_seconds() - c0
            end = read_mem()
            self._update(end)
            with self._lock:
                peak = dict(self._peak)
            rec = {
                "step": name,
                "status": status,
                "wall_s": wall,
                "cpu_s": cpu,
                "cores_used": cpu / wall if wall > 0 else 0.0,
                "cpu_util_pct": 100 * cpu / (wall * self.n_cores) if wall > 0 else 0.0,
                "peak_rss_gib": peak["rss"] / _GIB,
                "peak_anon_gib": peak["anon"] / _GIB,
                "end_rss_gib": end["rss"] / _GIB,
                "end_anon_gib": end["anon"] / _GIB,
                "delta_anon_gib": (end["anon"] - start["anon"]) / _GIB,
                "in_total": counts_in_total,
            }
            self.steps.append(rec)
            print(
                f"[prof] {name:<34s} {wall:9.2f} s  cpu {cpu:9.2f} s "
                f"({rec['cores_used']:4.2f} cores, {rec['cpu_util_pct']:5.1f}%)  "
                f"peak rss {rec['peak_rss_gib']:7.2f} GiB  anon {rec['peak_anon_gib']:7.2f} GiB  "
                f"Δanon {rec['delta_anon_gib']:+7.2f} GiB"
            )

    def close(self) -> None:
        self._stop.set()
        self._thread.join()
        self._update(read_mem())
        self.wall_total = time.perf_counter() - self._t0
        self.cpu_total = cpu_seconds() - self._cpu0

    def report(self, json_path: Path | None = None) -> None:
        conv = [s for s in self.steps if s["in_total"]]
        conv_wall = sum(s["wall_s"] for s in conv)
        conv_cpu = sum(s["cpu_s"] for s in conv)
        ru_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        ru_peak = ru_peak if sys.platform == "darwin" else ru_peak * 1024  # bytes

        w = 34
        print("\n" + "=" * 110)
        print("Conversion profile" + (f" — {self.info['dataset']}" if "dataset" in self.info else ""))
        print("=" * 110)
        print(f"{'step':<{w}s} {'wall (s)':>9s} {'% time':>7s} {'cpu (s)':>9s} {'cores':>6s} "
              f"{'util %':>7s} {'peak RSS':>9s} {'peak anon':>10s} {'Δanon':>8s}")
        print("-" * 110)
        for s in self.steps:
            share = 100 * s["wall_s"] / conv_wall if s["in_total"] and conv_wall else float("nan")
            mark = "" if s["status"] == "ok" else "  <- error"
            print(f"{s['step']:<{w}s} {s['wall_s']:9.2f} {share:7.1f} {s['cpu_s']:9.2f} "
                  f"{s['cores_used']:6.2f} {s['cpu_util_pct']:7.1f} {s['peak_rss_gib']:9.2f} "
                  f"{s['peak_anon_gib']:10.2f} {s['delta_anon_gib']:+8.2f}{mark}")
        print("-" * 110)
        g = self._global_peak
        print(f"Conversion time (excl. test): {conv_wall:10.2f} s  ({conv_wall/60:.1f} min), "
              f"CPU {conv_cpu:.2f} s, avg {conv_cpu/conv_wall if conv_wall else 0:.2f} of {self.n_cores} cores")
        print(f"Total wall time (incl. test): {self.wall_total:10.2f} s  ({self.wall_total/60:.1f} min), "
              f"CPU {self.cpu_total:.2f} s")
        print(f"Max memory: RSS {g['rss']/_GIB:.2f} GiB (anon {g['anon']/_GIB:.2f}, file {g['file']/_GIB:.2f}, "
              f"shmem {g['shmem']/_GIB:.2f}); kernel ru_maxrss {ru_peak/_GIB:.2f} GiB")
        for k, v in self.info.items():
            if k != "dataset":
                print(f"{k}: {v}")
        print("=" * 110)

        if json_path is not None:
            json_path.parent.mkdir(parents=True, exist_ok=True)
            json_path.write_text(json.dumps({
                **self.info,
                "n_cores": self.n_cores,
                "conversion_wall_s": conv_wall,
                "conversion_cpu_s": conv_cpu,
                "total_wall_s": self.wall_total,
                "total_cpu_s": self.cpu_total,
                "max_rss_gib": g["rss"] / _GIB,
                "max_anon_gib": g["anon"] / _GIB,
                "max_file_gib": g["file"] / _GIB,
                "max_shmem_gib": g["shmem"] / _GIB,
                "ru_maxrss_gib": ru_peak / _GIB,
                "steps": self.steps,
            }, indent=2))
            print(f"Profile written to {json_path}")


# ---------------------------------------------------------------------------
# Test mode: re-read the finished file and compare it with the TGB source.
# The file is parsed with numpy (not the C++ reader), so a bug in the builder
# or the reader cannot hide itself.
# ---------------------------------------------------------------------------
TGUF_MAGIC = 0x54474E42494E3031
TGUF_VERSION = 1
TGUF_PAGE = 4096
HEADER_FIELDS = (
    "magic", "version", "num_edges", "num_labels", "num_nodes", "msg_dim",
    "label_dim", "node_feat_dim", "negatives_start_e_id", "negatives_per_edge",
    "src_offset", "dst_offset", "time_offset", "msg_offset", "neg_dst_offset",
    "label_n_id_offset", "label_time_offset", "label_target_offset",
    "node_feat_offset", "val_start", "test_start",
)


def _align(n: int) -> int:
    return (n + TGUF_PAGE - 1) & ~(TGUF_PAGE - 1)


def read_tguf_header(path: Path) -> dict:
    with open(path, "rb") as f:
        raw = f.read(8 * len(HEADER_FIELDS))
    if len(raw) < 8 * len(HEADER_FIELDS):
        raise ValueError(f"{path} is shorter than a TGUF header")
    return dict(zip(HEADER_FIELDS, struct.unpack(f"<{len(HEADER_FIELDS)}Q", raw)))


def verify_tguf(
    path: Path,
    n_edges: int,
    m_dim: int,
    edge_chunks,
    n_neg: int,
    neg_start_e_id: int,
    neg_lookup,
    n_labels: int,
    l_dim: int,
    label_chunks,
    val_start: int,
    test_start: int,
    n_samples: int = 10000,
    chunk: int = 1 << 20,
) -> bool:
    """Check that `path` holds exactly the data it was built from.

    Exact checks: header fields, section offsets, file size, and every src, dst,
    time, msg and label value. Sampled check (`n_samples` random rows plus the
    first and last row of each split): negatives.
    Returns True if every check passes.
    """
    print(f"\n[test] Verifying {path}")
    failures: list[str] = []

    def check(cond: bool, msg: str) -> bool:
        if not cond:
            failures.append(msg)
            print(f"[test] FAIL  {msg}")
        return cond

    # edge_chunks: callable yielding (row, src, dst, time, msg) chunks from the source
    q = n_neg
    rng = np.random.default_rng(0)

    # --- 1. Header --------------------------------------------------------
    h = read_tguf_header(path)
    if not check(h["magic"] == TGUF_MAGIC,
                 f"magic {h['magic']:#x} != {TGUF_MAGIC:#x} (finalize() never ran?)"):
        return _report(failures)  # nothing below is meaningful without a header
    expected = {
        "version": TGUF_VERSION, "num_edges": n_edges, "num_labels": n_labels,
        "msg_dim": m_dim, "label_dim": l_dim, "negatives_per_edge": q,
        "negatives_start_e_id": neg_start_e_id if q else 0,
        "val_start": val_start, "test_start": test_start,
    }
    for k, v in expected.items():
        check(h[k] == v, f"header {k} = {h[k]}, expected {v}")
    check(0 < val_start <= test_start < n_edges,
          f"splits not ordered: val_start={val_start}, test_start={test_start}, E={n_edges}")

    # --- 2. Layout: offsets and file size (same rule as TGUFBuilder) -------
    off = TGUF_PAGE
    lay = {"src_offset": off}
    off += _align(8 * n_edges); lay["dst_offset"] = off
    off += _align(8 * n_edges); lay["time_offset"] = off
    off += _align(8 * n_edges); lay["msg_offset"] = off
    off += _align(4 * n_edges * m_dim)
    if q:
        lay["neg_dst_offset"] = off
        off += _align(8 * (n_edges - neg_start_e_id) * q)
    check(h["node_feat_dim"] == 0, f"header node_feat_dim = {h['node_feat_dim']}, this script writes none")
    if n_labels:
        lay["label_n_id_offset"] = off
        off += _align(8 * n_labels); lay["label_time_offset"] = off
        off += _align(8 * n_labels); lay["label_target_offset"] = off
        off += _align(4 * n_labels * l_dim)
    for k, v in lay.items():
        check(h[k] == v, f"header {k} = {h[k]}, expected {v}")
    size = os.path.getsize(path)
    check(size == off, f"file size {size} B, expected {off} B")
    if failures:
        return _report(failures)  # wrong layout: reading sections would mislead

    def mm(offset: int, dtype, shape):
        return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape)

    # --- 3. src, dst, time: every row, streamed in chunks -----------------
    f_src = mm(h["src_offset"], np.int64, (n_edges,))
    f_dst = mm(h["dst_offset"], np.int64, (n_edges,))
    f_time = mm(h["time_offset"], np.int64, (n_edges,))
    prev_t = None
    if True:  # every edge row, src/dst/time/msg, streamed from the source
        f_msg = mm(h["msg_offset"], np.float32, (n_edges, m_dim)) if m_dim else None
        seen = 0
        for i, c_src, c_dst, c_t, c_msg in tqdm(edge_chunks(), desc="[test] edges", unit="chunk"):
            j = i + len(c_src)
            for name, f_col, ref in (("src", f_src, c_src), ("dst", f_dst, c_dst), ("time", f_time, c_t)):
                nb = int((f_col[i:j] != ref).sum())
                check(nb == 0, f"{name}: {nb} mismatches in rows [{i}, {j})")
            if m_dim:
                nb = int((~np.all(f_msg[i:j] == c_msg, axis=1)).sum())
                check(nb == 0, f"msg: {nb} rows differ in [{i}, {j})")
            t = np.asarray(f_time[i:j])
            check(np.all(t[1:] >= t[:-1]) and (prev_t is None or t[0] >= prev_t),
                  f"time is not non-decreasing in rows [{i}, {j})")
            prev_t = t[-1]
            seen = j
        check(seen == n_edges, f"edge source has {seen} rows, header says {n_edges}")
    check(int(f_src.min()) >= 0 and int(f_dst.min()) >= 0, "negative node id in src/dst")

    def sample(lo: int, hi: int, marks=()) -> np.ndarray:
        if hi <= lo:
            return np.empty(0, dtype=np.int64)
        k = min(n_samples, hi - lo)
        idx = rng.choice(np.arange(lo, hi), size=k, replace=False)
        extra = [m for m in marks if lo <= m < hi] + [lo, hi - 1]
        return np.unique(np.concatenate([idx, extra]))

    # --- 5. Negatives (sampled over the evaluation edges) ------------------
    if q:
        e_eval = n_edges - neg_start_e_id
        f_neg = mm(h["neg_dst_offset"], np.int64, (e_eval, q))
        idx = sample(neg_start_e_id, n_edges, (val_start, test_start, test_start - 1))
        got = np.asarray(f_neg[idx - neg_start_e_id])
        ref = neg_lookup(idx)
        bad = np.flatnonzero(~np.all(got == ref, axis=1))
        check(bad.size == 0, f"neg_dst: {bad.size}/{len(idx)} sampled rows differ, first at edge {idx[bad[0]] if bad.size else -1}")
        n_pad = int((got < 0).sum())
        check(n_pad == 0, f"neg_dst: {n_pad} unfilled (-1) slots in sampled evaluation rows")
        hi_id = int(max(np.max(f_src), np.max(f_dst)))
        check(int(got.max()) <= hi_id, f"neg_dst: node id {int(got.max())} above the largest node id {hi_id}")

    # --- 6. Labels (ids and times exact, targets sampled) ------------------
    if n_labels:
        f_lid = mm(h["label_n_id_offset"], np.int64, (n_labels,))
        f_lt = mm(h["label_time_offset"], np.int64, (n_labels,))
        f_ly = mm(h["label_target_offset"], np.float32, (n_labels, l_dim))
        k = 0
        bad = {"n_id": 0, "time": 0, "target": 0}
        for t_c, id_c, y_c in label_chunks():  # every label, streamed
            n = len(id_c)
            bad["time"] += int((f_lt[k:k + n] != t_c).sum())
            bad["n_id"] += int((f_lid[k:k + n] != id_c).sum())
            bad["target"] += int((~np.all(f_ly[k:k + n] == y_c, axis=1)).sum())
            k += n
        check(k == n_labels, f"labels: source has {k} labels, header says {n_labels}")
        for name, nb in bad.items():
            check(nb == 0, f"label_{name}: {nb} rows differ from source")
        lt = np.asarray(f_lt)
        check(np.all(lt[1:] >= lt[:-1]), "label_time is not non-decreasing")

    # --- 7. Open with the real reader -------------------------------------
    try:
        store = tguf.TGStore.from_tguf(str(path))
        check(store.edge_count == n_edges, f"TGStore.edge_count = {store.edge_count}, expected {n_edges}")
        check(store.label_count == n_labels, f"TGStore.label_count = {store.label_count}, expected {n_labels}")
        check(store.msg_dim == m_dim, f"TGStore.msg_dim = {store.msg_dim}, expected {m_dim}")
        del store
    except Exception as e:  # reader failure is a test failure, not a crash
        check(False, f"TGStore.from_tguf failed: {e!r}")

    return _report(failures)


def _report(failures: list[str]) -> bool:
    failures = [f for f in failures if f]
    if failures:
        print(f"[test] FAILED: {len(failures)} check(s) failed")
        return False
    print("[test] PASSED: header, layout, src/dst/time, msg, negatives and labels match the source")
    return True


def download_dataset(name: str) -> LinkPropPredDataset | NodePropPredDataset:
    print(f"Downloading {name}...")
    if name.startswith("tgbl-"):
        return LinkPropPredDataset(name=name)
    elif name.startswith("tgbn-"):
        return NodePropPredDataset(name=name)
    else:
        raise ValueError(f"Unsupported tgb dataset: {name}")


if __name__ == "__main__":
    main()