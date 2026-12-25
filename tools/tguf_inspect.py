"""Inspect one or two .tguf files: header, section sizes, logical vs allocated size.

    python tguf_inspect.py lastfm_old.tguf               # describe one file
    python tguf_inspect.py lastfm_old.tguf lastfm_new.tguf  # also compare section by section
"""
import hashlib
import os
import struct
import sys

PAGE = 4096
FIELDS = (
    "magic", "version", "num_edges", "num_labels", "num_nodes", "msg_dim",
    "label_dim", "node_feat_dim", "negatives_start_e_id", "negatives_per_edge",
    "src_offset", "dst_offset", "time_offset", "msg_offset", "neg_dst_offset",
    "label_n_id_offset", "label_time_offset", "label_target_offset",
    "node_feat_offset", "val_start", "test_start",
)
GIB = 2**30


def header(path):
    with open(path, "rb") as f:
        return dict(zip(FIELDS, struct.unpack(f"<{len(FIELDS)}Q", f.read(8 * len(FIELDS)))))


def sections(h):
    """(name, offset, bytes actually used) for every present section."""
    E, L = h["num_edges"], h["num_labels"]
    out = [("header", 0, 8 * len(FIELDS)),
           ("src", h["src_offset"], 8 * E), ("dst", h["dst_offset"], 8 * E),
           ("time", h["time_offset"], 8 * E), ("msg", h["msg_offset"], 4 * E * h["msg_dim"])]
    if h["negatives_per_edge"]:
        out.append(("neg_dst", h["neg_dst_offset"],
                    8 * (E - h["negatives_start_e_id"]) * h["negatives_per_edge"]))
    if h["node_feat_dim"]:
        out.append(("node_feat", h["node_feat_offset"], 4 * h["num_nodes"] * h["node_feat_dim"]))
    if L:
        out += [("label_n_id", h["label_n_id_offset"], 8 * L),
                ("label_time", h["label_time_offset"], 8 * L),
                ("label_target", h["label_target_offset"], 4 * L * h["label_dim"])]
    return out


def describe(path):
    h = header(path)
    st = os.stat(path)
    print(f"\n== {path}")
    print(f"logical size   (ls -l): {st.st_size / GIB:8.3f} GiB  ({st.st_size} B)")
    print(f"allocated size (du)   : {st.st_blocks * 512 / GIB:8.3f} GiB"
          + ("   <- sparse/compressed: du and ls disagree" if st.st_blocks * 512 < 0.95 * st.st_size else ""))
    print(f"magic ok: {h['magic'] == 0x54474E42494E3031}, version {h['version']}")
    for k in ("num_edges", "num_labels", "msg_dim", "label_dim", "negatives_per_edge",
              "negatives_start_e_id", "val_start", "test_start"):
        print(f"  {k:22s} {h[k]}")
    print("  section          offset (B)      size (GiB)")
    for name, off, n in sections(h):
        print(f"  {name:14s} {off:14d} {n / GIB:12.3f}")
    return h


def digest(path, off, n, chunk=64 << 20):
    m = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as f:
        f.seek(off)
        while n > 0:
            b = f.read(min(chunk, n))
            if not b:
                break
            m.update(b)
            n -= len(b)
    return m.hexdigest(), n == 0


if __name__ == "__main__":
    paths = sys.argv[1:]
    hs = [describe(p) for p in paths]
    if len(hs) == 2:
        a, b = hs
        print("\n== header differences")
        diff = [k for k in FIELDS if a[k] != b[k]]
        for k in diff:
            print(f"  {k:22s} {a[k]:>14} vs {b[k]:>14}")
        if not diff:
            print("  none")
        print("\n== section contents")
        sb = {name: (off, n) for name, off, n in sections(b)}
        for name, off, n in sections(a):
            if name not in sb:
                print(f"  {name:14s} only in the first file")
                continue
            (da, ca), (db, cb) = digest(paths[0], off, n), digest(paths[1], *sb[name])
            same = "identical" if (da == db and ca and cb) else "DIFFERENT"
            print(f"  {name:14s} {same}" + ("" if ca and cb else "  (file shorter than the section)"))