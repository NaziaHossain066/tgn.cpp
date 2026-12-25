"""Load pickles of numpy arrays / pandas DataFrames without reading their large data buffers into memory,
and stream the items of large pickled dicts.

lazy_load(path): returns the unpickled object, but every array whose data is a large in-band buffer
(protocol 5: numpy's _frombuffer path, used by pandas.to_pickle and numpy >= 1.16 with protocol 5; or a
top-level protocol-4 ndarray) comes back as a read-only np.memmap into the pickle file itself.

iter_dict_items(path, batch): yields lists of (key, value) from a pickled dict, a batch at a time,
without building the dict (pure-Python unpickler; its memo is pruned of per-item objects as it goes).
"""
import io
import os
import pickle
import pickletools
import struct

import numpy as np

_OPS = {op.code.encode("latin-1")[0]: op for op in pickletools.opcodes}
_BIG = 1 << 20                    # buffers at least this large are mapped, not read
_MARK = b"\x00LAZYPKLBUF\x00"     # 12 bytes + 4-byte index


def _scan(path, big=_BIG):
    """Walk the opcodes of a pickle file without reading large byte arguments. Returns the bytes of a
    stub pickle (large buffers replaced by short marker bytes) and the (offset, length) of each buffer."""
    out = io.BytesIO()
    bufs = []
    with open(path, "rb") as f:
        while True:
            pos = f.tell()
            c = f.read(1)
            if not c:
                raise ValueError(f"{path}: truncated pickle (no STOP)")
            op = _OPS[c[0]]
            a = op.arg
            if a is None:
                out.write(c)
            elif a.name in ("bytes8", "bytearray8", "bytes4"):
                fmt = "<Q" if a.name != "bytes4" else "<I"
                n = struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
                if n >= big:
                    m = _MARK + struct.pack("<I", len(bufs))
                    bufs.append((f.tell(), n))
                    f.seek(n, 1)
                    # same opcode kind, short marker payload
                    out.write(c + struct.pack(fmt, len(m)) + m)
                else:
                    out.write(c + struct.pack(fmt, n) + f.read(n))
            elif a.n >= 0:
                out.write(c + f.read(a.n))
            elif a.n == pickletools.UP_TO_NEWLINE:
                out.write(c + f.readline() + (f.readline() if a.name == "stringnl_noescape_pair" else b""))
            else:
                width = {pickletools.TAKEN_FROM_ARGUMENT1: 1, pickletools.TAKEN_FROM_ARGUMENT4: 4,
                         pickletools.TAKEN_FROM_ARGUMENT4U: 4, pickletools.TAKEN_FROM_ARGUMENT8U: 8}[a.n]
                raw = f.read(width)
                n = int.from_bytes(raw, "little", signed=(a.n == pickletools.TAKEN_FROM_ARGUMENT4))
                out.write(c + raw + f.read(n))
            if op.name == "STOP":
                break
    return out.getvalue(), bufs


class _Proto4Array:
    """Stand-in for numpy's protocol-4 _reconstruct: collects the state, becomes an array afterwards."""

    def __init__(self, *a):
        self.state = None

    def __setstate__(self, state):
        self.state = state


def lazy_load(path, big=_BIG):
    stub, bufs = _scan(path, big)

    def data_of(buf):
        b = bytes(buf)
        if len(b) == len(_MARK) + 4 and b.startswith(_MARK):
            return bufs[struct.unpack("<I", b[len(_MARK):])[0]]
        return None

    def frombuffer(buf, dtype, shape, order):
        loc = data_of(buf)
        if loc is None:
            return np.frombuffer(buf, dtype=dtype).reshape(shape, order=order)
        off, n = loc
        return np.memmap(path, dtype=dtype, mode="r", offset=off, shape=tuple(shape), order=order)

    def make(proto4):
        class U(pickle.Unpickler):
            def find_class(self, mod, name):
                if name == "_frombuffer" and mod in ("numpy.core.numeric", "numpy._core.numeric"):
                    return frombuffer
                if proto4 and name == "_reconstruct" and mod in ("numpy.core.multiarray", "numpy._core.multiarray"):
                    return _Proto4Array
                return super().find_class(mod, name)
        return U(io.BytesIO(stub))

    try:
        obj = make(False).load()
    except (ValueError, TypeError):
        # a protocol-3/4 ndarray whose (marker-replaced) buffer went through numpy's _reconstruct:
        # mappable when it is the whole file (e.g. a pickled feature matrix); otherwise load normally
        try:
            obj = make(True).load()
        except Exception:
            obj = None
        if not isinstance(obj, _Proto4Array):
            import warnings
            warnings.warn(f"{os.path.basename(path)}: old pickle protocol, its arrays cannot be memory-mapped; "
                          f"loading it fully ({os.path.getsize(path) / 2**30:.2f} GB)")
            with open(path, "rb") as f:
                return pickle.load(f)
    if isinstance(obj, _Proto4Array):               # top-level protocol-4 ndarray
        _, shape, dtype, fortran, raw = obj.state
        loc = data_of(raw)
        order = "F" if fortran else "C"
        if loc is None:
            return np.frombuffer(raw, dtype=dtype).reshape(shape, order=order)
        return np.memmap(path, dtype=dtype, mode="r", offset=loc[0], shape=tuple(shape), order=order)
    return obj


# ----------------------------------------------------------------------------- streaming dict items
class _DictStream(pickle._Unpickler):
    """Pure-Python unpickler that hands SETITEM(S) of the top-level dict to a callback instead of storing
    them, and forgets per-item memo entries so memory stays flat."""

    def __init__(self, f, sink, batch):
        super().__init__(f)
        self.sink, self.batch, self.pending, self.top = sink, batch, [], None
        self.dispatch = dict(pickle._Unpickler.dispatch)
        self.dispatch[pickle.EMPTY_DICT[0]] = _DictStream._empty_dict
        self.dispatch[pickle.SETITEMS[0]] = _DictStream._setitems
        self.dispatch[pickle.SETITEM[0]] = _DictStream._setitem

    def _empty_dict(self):
        d = {}
        if self.top is None:
            self.top = d
        self.append(d)

    def _emit(self, items):
        self.pending.extend(items)
        if len(self.pending) >= self.batch:
            self.sink(self.pending)
            self.pending = []
            # drop memoized per-item objects (keys, arrays, scalars); keep classes, dtypes, functions, str
            keep = (type, str, bytes, np.dtype)
            self.memo = {k: v for k, v in self.memo.items()
                         if isinstance(v, keep) or callable(v) and not isinstance(v, np.ndarray)}

    def _setitems(self):
        items = self.pop_mark()
        d = self.stack[-1]
        if d is self.top:
            self._emit([(items[i], items[i + 1]) for i in range(0, len(items), 2)])
        else:
            for i in range(0, len(items), 2):
                d[items[i]] = items[i + 1]

    def _setitem(self):
        v = self.stack.pop()
        k = self.stack.pop()
        d = self.stack[-1]
        if d is self.top:
            self._emit([(k, v)])
        else:
            d[k] = v

    def load(self):
        self.dispatch = self.dispatch           # instance dispatch (bound below)
        return super().load()


def iter_dict_items(path, batch=100_000):
    """Yield lists of (key, value) pairs of the pickled dict at `path`."""
    out = []

    def sink(items):
        out.append(items)

    with open(path, "rb") as f:
        u = _DictStream(f, sink, batch)
        # pickle._Unpickler looks dispatch up on the class; route through the instance table
        disp = u.dispatch
        read = u.read if hasattr(u, "read") else None
        u._unframer = pickle._Unframer(f.read, f.readline)
        u.read = u._unframer.read
        u.readinto = u._unframer.readinto
        u.readline = u._unframer.readline
        u.metastack = []
        u.stack = []
        u.append = u.stack.append
        u.proto = 0
        while True:
            key = u.read(1)
            if not key:
                raise EOFError
            if key[0] == pickle.STOP[0]:
                break
            disp[key[0]](u)
            while out:
                yield out.pop(0)
        if u.pending:
            yield u.pending
            u.pending = []


# ----------------------------------------------------------------------------- DataFrame columns, any pandas
class _Rec:
    """Stand-in for any pandas / pyarrow object: records how it was built."""

    def __init__(self, name, args=(), kw=None):
        self.name, self.args, self.kw, self.state = name, args, kw or {}, None

    def __setstate__(self, state):
        self.state = state

    def __repr__(self):
        return f"<{self.name}>"


def _rec_factory(qual):
    class R(_Rec):
        def __new__(cls, *a, **k):         # NEWOBJ calls __new__ only: set the fields here
            o = object.__new__(cls)
            _Rec.__init__(o, qual, a, k)
            return o

        def __init__(self, *a, **k):
            _Rec.__init__(self, qual, a, k)
    R.__name__ = qual.rsplit(".", 1)[-1]
    R.__qualname__ = qual
    return R


def _walk(o, seen=None):
    seen = seen if seen is not None else set()
    if id(o) in seen:
        return
    seen.add(id(o))
    yield o
    if isinstance(o, _Rec):
        for x in (o.args, o.kw, o.state):
            yield from _walk(x, seen)
    elif isinstance(o, dict):
        for k, v in o.items():
            yield from _walk(k, seen)
            yield from _walk(v, seen)
    elif isinstance(o, (list, tuple)):
        for x in o:
            yield from _walk(x, seen)
    elif isinstance(o, slice):
        return


def _strings(o):
    """Column labels found under o: object/str ndarray, list of str, or an arrow string array's buffers."""
    for x in _walk(o):
        if isinstance(x, np.ndarray) and x.dtype.kind in ("O", "U") and x.ndim == 1 and len(x):
            if all(isinstance(v, str) for v in x):
                return [str(v) for v in x]
        if isinstance(x, list) and x and all(isinstance(v, str) for v in x):
            return list(x)
        if hasattr(x, "to_pylist"):                          # real pyarrow array
            try:
                v = x.to_pylist()
                if v and all(isinstance(s, str) for s in v):
                    return v
            except Exception:
                pass
        if isinstance(x, _Rec) and x.name.endswith("_restore_array"):
            got = _arrow_strings(x)
            if got:
                return got
    return None


def _arrow_strings(rec):
    """Decode pyarrow's pickled (large_)string array. Its state is a tuple (type, length, null_count, offset,
    [buffers: validity, offsets, data], [children], ...); located by content, not by position."""
    def as_bytes(b):
        if isinstance(b, (bytes, bytearray, memoryview)):
            return bytes(b)
        if isinstance(b, _Rec) and b.args and isinstance(b.args[0], (bytes, bytearray, memoryview)):
            return bytes(b.args[0])
        return None

    for x in _walk(rec):
        if not (isinstance(x, tuple) and len(x) >= 3 and isinstance(x[1], int)):
            continue
        tname = x[0] if isinstance(x[0], str) else next((a for a in _walk(x[0]) if isinstance(a, str)), "")
        if "string" not in tname and "utf8" not in tname:
            continue
        length = x[1]
        bufs = next((e for e in x[2:] if isinstance(e, list) and len(e) >= 3), None)
        if bufs is None:
            continue
        raw = [as_bytes(b) for b in bufs]
        if raw[1] is None or raw[2] is None:
            continue
        off_dt = np.int64 if "large" in tname else np.int32
        off = np.frombuffer(raw[1], dtype=off_dt)[:length + 1]
        return [raw[2][off[k]:off[k + 1]].decode() for k in range(length)]
    return None


def load_columns(path, big=_BIG):
    """{column name: 1-D array} of a pickled pandas DataFrame, whatever pandas version wrote it and whether or
    not pandas is installed. Large numeric columns are np.memmap views into the pickle file."""
    stub, bufs = _scan(path, big)

    def frombuffer(buf, dtype, shape, order):
        b = bytes(buf)
        if len(b) == len(_MARK) + 4 and b.startswith(_MARK):
            off, n = bufs[struct.unpack("<I", b[len(_MARK):])[0]]
            return np.memmap(path, dtype=dtype, mode="r", offset=off, shape=tuple(shape), order=order)
        return np.frombuffer(b, dtype=dtype).reshape(shape, order=order)

    cache = {}

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name == "_frombuffer" and mod in ("numpy.core.numeric", "numpy._core.numeric"):
                return frombuffer
            if mod.split(".")[0] in ("pandas", "pyarrow"):
                if mod.startswith("pyarrow") and name == "py_buffer":
                    return lambda b: bytes(b)
                if mod.startswith("pyarrow") and name == "type_for_alias":
                    return lambda s: s
                q = f"{mod}.{name}"
                if q not in cache:
                    cache[q] = _rec_factory(q)
                return cache[q]
            return super().find_class(mod, name)

    top = U(io.BytesIO(stub)).load()
    blocks = []                                  # (2-D or 1-D values, placement)
    for x in _walk(top):
        if isinstance(x, _Rec) and (x.name.endswith("_unpickle_block") or x.name.endswith("new_block")):
            vals = next((a for a in x.args if isinstance(a, np.ndarray)), None)
            plc = next((a for a in x.args if isinstance(a, (slice, _Rec)) or
                        (isinstance(a, np.ndarray) and a.dtype.kind == "i" and a is not vals)), None)
            blocks.append((vals, plc))
        elif isinstance(x, dict) and "values" in x and "mgr_locs" in x:          # pandas < 1.x layout
            blocks.append((x["values"], x["mgr_locs"]))
    # column labels: the first axis of the manager (an Index holding strings)
    labels = None
    for x in _walk(top):
        if isinstance(x, _Rec) and ("Index" in x.name or x.name.endswith("_new_Index")):
            labels = _strings(x)
            if labels:
                break
    if not blocks or not labels:
        raise ValueError(f"{path}: could not find the DataFrame's blocks / column labels")
    cols = {}
    for vals, plc in blocks:
        if isinstance(plc, _Rec):                 # BlockPlacement(slice | array)
            plc = next((a for a in _walk(plc) if isinstance(a, (slice, np.ndarray))), None)
        if isinstance(plc, slice):
            pos = list(range(*plc.indices(len(labels))))
        else:
            pos = [int(v) for v in np.asarray(plc).ravel()]
        v2 = vals if vals.ndim == 2 else vals.reshape(1, -1)
        for r, p in enumerate(pos):
            cols[labels[p]] = v2[r]
    return cols