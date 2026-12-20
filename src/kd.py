"""Python wrapper around the C k-d tree (libkdtree.so)."""
import ctypes, os
import numpy as np

_lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libkdtree.so"))
_D = ctypes.POINTER(ctypes.c_double); _I = ctypes.POINTER(ctypes.c_int); _L = ctypes.POINTER(ctypes.c_long)
_lib.kd_build.restype = ctypes.c_void_p
_lib.kd_build.argtypes = [_D, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.kd_query.argtypes = [ctypes.c_void_p, _D, ctypes.c_int, _I, _D, _L, _L]
_lib.kd_nnodes.argtypes = [ctypes.c_void_p]; _lib.kd_nnodes.restype = ctypes.c_int
_lib.kd_free.argtypes = [ctypes.c_void_p]

RULES = {"cyclic": 0, "spread": 1}

class KDTree:
    def __init__(self, X, leafsize=16, rule="cyclic"):
        self.X = np.ascontiguousarray(X, dtype=np.float64)
        n, d = self.X.shape
        self.d = d
        self._h = _lib.kd_build(self.X.ctypes.data_as(_D), n, d, leafsize, RULES[rule])

    def query(self, Q):
        Q = np.ascontiguousarray(Q, dtype=np.float64)
        m = Q.shape[0]
        idx = np.empty(m, np.int32); d2 = np.empty(m); dc = np.empty(m, np.int64); nc = np.empty(m, np.int64)
        _lib.kd_query(self._h, Q.ctypes.data_as(_D), m, idx.ctypes.data_as(_I), d2.ctypes.data_as(_D),
                      dc.ctypes.data_as(_L), nc.ctypes.data_as(_L))
        return idx, np.sqrt(d2), dc, nc

    @property
    def nnodes(self):
        return _lib.kd_nnodes(self._h)

    def __del__(self):
        if getattr(self, "_h", None):
            _lib.kd_free(self._h); self._h = None
