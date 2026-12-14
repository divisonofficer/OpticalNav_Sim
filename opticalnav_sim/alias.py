"""Alias tables (Walker / Vose) for many discrete distributions at once: one row of a cells x n matrix each.

The render server's light grid samples a light per cell from such a table. Building it again when the lights change
(a lighting scenario turns most of them off) took 28 s in numpy for 5,940 cells x 976 lights; this compiles a small
C loop once (gcc, cached under ~/.cache/opticalnav_sim) and takes milliseconds. Without a compiler the numpy version
runs, with the same result.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path

import numpy as np

_C = r"""
#include <stdint.h>
#include <stdlib.h>
/* rows x n pdf (each row sums to 1) -> prob (float) and alias (uint32), Vose's method per row */
void alias_rows(const double *pdf, int64_t rows, int64_t n, float *prob, uint32_t *alias) {
    double *q = (double *) malloc(sizeof(double) * n);
    int64_t *small = (int64_t *) malloc(sizeof(int64_t) * n), *large = (int64_t *) malloc(sizeof(int64_t) * n);
    for (int64_t r = 0; r < rows; ++r) {
        const double *p = pdf + r * n;
        float *pr = prob + r * n;
        uint32_t *al = alias + r * n;
        int64_t ns = 0, nl = 0;
        for (int64_t i = 0; i < n; ++i) {
            q[i] = p[i] * (double) n;
            pr[i] = 1.0f;
            al[i] = (uint32_t) i;
            if (q[i] < 1.0) small[ns++] = i; else large[nl++] = i;
        }
        while (ns > 0 && nl > 0) {
            int64_t s = small[--ns], l = large[nl - 1];
            pr[s] = (float) q[s];
            al[s] = (uint32_t) l;
            q[l] -= 1.0 - q[s];
            if (q[l] < 1.0) { --nl; small[ns++] = l; }
        }
        /* what is left is 1 up to rounding: always itself */
    }
    free(q); free(small); free(large);
}
"""

_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib or None
    try:
        tag = hashlib.sha1(_C.encode()).hexdigest()[:12]
        cache = Path(os.environ.get("OPTICALNAV_SIM_CACHE", Path.home() / ".cache" / "opticalnav_sim")) / "native"
        so = cache / f"alias_{tag}.so"
        if not so.exists():
            cache.mkdir(parents=True, exist_ok=True)
            src = cache / f"alias_{tag}.c"
            src.write_text(_C)
            tmp = so.with_name(f".{so.name}.{os.getpid()}")
            subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", str(tmp), str(src)], check=True,
                           capture_output=True, timeout=120)
            os.replace(tmp, so)
        lib = ctypes.CDLL(str(so))
        lib.alias_rows.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p]
        lib.alias_rows.restype = None
        _lib = lib
    except (OSError, subprocess.SubprocessError):
        _lib = False
    return _lib or None


def _numpy(pdf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The same tables in numpy: n rounds, each settling one small entry of every row (slow for wide rows)."""
    rows_n, n = pdf.shape
    q = pdf * n
    prob, alias = np.ones_like(q), np.tile(np.arange(n), (rows_n, 1))
    done = np.zeros_like(q, bool)
    rows = np.arange(rows_n)
    for _ in range(n - 1):
        qs = np.where(done, np.inf, q)
        s_ = qs.argmin(1)
        ql = np.where(done, -np.inf, q)
        ql[rows, s_] = -np.inf
        l_ = ql.argmax(1)
        small = qs[rows, s_] < 1.0
        r = rows[small]
        prob[r, s_[small]] = q[r, s_[small]]
        alias[r, s_[small]] = l_[small]
        q[r, l_[small]] -= 1.0 - q[r, s_[small]]
        done[r, s_[small]] = True
        if not small.any():
            break
    return np.clip(prob, 0, 1).astype(np.float32), alias.astype(np.uint32)


def tables(pdf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(prob float32, alias uint32), each the shape of ``pdf`` (rows of probabilities summing to 1)."""
    pdf = np.ascontiguousarray(pdf, np.float64)
    lib = _load()
    if lib is None:
        return _numpy(pdf)
    prob = np.empty(pdf.shape, np.float32)
    alias = np.empty(pdf.shape, np.uint32)
    lib.alias_rows(pdf.ctypes.data, pdf.shape[0], pdf.shape[1], prob.ctypes.data, alias.ctypes.data)
    return np.clip(prob, 0, 1), alias
