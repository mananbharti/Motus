"""The inner loops of two baselines in C, compiled on first use.

videoctx finds shots with OpenCV's compiled code and mpdecimate is a filter of FFmpeg, so neither
should be charged for being rebuilt in Python. The NumPy versions next to the callers do the same
integer arithmetic and take over where there is no C compiler, or when ``MOTUS_BENCH_NUMPY`` is
set; the results are equal either way (``tests/test_external.py``).
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
from ctypes import POINTER, c_int, c_int32, c_int64, c_uint8
from functools import cache
from pathlib import Path

log = logging.getLogger("bench")

PIXELS, TABLE = POINTER(c_uint8), POINTER(c_int32)

CACHE = Path(__file__).parent / "cache" / "native"
FLAGS = ("-O3", "-march=native", "-shared", "-fPIC")
SOURCE = r"""
#include <stdint.h>
#include <stdlib.h>

/* external.Shrink, external.hsv and the change since the last frame, for one BGRA picture. x and y
   are the two taps of every output column and row (first, second, weight, weight); last holds
   hue, saturation and value of the frame before and receives those of this one. Returns the sum
   of the absolute changes. */
int64_t change(const uint8_t *src, int64_t stride, int w, int h, const int32_t *x,
               const int32_t *y, const int32_t *sdiv, const int32_t *hdiv, int32_t *last)
{
    const int32_t *x0 = x, *x1 = x + w, *ax = x + 2 * w, *bx = x + 3 * w;
    int64_t sum = 0;
    for (int j = 0; j < h; j++) {
        const uint8_t *r0 = src + y[j] * stride, *r1 = src + y[h + j] * stride;
        const int32_t ay = y[2 * h + j], by = y[3 * h + j];
        for (int i = 0; i < w; i++) {
            int32_t p[3];
            for (int c = 0; c < 3; c++) {
                int32_t top = (r0[4 * x0[i] + c] * ax[i] + r0[4 * x1[i] + c] * bx[i]) >> 4;
                int32_t low = (r1[4 * x0[i] + c] * ax[i] + r1[4 * x1[i] + c] * bx[i]) >> 4;
                p[c] = (((top * ay) >> 16) + ((low * by) >> 16) + 2) >> 2;
            }
            int32_t b = p[0], g = p[1], r = p[2];
            int32_t v = b > g ? b : g, m = b < g ? b : g;
            v = v > r ? v : r;
            m = m < r ? m : r;
            int32_t d = v - m;
            int32_t s = (d * sdiv[v] + 2048) >> 12;
            int32_t u = v == r ? g - b : v == g ? b - r + 2 * d : r - g + 4 * d;
            u = (u * hdiv[d] + 2048) >> 12;
            if (u < 0) u += 180;
            int32_t *o = last + 3 * ((int64_t)j * w + i);
            sum += abs(u - o[0]) + abs(s - o[1]) + abs(v - o[2]);
            o[0] = u; o[1] = s; o[2] = v;
        }
    }
    return sum;
}

/* methods.differs: vf_mpdecimate's diff_planes. */
int differs(const uint8_t *a, int64_t as, const uint8_t *b, int64_t bs, int w, int h,
            int hi, int lo, int allowed)
{
    int changed = 0;
    for (int y = 0; y < h - 7; y += 4)
        for (int x = 8; x < w - 7; x += 4) {
            const uint8_t *p = a + y * as + x, *q = b + y * bs + x;
            int sad = 0;
            for (int j = 0; j < 8; j++, p += as, q += bs)
                for (int i = 0; i < 8; i++) sad += abs(p[i] - q[i]);
            if (sad > hi) return 1;
            if (sad > lo && ++changed > allowed) return 1;
        }
    return 0;
}
"""


@cache
def loops() -> ctypes.CDLL | None:
    """The compiled functions, or None when NumPy has to do."""
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None or os.environ.get("MOTUS_BENCH_NUMPY"):
        return None
    built = CACHE / (hashlib.sha256((SOURCE + " ".join(FLAGS)).encode()).hexdigest()[:16] + ".so")
    if not built.is_file():
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:  # several processes may get here
            source, out = Path(tmp) / "loops.c", Path(tmp) / "loops.so"
            source.write_text(SOURCE)
            made = subprocess.run(
                [cc, *FLAGS, "-o", str(out), str(source)], capture_output=True, text=True
            )
            if made.returncode != 0:
                log.warning("the baselines' loops do not compile, using NumPy: %s", made.stderr)
                return None
            out.replace(built)
    lib = ctypes.CDLL(str(built))
    lib.change.restype = c_int64
    lib.change.argtypes = [PIXELS, c_int64, c_int, c_int, *[TABLE] * 5]
    lib.differs.restype = c_int
    lib.differs.argtypes = [PIXELS, c_int64, PIXELS, c_int64, *[c_int] * 5]
    return lib
