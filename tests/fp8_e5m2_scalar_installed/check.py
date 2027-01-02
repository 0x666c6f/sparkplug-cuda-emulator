# SPDX-License-Identifier: Apache-2.0
"""fp8_e5m2_scalar against a moved installation: the CUDA source and GB10 check of tests/fp8_e5m2_scalar, and one changed installed constructor."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'small_float'))
from relocated_twin import replay  # noqa: E402

replay('fp8_e5m2_scalar', {'scalar': 'scalar.cu', 'specials': 'specials.cpp'}, ['scalar', 'specials', 'CXX', 'EMU'], 'cuda_fp8.h', '__nv_fp8_e5m2',
       ('explicit __nv_fp8_e5m2(float x) : __x(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E5M2)) {}',
        'explicit __nv_fp8_e5m2(float x) : __x(__nv_cvt_float_to_fp8(x, __NV_NOSAT, __NV_E5M2)) {}'),
       sys.argv[1:], optimized=('specials',))
