# SPDX-License-Identifier: Apache-2.0
"""fp6_e2m3_scalar against a moved installation: the CUDA source and GB10 check of tests/fp6_e2m3_scalar, and one changed installed constructor."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'small_float'))
from relocated_twin import replay  # noqa: E402

replay('fp6_e2m3_scalar', {'scalar': 'scalar.cu', 'specials': 'specials.cpp'}, ['scalar', 'specials', 'CXX', 'EMU'], 'cuda_fp6.h', '__nv_fp6_e2m3',
       ('explicit __nv_fp6_e2m3(float x) : __x(__nv_cvt_float_to_fp6(x, __NV_E2M3, cudaRoundNearest)) {}',
        'explicit __nv_fp6_e2m3(float x) : __x(__nv_cvt_float_to_fp6(x, __NV_E2M3, cudaRoundZero)) {}'),
       sys.argv[1:], optimized=('specials',))
