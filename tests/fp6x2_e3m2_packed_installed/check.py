# SPDX-License-Identifier: Apache-2.0
"""fp6x2_e3m2_packed against a moved installation: the CUDA source and GB10 check of tests/fp6x2_e3m2_packed, and one changed installed constructor."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'small_float'))
from relocated_twin import replay  # noqa: E402

replay('fp6x2_e3m2_packed', {'packed': 'packed.cu'}, ['packed', 'CXX', 'EMU'], 'cuda_fp6.h', '__nv_fp6x2_e3m2',
       ('explicit __nv_fp6x2_e3m2(float2 x) : __x(__nv_cvt_float2_to_fp6x2(x, __NV_E3M2, cudaRoundNearest)) {}',
        'explicit __nv_fp6x2_e3m2(float2 x) : __x(__nv_cvt_float2_to_fp6x2(x, __NV_E3M2, cudaRoundZero)) {}'),
       sys.argv[1:], optimized=())
