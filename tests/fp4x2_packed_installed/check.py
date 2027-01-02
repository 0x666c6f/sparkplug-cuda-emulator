# SPDX-License-Identifier: Apache-2.0
"""fp4x2_packed against a moved installation: the CUDA source and GB10 check of tests/fp4x2_packed, and one changed installed constructor."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'small_float'))
from relocated_twin import replay  # noqa: E402

replay('fp4x2_packed', {'packed': 'packed.cu'}, ['packed', 'CXX', 'EMU'], 'cuda_fp4.h', '__nv_fp4x2_e2m1',
       ('explicit __nv_fp4x2_e2m1(float2 x) : __x(__nv_cvt_float2_to_fp4x2(x, __NV_E2M1, cudaRoundNearest)) {}',
        'explicit __nv_fp4x2_e2m1(float2 x) : __x(__nv_cvt_float2_to_fp4x2(x, __NV_E2M1, cudaRoundZero)) {}'),
       sys.argv[1:], optimized=())
