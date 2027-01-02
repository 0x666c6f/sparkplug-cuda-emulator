# Surfaces written by many blocks and warps, under every block and warp order

[probe.cpp](probe.cpp) is unchanged CUDA source for nvcc and for the emulator. Each of its 8 scenarios writes a surface
from several blocks of several warps (1D, 2D, 3D, 1D layered, 2D layered, cubemap, cubemap layered, and one where many
threads write the same value to a texel, threads outside the row write in Zero mode and readers outside it read in
Clamp mode), then reads it back in a second launch at places written by other blocks. Each texel has one writer or
writers of one value, and no surface is read in the launch that writes it (undefined in CUDA), so a GB10 gives one
answer: GB10 gate job 3032 (gb10-probe, nvcc 13.5 for sm_121) ran all of them 5 times in one process with the same
bytes each time ([gb10_stdout.txt](gb10_stdout.txt)).

[orders.py](orders.py) runs each scenario under 6 orders (`CUDA_EMU_BLOCK_ORDER` / `CUDA_EMU_WARP_ORDER`: unset,
ascending, descending, seeded:5 / seeded:7, seeded:11 / interleaved:3, descending / interleaved:1) and requires the
GB10's bytes under each.

| Test | What it holds |
|---|---|
| `surface_schedule_orders_1d`, `_2d`, `_3d`, `_1d_layered`, `_2d_layered`, `_cubemap`, `_cubemap_layered`, `_overlap` | the scenario's bytes equal the GB10's under all 6 orders |
| `surface_schedule_orders_control` | [control.cpp](control.cpp): lane 0 of every warp of 16 blocks writes its ticket to one texel; the orders give different last writers (6 under 6 orders), so they do reach surface launches |
| `surface_schedule_orders_damaged` | a capture with one changed nibble is refused, for every scenario |
| `surface_schedule_orders_installed` | all 8 scenarios under all 6 orders from a consumer built on a relocated install |

## The other surface folders: why they are not run under the orders

- 189 boundary and object folders (`surface_{1d,2d,3d,1d_layered,2d_layered,cubemap,cubemap_layered}_*`, and the
  surface_array and lifecycle folders with kernels): every surface access is by thread 0 of block 0
  (`if (threadIdx.x != 0 || blockIdx.x != 0) return;`), so no order has two threads to put in another order.
- `surface_1d_layered_trap_last_x_read_guards` and `_write_uint4`: one thread on the GB10 (`<<<1, 1>>>`), the same
  single access in the emulator.
- `surface` and `ptx_surface`: one block of one warp, whose 32 lanes write the same bytes at the same place; block and
  warp orders have a single block and a single warp to schedule.
- `surface_types`, `surface_array_flags`: no kernel (signatures and host calls).
