// EMU-RUNTIME-COPY-SIDE-01: Verify cudaMemcpy3D with 1D layered cudaArray_t
// derives memory side (device vs host) from the pointer allocation rather than
// cudaMemcpyKind, matching GB10 hardware semantics for cudaMemcpyDefault and
// mislabelled kinds when ysize != 1.

#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>
#include <cuda.h>

#include "check.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static void check_1d_layered_copy_side(bool is_device_ptr, bool is_upload, cudaMemcpyKind kind) {
  const size_t width = 4;    // 4 texels per layer
  const size_t layers = 3;   // 3 layers
  const size_t pitch = 32;   // 32 bytes per row (width*4 = 16 bytes + padding)
  const size_t ysize = 5;    // != 1: host layers are pitch*ysize apart, device layers are pitch apart
  const size_t total_bytes = pitch * ysize * layers;

  cudaChannelFormatDesc desc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);
  cudaArray_t arr = nullptr;
  CHECK_RUNTIME(cudaMalloc3DArray(&arr, &desc, make_cudaExtent(width, 0, layers), cudaArrayLayered) == cudaSuccess);
  CHECK_RUNTIME(arr != nullptr);

  // Initialize array with known sentinel pattern via standard host upload (ysize=1)
  std::vector<uint8_t> init_buf(pitch * layers, 0xAA);
  for (size_t z = 0; z < layers; ++z) {
    uint32_t* row = reinterpret_cast<uint32_t*>(init_buf.data() + z * pitch);
    for (size_t x = 0; x < width; ++x) row[x] = static_cast<uint32_t>(0x1000u + z * 0x100u + x);
  }
  {
    cudaMemcpy3DParms p{};
    p.srcPtr = make_cudaPitchedPtr(init_buf.data(), pitch, width, 1);
    p.dstArray = arr;
    p.extent = make_cudaExtent(width, 1, layers);
    p.kind = cudaMemcpyHostToDevice;
    CHECK_RUNTIME(cudaMemcpy3D(&p) == cudaSuccess);
  }

  std::vector<uint8_t> host_buf(total_bytes, 0x55);
  void* dev_buf = nullptr;
  if (is_device_ptr) {
    CHECK_RUNTIME(cudaMalloc(&dev_buf, total_bytes) == cudaSuccess);
    CHECK_RUNTIME(cudaMemset(dev_buf, 0x55, total_bytes) == cudaSuccess);
  }

  const size_t expected_layer_stride = is_device_ptr ? pitch : (pitch * ysize);

  if (is_upload) {
    // Write distinct values at expected_layer_stride * z (and poison at the other stride)
    std::vector<uint8_t> staging(total_bytes, 0xCC);
    for (size_t z = 0; z < layers; ++z) {
      uint32_t* row = reinterpret_cast<uint32_t*>(staging.data() + z * expected_layer_stride);
      for (size_t x = 0; x < width; ++x) row[x] = static_cast<uint32_t>(0x2000u + z * 0x100u + x);
    }
    if (is_device_ptr) {
      CHECK_RUNTIME(cudaMemcpy(dev_buf, staging.data(), total_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    } else {
      host_buf = staging;
    }

    cudaMemcpy3DParms p{};
    p.srcPtr = make_cudaPitchedPtr(is_device_ptr ? dev_buf : host_buf.data(), pitch, width, ysize);
    p.dstArray = arr;
    p.extent = make_cudaExtent(width, 1, layers);
    p.kind = kind;
    CHECK_RUNTIME(cudaMemcpy3D(&p) == cudaSuccess);

    // Read back with ysize=1 host copy and verify all 3 layers match
    std::vector<uint8_t> readback(pitch * layers, 0);
    cudaMemcpy3DParms rb{};
    rb.srcArray = arr;
    rb.dstPtr = make_cudaPitchedPtr(readback.data(), pitch, width, 1);
    rb.extent = make_cudaExtent(width, 1, layers);
    rb.kind = cudaMemcpyDeviceToHost;
    CHECK_RUNTIME(cudaMemcpy3D(&rb) == cudaSuccess);

    for (size_t z = 0; z < layers; ++z) {
      const uint32_t* row = reinterpret_cast<const uint32_t*>(readback.data() + z * pitch);
      for (size_t x = 0; x < width; ++x) {
        const uint32_t want = static_cast<uint32_t>(0x2000u + z * 0x100u + x);
        if (row[x] != want) {
          std::fprintf(stderr, "upload mismatch dev=%d kind=%d z=%zu x=%zu got=0x%x want=0x%x\n",
                       (int)is_device_ptr, (int)kind, z, x, row[x], want);
          CHECK_RUNTIME(false);
        }
      }
    }
  } else {
    cudaMemcpy3DParms p{};
    p.srcArray = arr;
    p.dstPtr = make_cudaPitchedPtr(is_device_ptr ? dev_buf : host_buf.data(), pitch, width, ysize);
    p.extent = make_cudaExtent(width, 1, layers);
    p.kind = kind;
    CHECK_RUNTIME(cudaMemcpy3D(&p) == cudaSuccess);

    std::vector<uint8_t> check_buf(total_bytes, 0);
    if (is_device_ptr) {
      CHECK_RUNTIME(cudaMemcpy(check_buf.data(), dev_buf, total_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    } else {
      check_buf = host_buf;
    }

    for (size_t z = 0; z < layers; ++z) {
      const uint32_t* row = reinterpret_cast<const uint32_t*>(check_buf.data() + z * expected_layer_stride);
      for (size_t x = 0; x < width; ++x) {
        const uint32_t want = static_cast<uint32_t>(0x1000u + z * 0x100u + x);
        if (row[x] != want) {
          std::fprintf(stderr, "download mismatch dev=%d kind=%d z=%zu x=%zu got=0x%x want=0x%x\n",
                       (int)is_device_ptr, (int)kind, z, x, row[x], want);
          CHECK_RUNTIME(false);
        }
      }
    }
    // Verify the wrong stride for z=1 was NOT overwritten
    const size_t wrong_stride = is_device_ptr ? (pitch * ysize) : pitch;
    const uint32_t* wrong_row = reinterpret_cast<const uint32_t*>(check_buf.data() + wrong_stride);
    CHECK_RUNTIME(wrong_row[0] == 0x55555555u);
  }

  if (dev_buf) CHECK_RUNTIME(cudaFree(dev_buf) == cudaSuccess);
  CHECK_RUNTIME(cudaFreeArray(arr) == cudaSuccess);
}

int main() {
  // All 6 OTHER_KIND cases from tests/texture/check.py (EMU-RUNTIME-COPY-SIDE-01):
  // 1. host-in/kind-other (host ptr with mislabelled D2D kind)
  check_1d_layered_copy_side(/*is_device=*/false, /*is_upload=*/true, cudaMemcpyDeviceToDevice);
  // 2. host-out/kind-other (host ptr with mislabelled D2D kind)
  check_1d_layered_copy_side(/*is_device=*/false, /*is_upload=*/false, cudaMemcpyDeviceToDevice);
  // 3. device-in/kind-default
  check_1d_layered_copy_side(/*is_device=*/true, /*is_upload=*/true, cudaMemcpyDefault);
  // 4. device-in/kind-other (device ptr with mislabelled H2D kind)
  check_1d_layered_copy_side(/*is_device=*/true, /*is_upload=*/true, cudaMemcpyHostToDevice);
  // 5. device-out/kind-default
  check_1d_layered_copy_side(/*is_device=*/true, /*is_upload=*/false, cudaMemcpyDefault);
  // 6. device-out/kind-other (device ptr with mislabelled D2H kind)
  check_1d_layered_copy_side(/*is_device=*/true, /*is_upload=*/false, cudaMemcpyDeviceToHost);

  // Also test standard kinds as baseline controls:
  check_1d_layered_copy_side(false, true, cudaMemcpyHostToDevice);
  check_1d_layered_copy_side(false, false, cudaMemcpyDeviceToHost);
  check_1d_layered_copy_side(false, true, cudaMemcpyDefault);
  check_1d_layered_copy_side(false, false, cudaMemcpyDefault);
  check_1d_layered_copy_side(true, true, cudaMemcpyDeviceToDevice);
  check_1d_layered_copy_side(true, false, cudaMemcpyDeviceToDevice);

  std::printf("check_runtime_copy_side: all 12 1D-layered copy-side cases passed\n");
  return 0;
}
