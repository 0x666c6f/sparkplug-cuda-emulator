#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

// Three allocated planes each contain four 16-byte rows. The operation touches
// a 5 x 3 x 2 subrectangle, leaving complete rows and planes untouched.
constexpr size_t kPitch = 16;
constexpr size_t kWidth = 5;
constexpr size_t kHeight = 3;
constexpr size_t kDepth = 2;
constexpr size_t kAllocatedRows = 4;
constexpr size_t kAllocatedPlanes = 3;
constexpr size_t kLeading = 3;
constexpr size_t kTrailing = 7;
constexpr size_t kPlaneStride = kPitch * kAllocatedRows;
constexpr size_t kRegionSize = kPlaneStride * kAllocatedPlanes;
constexpr size_t kAllocationSize = kLeading + kRegionSize + kTrailing;
constexpr uint8_t kValue = 0xA5;

enum class Region {
  leading,
  touched,
  row_padding,
  untouched_row,
  untouched_plane,
  trailing,
};

const char* region_name(Region region) {
  switch (region) {
    case Region::leading: return "leading guard";
    case Region::touched: return "touched";
    case Region::row_padding: return "row padding";
    case Region::untouched_row: return "untouched row";
    case Region::untouched_plane: return "untouched plane";
    case Region::trailing: return "trailing guard";
  }
  return "unknown";
}

Region region_at(size_t index) {
  if (index < kLeading) return Region::leading;
  if (index >= kLeading + kRegionSize) return Region::trailing;

  const size_t offset = index - kLeading;
  const size_t plane = offset / kPlaneStride;
  const size_t within_plane = offset % kPlaneStride;
  const size_t row = within_plane / kPitch;
  const size_t column = within_plane % kPitch;
  if (plane >= kDepth) return Region::untouched_plane;
  if (row >= kHeight) return Region::untouched_row;
  return column < kWidth ? Region::touched : Region::row_padding;
}

std::vector<uint8_t> initial_pattern() {
  std::vector<uint8_t> bytes(kAllocationSize);
  for (size_t i = 0; i < bytes.size(); ++i) {
    // This is always below 0xA5 and 0xFF, making every write visible.
    bytes[i] = static_cast<uint8_t>(1u + ((i * 37u + 11u) & 0x7fu));
  }
  return bytes;
}

bool check_cuda(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
  std::fprintf(stderr, "%s: %s (%d)\n", operation, cudaGetErrorString(status),
               static_cast<int>(status));
  return false;
}

bool allocate_and_upload(void*& device, const std::vector<uint8_t>& initial) {
  if (!check_cuda(cudaMalloc(&device, kAllocationSize), "cudaMalloc")) return false;
  if (!check_cuda(cudaMemcpy(device, initial.data(), initial.size(),
                             cudaMemcpyHostToDevice),
                  "host-to-device upload")) {
    cudaFree(device);
    device = nullptr;
    return false;
  }
  return true;
}

// Return 0 for a match, 1 for a byte mismatch, and 2 for an operational error.
int pitched_case(bool wrong_plane_stride) {
  void* device = nullptr;
  const std::vector<uint8_t> initial = initial_pattern();
  if (!allocate_and_upload(device, initial)) return 2;

  // The plane stride is pitch * ysize. Increasing ysize by one deliberately
  // moves later planes by one row while all accessed bytes remain in bounds.
  const size_t api_ysize = kAllocatedRows + (wrong_plane_stride ? 1u : 0u);
  const cudaPitchedPtr pitched = make_cudaPitchedPtr(
      static_cast<uint8_t*>(device) + kLeading, kPitch, kWidth, api_ysize);
  const cudaExtent extent = make_cudaExtent(kWidth, kHeight, kDepth);
  const cudaError_t status = cudaMemset3D(pitched, kValue, extent);

  std::vector<uint8_t> observed(kAllocationSize, 0);
  const bool copied = check_cuda(
      cudaMemcpy(observed.data(), device, observed.size(), cudaMemcpyDeviceToHost),
      "device-to-host download");
  const bool freed = check_cuda(cudaFree(device), "cudaFree");
  if (status != cudaSuccess) {
    std::fprintf(stderr, "cudaMemset3D: %s (%d)\n", cudaGetErrorString(status),
                 static_cast<int>(status));
    return 2;
  }
  if (!copied || !freed) return 2;

  size_t counts[6] = {};
  for (size_t i = 0; i < observed.size(); ++i) {
    const Region region = region_at(i);
    ++counts[static_cast<size_t>(region)];
    const uint8_t expected = region == Region::touched ? kValue : initial[i];
    if (observed[i] != expected) {
      std::fprintf(stderr,
                   "%s mismatch at byte %zu (%s): got 0x%02x, want 0x%02x\n",
                   wrong_plane_stride ? "wrong-plane-stride" : "nominal", i,
                   region_name(region), static_cast<unsigned>(observed[i]),
                   static_cast<unsigned>(expected));
      return 1;
    }
  }

  if (wrong_plane_stride) {
    std::fprintf(stderr, "wrong-plane-stride unexpectedly matched the correct-stride oracle\n");
    return 3;
  }
  std::printf(
      "nominal layout: %zu touched bytes; %zu leading, %zu row-padding, %zu untouched-row, %zu untouched-plane, and %zu trailing guard bytes unchanged\n",
      counts[static_cast<size_t>(Region::touched)],
      counts[static_cast<size_t>(Region::leading)],
      counts[static_cast<size_t>(Region::row_padding)],
      counts[static_cast<size_t>(Region::untouched_row)],
      counts[static_cast<size_t>(Region::untouched_plane)],
      counts[static_cast<size_t>(Region::trailing)]);
  return 0;
}

bool zero_extent_case() {
  void* device = nullptr;
  const std::vector<uint8_t> initial = initial_pattern();
  if (!allocate_and_upload(device, initial)) return false;

  const cudaPitchedPtr pitched = make_cudaPitchedPtr(
      static_cast<uint8_t*>(device) + kLeading, kPitch, kWidth, kAllocatedRows);
  const cudaExtent extents[] = {
      make_cudaExtent(0, kHeight, kDepth),
      make_cudaExtent(kWidth, 0, kDepth),
      make_cudaExtent(kWidth, kHeight, 0),
  };
  bool status_ok = true;
  for (const cudaExtent& extent : extents) {
    const cudaError_t status = cudaMemset3D(pitched, 0xFF, extent);
    if (status != cudaSuccess) {
      std::fprintf(stderr, "zero extent returned %s (%d), expected cudaSuccess\n",
                   cudaGetErrorString(status), static_cast<int>(status));
      status_ok = false;
    }
  }

  std::vector<uint8_t> observed(kAllocationSize, 0);
  const bool copied = check_cuda(
      cudaMemcpy(observed.data(), device, observed.size(), cudaMemcpyDeviceToHost),
      "zero-extent download");
  const bool freed = check_cuda(cudaFree(device), "zero-extent cudaFree");
  if (!status_ok || !copied || !freed) return false;
  if (observed != initial) {
    for (size_t i = 0; i < observed.size(); ++i) {
      if (observed[i] != initial[i]) {
        std::fprintf(stderr,
                     "zero extent changed byte %zu: got 0x%02x, want 0x%02x\n", i,
                     static_cast<unsigned>(observed[i]), static_cast<unsigned>(initial[i]));
        break;
      }
    }
    return false;
  }
  std::puts("zero extents: cudaSuccess; allocation unchanged");
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "--wrong-plane-stride") == 0) {
    return pitched_case(true);
  }
  if (argc != 1) {
    std::fprintf(stderr, "usage: %s [--wrong-plane-stride]\n", argv[0]);
    return 64;
  }
  if (pitched_case(false) != 0 || !zero_extent_case()) return 1;
  std::puts("pitched 3D memset: PASS");
  return 0;
}
