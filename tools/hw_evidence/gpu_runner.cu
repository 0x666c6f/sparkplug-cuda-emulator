/*
 * Maintainer-owned GPU runner for cuda-emulator hardware evidence bundles.
 *
 * Loads the exact compiled .cubin via the CUDA Driver API (cuModuleLoadDataEx),
 * generates deterministic SplitMix64 inputs from the challenge seed, runs the
 * kernel on the selected GPU, and emits device_props.json + per-batch output
 * fingerprints.
 *
 * Build:
 *   nvcc -O2 -std=c++17 tools/hw_evidence/gpu_runner.cu -lcuda -o /tmp/hw_gpu_runner
 */

#include <cuda.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

static inline uint64_t splitmix64_next(uint64_t& state) {
  state += 0x9E3779B97F4A7C15ULL;
  uint64_t z = state;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

static inline uint64_t batch_seed_u64(uint64_t seed_u64, uint32_t batch_index) {
  uint64_t mixed = seed_u64 ^ ((uint64_t(batch_index) + 1ULL) * 0x9E3779B97F4A7C15ULL);
  return splitmix64_next(mixed);
}

static void check_cu(CUresult res, const char* what) {
  if (res != CUDA_SUCCESS) {
    const char* err_name = nullptr;
    const char* err_str = nullptr;
    cuGetErrorName(res, &err_name);
    cuGetErrorString(res, &err_str);
    std::fprintf(stderr, "CUDA driver error in %s: %s (%s)\n",
                 what, err_name ? err_name : "?", err_str ? err_str : "?");
    std::exit(2);
  }
}

static void check_rt(cudaError_t res, const char* what) {
  if (res != cudaSuccess) {
    std::fprintf(stderr, "CUDA runtime error in %s: %s\n", what, cudaGetErrorString(res));
    std::exit(2);
  }
}

static std::string format_uuid(const cudaUUID_t& u) {
  char buf[64];
  const unsigned char* b = reinterpret_cast<const unsigned char*>(u.bytes);
  std::snprintf(
      buf, sizeof(buf),
      "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
      b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
      b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
  return std::string(buf);
}

static std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    if (c == '\\' || c == '"') {
      out.push_back('\\');
      out.push_back(c);
    } else if (c == '\n') {
      out += "\\n";
    } else {
      out.push_back(c);
    }
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string cubin_path;
  std::string symbol = "_Z9block_sumPKjPj";
  std::string seed_hex;
  std::string out_dir;
  uint32_t batches = 16;
  uint32_t blocks = 8;
  uint32_t threads = 64;
  uint32_t shared_bytes = 8;
  int device_id = 0;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing value for %s\n", arg.c_str());
        std::exit(1);
      }
      return argv[++i];
    };
    if (arg == "--cubin") cubin_path = next();
    else if (arg == "--symbol") symbol = next();
    else if (arg == "--seed") seed_hex = next();
    else if (arg == "--batches") batches = static_cast<uint32_t>(std::stoul(next()));
    else if (arg == "--blocks") blocks = static_cast<uint32_t>(std::stoul(next()));
    else if (arg == "--threads") threads = static_cast<uint32_t>(std::stoul(next()));
    else if (arg == "--shared-bytes") shared_bytes = static_cast<uint32_t>(std::stoul(next()));
    else if (arg == "--device") device_id = std::stoi(next());
    else if (arg == "--out-dir") out_dir = next();
    else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (cubin_path.empty() || seed_hex.empty() || out_dir.empty()) {
    std::fprintf(stderr, "Usage: gpu_runner --cubin FILE --seed HEX16 --out-dir DIR [--symbol NAME] [--batches N]\n");
    return 1;
  }

  uint64_t seed_u64 = std::stoull(seed_hex, nullptr, 16);

  check_rt(cudaSetDevice(device_id), "cudaSetDevice");
  cudaDeviceProp prop{};
  check_rt(cudaGetDeviceProperties(&prop, device_id), "cudaGetDeviceProperties");
  std::string uuid_str = format_uuid(prop.uuid);

  int driver_ver = 0;
  int runtime_ver = 0;
  check_rt(cudaDriverGetVersion(&driver_ver), "cudaDriverGetVersion");
  check_rt(cudaRuntimeGetVersion(&runtime_ver), "cudaRuntimeGetVersion");

  {
    std::ofstream pf(out_dir + "/device_props.json");
    pf << "{\n"
       << "  \"device_index\": " << device_id << ",\n"
       << "  \"name\": \"" << json_escape(prop.name) << "\",\n"
       << "  \"uuid\": \"" << uuid_str << "\",\n"
       << "  \"major\": " << prop.major << ",\n"
       << "  \"minor\": " << prop.minor << ",\n"
       << "  \"multi_processor_count\": " << prop.multiProcessorCount << ",\n"
       << "  \"total_global_mem\": " << prop.totalGlobalMem << ",\n"
       << "  \"shared_mem_per_block\": " << prop.sharedMemPerBlock << ",\n"
       << "  \"warp_size\": " << prop.warpSize << ",\n"
       << "  \"pci_bus_id\": " << prop.pciBusID << ",\n"
       << "  \"pci_device_id\": " << prop.pciDeviceID << ",\n"
       << "  \"cuda_driver_version\": " << driver_ver << ",\n"
       << "  \"cuda_runtime_version\": " << runtime_ver << "\n"
       << "}\n";
  }

  // Load exact cubin bytes from disk via Driver API.
  std::ifstream cf(cubin_path, std::ios::binary);
  if (!cf) {
    std::fprintf(stderr, "Cannot open cubin: %s\n", cubin_path.c_str());
    return 2;
  }
  std::vector<char> cubin_bytes((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());

  check_cu(cuInit(0), "cuInit");
  CUmodule module = nullptr;
  check_cu(cuModuleLoadDataEx(&module, cubin_bytes.data(), 0, nullptr, nullptr), "cuModuleLoadDataEx");
  CUfunction fn = nullptr;
  check_cu(cuModuleGetFunction(&fn, module, symbol.c_str()), "cuModuleGetFunction");

  const uint32_t in_count = blocks * threads;
  const uint32_t out_count = blocks;
  std::vector<uint32_t> h_in(in_count);
  std::vector<uint32_t> h_out(out_count);

  CUdeviceptr d_in = 0;
  CUdeviceptr d_out = 0;
  check_cu(cuMemAlloc(&d_in, in_count * sizeof(uint32_t)), "cuMemAlloc d_in");
  check_cu(cuMemAlloc(&d_out, out_count * sizeof(uint32_t)), "cuMemAlloc d_out");

  std::ofstream tf(out_dir + "/gpu_timings.tsv");
  tf << "batch_index\telapsed_ms\n";

  for (uint32_t b = 0; b < batches; ++b) {
    uint64_t state = batch_seed_u64(seed_u64, b);
    for (uint32_t i = 0; i < in_count; ++i) {
      h_in[i] = static_cast<uint32_t>(splitmix64_next(state) & 0xFFFFFFFFULL);
    }
    std::fill(h_out.begin(), h_out.end(), 0xA5A5A5A5u);

    check_cu(cuMemcpyHtoD(d_in, h_in.data(), in_count * sizeof(uint32_t)), "cuMemcpyHtoD");
    check_cu(cuMemcpyHtoD(d_out, h_out.data(), out_count * sizeof(uint32_t)), "cuMemcpyHtoD prefill");

    void* params[] = {&d_in, &d_out};
    auto t0 = std::chrono::steady_clock::now();
    check_cu(cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, shared_bytes, nullptr, params, nullptr), "cuLaunchKernel");
    check_cu(cuCtxSynchronize(), "cuCtxSynchronize");
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    check_cu(cuMemcpyDtoH(h_out.data(), d_out, out_count * sizeof(uint32_t)), "cuMemcpyDtoH");

    std::ostringstream fname;
    fname << out_dir << "/batch_" << std::setw(4) << std::setfill('0') << b << ".bin";
    std::ofstream bf(fname.str(), std::ios::binary);
    bf.write(reinterpret_cast<const char*>(h_out.data()), out_count * sizeof(uint32_t));

    tf << b << "\t" << std::fixed << std::setprecision(4) << ms << "\n";
  }

  cuMemFree(d_in);
  cuMemFree(d_out);
  cuModuleUnload(module);
  return 0;
}
