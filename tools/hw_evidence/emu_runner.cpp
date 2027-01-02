/*
 * Maintainer-owned CPU emulator runner for cuda-emulator hardware evidence.
 *
 * Compiles against cuda_emulator::cuda_emulator and runs the requested registered
 * kernel on the exact same SplitMix64 inputs as gpu_runner.cu, writing raw
 * little-endian batch output files to --out-dir for SHA-256 comparison.
 */

#include "api.h"
#include "cuda_builtins.h"

#include "block_sum.cu"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

constexpr size_t kShared = 2 * sizeof(uint32_t);
alignas(128) thread_local uint32_t warp_sum[(kShared + 4096) / sizeof(uint32_t)];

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

}  // namespace

int main(int argc, char** argv) {
  std::string kernel_id;
  std::string seed_hex;
  std::string out_dir;
  uint32_t batches = 16;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing value for %s\n", arg.c_str());
        std::exit(1);
      }
      return argv[++i];
    };
    if (arg == "--kernel") kernel_id = next();
    else if (arg == "--seed") seed_hex = next();
    else if (arg == "--batches") batches = static_cast<uint32_t>(std::stoul(next()));
    else if (arg == "--out-dir") out_dir = next();
    else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 1;
    }
  }

  if (kernel_id.empty() || seed_hex.empty() || out_dir.empty()) {
    std::fprintf(stderr, "Usage: emu_runner --kernel ID --seed HEX16 --out-dir DIR [--batches N]\n");
    return 1;
  }

  if (kernel_id != "block_sum") {
    std::fprintf(stderr, "Unknown kernel_id: %s\n", kernel_id.c_str());
    return 1;
  }

  constexpr uint32_t kBlocks = 8;
  constexpr uint32_t kThreads = 64;
  uint64_t seed_u64 = std::stoull(seed_hex, nullptr, 16);

  emu::require_build();
  emu::shared_region(warp_sum, sizeof warp_sum);

  std::vector<uint32_t> in(kBlocks * kThreads);
  std::vector<uint32_t> out(kBlocks);

  for (uint32_t b = 0; b < batches; ++b) {
    uint64_t state = batch_seed_u64(seed_u64, b);
    for (uint32_t i = 0; i < kBlocks * kThreads; ++i) {
      in[i] = static_cast<uint32_t>(splitmix64_next(state) & 0xFFFFFFFFULL);
    }
    std::fill(out.begin(), out.end(), 0xA5A5A5A5u);
    emu::run_grid(kBlocks, kThreads, kShared, [&] { block_sum(in.data(), out.data()); });

    std::ostringstream fname;
    fname << out_dir << "/batch_" << std::setw(4) << std::setfill('0') << b << ".bin";
    std::ofstream bf(fname.str(), std::ios::binary);
    bf.write(reinterpret_cast<const char*>(out.data()), kBlocks * sizeof(uint32_t));
  }

  return 0;
}
