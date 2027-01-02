// SPDX-License-Identifier: Apache-2.0
// The harness provides buffers and a launch for the original CUDA source.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef CUDA_EMULATOR_TRANSLATE_PTX
#include "launch_ex.h"
#include "device_math.h"
#include "ptx_traps.h"
#else
#include <cuda_runtime.h>
#endif
#include "k08_batch.cu"

namespace {
using U = uint32_t;
using H = uint16_t;
using B = uint8_t;
using I = int32_t;
constexpr U experts = 2;
constexpr U code_bytes = kMid * kLat / 2;
constexpr U scale_bytes = kMid * kLat / 32;
constexpr U stride = 2 * (code_bytes + scale_bytes);
constexpr H absent = 0xbc00;
#ifdef CUDA_EMULATOR_TRANSLATE_PTX
alignas(128) thread_local U smem[16384];
#else
void cuda_check(cudaError_t status) {
  if (status != cudaSuccess) {
    fprintf(stderr,"%s\n", cudaGetErrorString(status));
    std::exit(2);
  }
}
#endif

void require(bool condition, const char* message) {
  if (!condition) {
    fprintf(stderr,"%s\n", message);
    std::exit(3);
  }
}

U step(U& state) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

template <class T>
void save(FILE* file, const std::vector<T>& data) {
  require(file && fwrite(data.data(), sizeof(T), data.size(), file) == data.size(),
          "could not record the fixture");
}

template<class T>
class Buffer {
  std::vector<T>& host;
  T* device;

 public:
  explicit Buffer(std::vector<T>& source) : host(source) {
#ifdef CUDA_EMULATOR_TRANSLATE_PTX
    device = host.data();
#else
    cuda_check(cudaMalloc(&device, size()));
    cuda_check(cudaMemcpy(device, host.data(), size(), cudaMemcpyHostToDevice));
#endif
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() {
#ifndef CUDA_EMULATOR_TRANSLATE_PTX
    cuda_check(cudaFree(device));
#endif
  }
  T* data() const { return device; }
  size_t size() const { return host.size() * sizeof(T); }
  void read() {
#ifndef CUDA_EMULATOR_TRANSLATE_PTX
    cuda_check(cudaMemcpy(host.data(), device, size(), cudaMemcpyDeviceToHost));
#endif
  }
};

struct Shape { U rows, top, blocks; bool constant; };
constexpr Shape shapes[] = {{2, 2, 1, true}, {13, 2, 4, false}, {9, 3, 5, false}};

void run(Shape shape, U& state, FILE* in, FILE* out) {
  const auto [rows, top, blocks, constant] = shape;
  const U slots = rows * top;
  std::vector<B> records(experts * stride);
  std::vector<H> activations(rows * kLat);
  std::vector<H> h(slots * kMid + 32, absent);
  std::vector<float> y(slots * kLat + 16, -1.0f);
  std::vector<U> queue = {0, 0x9be37e51u};
  std::vector<I> size = {I(experts)};
  std::vector<I> ids = {0, 1};
  std::vector<I> counts(experts);
  std::vector<I> token, slot;
  std::vector<U> active(slots);
  for (U expert = 0; expert < experts; ++expert) {
    // Experts cover full rows and partially filled sets of eight routes.
    for (U r = 0; r < rows; ++r) {
      for (U s = 0; s < top; ++s) {
        if ((s + (r % 3 == 2)) % experts != expert || (s && r % 4 == 2)) continue;
        token.push_back(I(r));
        slot.push_back(I(s));
        active[r * top + s] = 1;
        counts[expert]++;
      }
    }
    const size_t base = expert * stride;
    for (size_t i = 0; i < code_bytes; ++i)
      records[base+i] = constant ? 0x22 : B(step(state));
    for (size_t i = 0; i < scale_bytes; ++i)
      records[base+code_bytes+i] = constant ? 127 : B(121 + step(state) % 12);
  }
  for (H& word : activations) {
    const U bits = step(state);
    word = constant ? 0x3c00 : H(0x2800 | (bits & 0x83ff));
  }
  save(in,std::vector<U>{rows,top,blocks,constant});
  save(in,records);
  save(in,activations);
  save(in,counts);
  save(in,token);
  save(in,slot);
  Buffer<B> wr(records);
  Buffer<H> xr(activations), hr(h);
  Buffer<float> yr(y);
  Buffer<U> qr(queue);
  Buffer<I> gr(size), er(ids), cr(counts), tr(token), sr(slot);

  ExpP params{};
  params.rec = wr.data();
  params.stride = stride;
  params.off_scales = code_bytes;
  params.x = xr.data();
  params.g_size = gr.data();
  params.g_expert = er.data();
  params.g_count = cr.data();
  params.g_token = tr.data();
  params.g_slot = sr.data();
  params.h = hr.data();
  params.y = yr.data();
  params.clamp = constant ? 8.0f : 20.0f;
  params.n = kMid;
  params.k = params.k_lat = kLat;
  params.rows = rows;
  params.top_k = top;
  params.slots = slots;
  params.n_experts = params.maxg = experts;
  params.next = qr.data();
  params.other = qr.data() + 1;
  const U shared = 4 * (kWords + 2 * (experts + 1));
  cudaLaunchConfig_t cfg = {dim3(blocks), dim3(128), shared, nullptr, nullptr, 0};
#ifdef CUDA_EMULATOR_TRANSLATE_PTX
  emu::weights(wr.data(),wr.size());
  emu::shared_region(smem,sizeof(smem));
  require(cudaLaunchKernelEx(&cfg, k_expert_batch_mxfp4, params) == 0, "could not launch CPU kernel");
  emu::weights(nullptr,0);
#else
  cuda_check(cudaLaunchKernelEx(&cfg, k_expert_batch_mxfp4, params));
  cuda_check(cudaDeviceSynchronize());
#endif
  hr.read();
  yr.read();
  qr.read();

  U routes = 0;
  for (U i = 0; i < slots; ++i) {
    routes += active[i];
    for (U row = 0; row < kMid; ++row) {
      const H value = h[i * kMid + row];
      if (!active[i]) require(value == absent, "inactive route touched");
      else if (constant) require(value == 0x4c00, "constant route differs from 16");
      else require(value < 0x7c00, "active route must be finite and nonnegative");
    }
    U bits;
    memcpy(&bits, y.data() + i * kLat, sizeof(bits));
    require(bits == kAbsent, "missing W2 sentinel");
    require(y[(i + 1) * kLat - 1] == -1.0f, "W2 sentinel changed another lane");
  }
  for (size_t i = slots*kMid; i<h.size(); ++i)
    require(h[i]==absent, "FP16 guard changed");
  for (size_t i = slots*kLat; i<y.size(); ++i)
    require(y[i]==-1.0f, "FP32 guard changed");
  const U items = kSubs * ((counts[0]+7)/8 + (counts[1]+7)/8);
  require(queue[0] == items+blocks && !queue[1], "unexpected work queue state");
  printf("rows %u top %u CTAs %u, %u active routes, %u items, %zu halfwords and %zu floats\n",
         rows,top,blocks,routes,items,h.size(),y.size());
  fflush(stdout);
  save(out,h);
  save(out,y);
  save(out,queue);
}
} // namespace

int main(int argc, char**) {
#ifndef CUDA_EMULATOR_TRANSLATE_PTX
  cudaDeviceProp property{};
  cuda_check(cudaGetDeviceProperties(&property,0));
  require(strstr(property.name,"GB10") && property.major==12 && property.minor==1, "GB10 required");
#endif
  U state = argc == 1 ? 0x9e4f12d1u : 0xe4f7bd83u;
  FILE* in = fopen("expert.in","wb");
  FILE* out = fopen("expert.out","wb");
  require(in && out, "cannot create capture files");
  for (const Shape shape : shapes) run(shape,state,in,out);
  require(fclose(in)==0 && fclose(out)==0, "cannot finish capture files");
}
