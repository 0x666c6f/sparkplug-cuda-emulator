// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdio>

constexpr auto legacy = CU_GET_PROC_ADDRESS_LEGACY_STREAM;
constexpr auto ptsz = CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM;

static void* lookup(const char* name, int version, cuuint64_t flags) {
  void* fn = nullptr;
  CUdriverProcAddressQueryResult detail{};
  const auto status = cuGetProcAddress(name, &fn, version, flags, &detail);
  std::printf("lookup %s %d %llu %d %d %d\n", name, version,
              static_cast<unsigned long long>(flags), status, detail, fn != nullptr);
  return fn;
}
template<class T>
using Query = CUresult (CUDAAPI *)(CUstream, T*);

template<class T>
static bool routes(const char* name, int legacy_min, int ptsz_min,
                   Query<T>& old, Query<T>& per_thread) {
  lookup(name, legacy_min - 1, legacy);
  const auto first = lookup(name, legacy_min, legacy);
  const auto before = lookup(name, ptsz_min - 1, ptsz);
  const auto first_ptsz = lookup(name, ptsz_min, ptsz);
  const auto last_ptsz = lookup(name, 13000, ptsz);
  const auto standard = lookup(name, 13000, 0);
  std::printf("identity %s %d %d %d %d\n", name, first == standard,
              before == first, first_ptsz != first, first_ptsz == last_ptsz);
  old = reinterpret_cast<Query<T>>(first);
  per_thread = reinterpret_cast<Query<T>>(first_ptsz);
  return old && per_thread;
}

template<class T>
static void fields(const char* name, Query<T> old, Query<T> newer, CUstream stream) {
  T l{}, p{}, explicit_l{}, explicit_p{}, created_l{}, created_p{};
  const auto a = old(nullptr, &l);
  const auto b = newer(nullptr, &p);
  const auto c = newer(CU_STREAM_LEGACY, &explicit_l);
  const auto d = old(CU_STREAM_PER_THREAD, &explicit_p);
  const auto e = old(stream, &created_l);
  const auto f = newer(stream, &created_p);
  std::printf("status %s %d %d %d %d %d %d\n", name, a, b, c, d, e, f);
  std::printf("values %s %d %d %d %d %d\n", name, l == explicit_l, p == explicit_p,
              l != p, created_l == created_p, created_l != l);
}

int main() {
  CUdevice dev{};
  CUcontext ctx{};
  if (cuInit(0) || cuDeviceGet(&dev, 0) || cuDevicePrimaryCtxRetain(&ctx, dev) ||
      cuCtxSetCurrent(ctx)) return 1;
  Query<unsigned int> old_flags{}, new_flags{};
  Query<int> old_priority{}, new_priority{};
  Query<unsigned long long> old_id{}, new_id{};
  Query<CUdevice> old_device{}, new_device{};
  if (!routes("cuStreamGetFlags", 5050, 7000, old_flags, new_flags) ||
      !routes("cuStreamGetPriority", 5050, 7000, old_priority, new_priority) ||
      !routes("cuStreamGetId", 12000, 12000, old_id, new_id) ||
      !routes("cuStreamGetDevice", 12080, 12080, old_device, new_device)) return 2;
  CUstream stream{}, another{};
  int least{}, greatest{};
  if (cuCtxGetStreamPriorityRange(&least, &greatest) ||
      cuStreamCreateWithPriority(&stream, CU_STREAM_NON_BLOCKING, greatest) ||
      cuStreamCreate(&another, 0)) return 3;
  fields("flags", old_flags, new_flags, stream);
  fields("priority", old_priority, new_priority, stream);
  fields("id", old_id, new_id, stream);
  fields("device", old_device, new_device, stream);
  unsigned long long first{}, second{};
  const auto first_status = new_id(stream, &first);
  const auto second_status = new_id(another, &second);
  std::printf("distinct created %d %d %d\n", first_status, second_status, first != second);
  unsigned long long direct_default{}, direct_legacy{};
  const auto default_status = cuStreamGetId(nullptr, &direct_default);
  const auto legacy_status = cuStreamGetId(CU_STREAM_LEGACY, &direct_legacy);
  std::printf("linked legacy id %d %d %d\n", default_status, legacy_status,
              direct_default == direct_legacy);
  if (cuStreamDestroy(another) || cuStreamDestroy(stream) ||
      cuCtxSetCurrent(nullptr) || cuDevicePrimaryCtxRelease(dev)) return 4;
}
