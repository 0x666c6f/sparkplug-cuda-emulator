// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdio>
#include <initializer_list>
#ifdef __CUDACC__
#include <cudaTypedefs.h>
#include <type_traits>
#endif

using Add122 = CUresult (CUDAAPI *)(CUgraphNode*, CUgraph, const CUgraphNode*, size_t,
                                     CUgraphNodeParams*);
using Add123 = CUresult (CUDAAPI *)(CUgraphNode*, CUgraph, const CUgraphNode*,
                                     const CUgraphEdgeData*, size_t, CUgraphNodeParams*);
#ifdef __CUDACC__
static_assert(std::is_same_v<Add122, PFN_cuGraphAddNode_v12020>);
static_assert(std::is_same_v<Add123, PFN_cuGraphAddNode_v12030>);
#endif

static void* lookup(int version, cuuint64_t flags) {
  void* function = nullptr;
  CUdriverProcAddressQueryResult detail = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
  const auto status = cuGetProcAddress("cuGraphAddNode", &function, version, flags, &detail);
  std::printf("lookup %d %llu: %d %d %d\n", version, static_cast<unsigned long long>(flags),
              int(status), int(detail), function != nullptr);
  if (status != CUDA_SUCCESS || detail != CU_GET_PROC_ADDRESS_SUCCESS) return nullptr;
  return function;
}

int main() {
  if (cuInit(0) != CUDA_SUCCESS) return 1;
  const auto below = lookup(12010, 0);
  const auto older = lookup(12020, 0);
  const auto older_high = lookup(12029, 0);
  const auto newer = lookup(12030, 0);
  const auto newer_high = lookup(13000, 0);
  const auto older_ptsz = lookup(12020, CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM);
  const auto newer_legacy = lookup(12030, CU_GET_PROC_ADDRESS_LEGACY_STREAM);

  std::printf("routes: %d %d %d %d %d %d\n", below == nullptr, older && older != newer,
              older && older_high == older, newer && newer_high == newer,
              older && older_ptsz == older, newer && newer_legacy == newer);
  // A shared pointer cannot safely be called through both signatures.
  if (!older || !newer || older == newer) return 0;

  CUgraph graph{};
  if (cuGraphCreate(&graph, 0) != CUDA_SUCCESS) return 2;
  CUgraphNodeParams params{};
  params.type = CU_GRAPH_NODE_TYPE_EMPTY;
  CUgraphNode first{}, second{};
  const auto first_result = reinterpret_cast<Add122>(older)(&first, graph, nullptr, 0, &params);
  std::printf("older create: %d %d\n", int(first_result), first != nullptr);
  const CUgraphEdgeData edge{};
  const auto second_result =
      reinterpret_cast<Add123>(newer)(&second, graph, &first, &edge, 1, &params);
  std::printf("newer create: %d %d\n", int(second_result), second != nullptr);
  CUgraphNode from{}, to{};
  CUgraphEdgeData observed{};
  size_t edge_count = 1;
  const auto edge_result = cuGraphGetEdges(graph, &from, &to, &observed, &edge_count);
  std::printf("edges: %d %zu %d %d %u %u %u\n", int(edge_result), edge_count,
              first && first == from, second && second == to,
              unsigned(observed.from_port), unsigned(observed.to_port), unsigned(observed.type));
  return cuGraphDestroy(graph) != CUDA_SUCCESS;
}
