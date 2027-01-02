// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cuda_builtins.h"

struct __half2;
struct __nv_bfloat162;

namespace cooperative_groups {
namespace details {

inline unsigned thread() {  // its number in the block
  emu::running_lane();
  return emu::thread_number(*emu::B.cur);
}
inline unsigned lane() {
  emu::running_lane();
  return emu::lane_number();
}
inline unsigned member() { return 1u << lane(); }
inline unsigned count(unsigned bits) { return __builtin_popcount(bits); }
inline unsigned rank(unsigned mask) { return count(mask & (member() - 1)); }
inline unsigned low_bits(unsigned n) { return ~0u >> (32 - n); }
// The lanes of a tile that there are: the last warp of a block can have fewer.
inline unsigned tile_mask(unsigned n) {
  const unsigned left = emu::block_threads() - emu::thread_number(*emu::B.cur) / 32 * 32;
  return low_bits(n) << (lane() & ~(n - 1)) & low_bits(left < 32 ? left : 32);
}
inline unsigned first(unsigned mask) { return mask & -mask; }

// Sparse groups number members in increasing lane order. Strip the first
// n lanes to convert a rank to a physical lane, or select a subrange.
inline unsigned skip(unsigned mask, unsigned n) {
  while (n--) mask &= mask - 1;
  return mask;
}
inline unsigned slice(unsigned mask, unsigned width) {
  unsigned rest = skip(mask, rank(mask) / width * width);
  return rest ^ skip(rest, width);
}
inline void check_width(unsigned n) {
  if (!n || n > 32 || (n & (n - 1)))
    emu::stop("tiled_partition requires a power of two from 1 through 32");
}
inline unsigned compact(unsigned mask, unsigned bits) {
  unsigned result = 0;
  for (unsigned bit = 1; mask; bit <<= 1, mask &= mask - 1)
    if (bits & first(mask)) result |= bit;
  return result;
}

// Use existing masked scheduler exchanges without introducing a memory
// barrier or making unrelated lanes execute the same collective.
inline unsigned combine(unsigned mask, unsigned value) {
  const unsigned in[] = {mask, value};
  return emu::warp_op(emu::reduce_warp<emu::Reduce::or_b32>, in, 2).out[0];
}
inline unsigned vote(unsigned mask, bool pred) {
  return combine(mask, pred ? member() : 0u);
}
template <bool All, class T>
unsigned match(unsigned mask, T value) {
  static_assert(std::is_arithmetic_v<T> && (sizeof(T) == 4 || sizeof(T) == 8),
                "group match requires 32 or 64 bit arithmetic values");
  unsigned in[3] = {mask};
  memcpy(in + 1, &value, sizeof value);
  return emu::warp_op(emu::match_warp<All, sizeof(T) / 4>, in, 1 + sizeof(T) / 4).out[0];
}

// For a partial warp, broadcast one source at a time. Every caller executes
// the same sequence even if every destination chooses a different source.
// CUDA 13.5 rejects group shuffles, reductions and scans of the paired
// 16-bit types: they are not trivially copyable in its headers.
template <class T>
inline constexpr bool paired_half = false;
template <>
inline constexpr bool paired_half<::__half2> = true;
template <>
inline constexpr bool paired_half<::__nv_bfloat162> = true;

template <class T>
T exchange(unsigned mask, T value, unsigned src) {
  static_assert(!paired_half<T>, "Type is not compatible with device shuffle (CUDA rejects __half2 and __nv_bfloat162)");
  static_assert(std::is_trivially_copyable_v<T> && sizeof(T) <= 32,
                "group shuffle requires a trivially copyable value of at most 32 bytes");
  if (src >= count(mask)) emu::stop("group shuffle source is outside the group");
  unsigned words[(sizeof(T) + 3) / 4] = {};
  memcpy(words, &value, sizeof value);
  const unsigned source = first(skip(mask, src));
  for (unsigned& word : words) {
    if (mask == ~0u) {
      word = emu::shuffle_index(mask, word, src);
    } else {
      const unsigned input = word;
      for (unsigned rest = mask; rest; rest &= rest - 1) {
        const unsigned bit = first(rest);
        unsigned from = combine(mask, bit == member() ? input : 0u);
        if (bit == source) word = from;
      }
    }
  }
  memcpy(&value, words, sizeof value);
  return value;
}

template <class T>
using plain = std::remove_cv_t<std::remove_reference_t<T>>;

template <class Derived, unsigned Width = 0>
class collectives {
  unsigned group_mask() const { return static_cast<const Derived*>(this)->members(); }

 public:
  int any(int pred) const { return vote(group_mask(), pred) != 0; }
  int all(int pred) const { return vote(group_mask(), pred) == group_mask(); }
  unsigned ballot(int pred) const { return compact(group_mask(), vote(group_mask(), pred)); }

  template <class T>
  unsigned match_any(T value) const {
    return compact(group_mask(), match<false>(group_mask(), value));
  }
  template <class T>
  unsigned match_all(T value, int& pred) const {
    unsigned result = match<true>(group_mask(), value);
    pred = result != 0;
    return compact(group_mask(), result);
  }

  template <class T, class R = plain<T>>
  R shfl(T&& value, int src) const {
    const unsigned mask = group_mask();
    unsigned index = unsigned(src);
    if (Width || mask == ~0u) index &= count(mask) - 1;
    return exchange(mask, value, index);
  }
  template <class T, class R = plain<T>>
  R shfl_down(T&& value, unsigned delta) const {
    const unsigned mask = group_mask(), i = rank(mask);
    if (Width || mask == ~0u) delta &= 31;
    return exchange(mask, value, delta < count(mask) - i ? i + delta : i);
  }
  template <class T, class R = plain<T>>
  R shfl_up(T&& value, int delta) const {
    const unsigned mask = group_mask(), i = rank(mask);
    if (Width || mask == ~0u) delta &= 31;
    if (delta < 0) emu::stop("negative coalesced shuffle offset");
    return exchange(mask, value, unsigned(delta) <= i ? i - delta : i);
  }
};
}  // namespace details

class thread_group {
  // Every mask bit is needed for sparse groups. Preserve the grid and
  // cluster operations when sliced to thread_group without downcasting the
  // copy. The generic representation is identical with the switch on or off.
 protected:
  struct group_ops {
    unsigned type;
    unsigned long long (*size)();
    unsigned long long (*rank)();
    void (*sync)();
  };

 private:
  const group_ops* ops_;
  unsigned mask_;
  friend thread_group tiled_partition(const thread_group&, unsigned);

 protected:
  explicit thread_group(unsigned mask, const group_ops* ops = nullptr)
      : ops_(ops), mask_(mask) {}
  unsigned members() const { return mask_; }

 public:
  unsigned long long size() const {
    if (ops_) return ops_->size();
    return mask_ ? details::count(mask_) : emu::block_threads();
  }
  unsigned long long num_threads() const { return size(); }
  unsigned long long thread_rank() const {
    if (ops_) return ops_->rank();
    return mask_ ? details::rank(mask_) : details::thread();
  }
  unsigned get_type() const { return ops_ ? ops_->type : (mask_ ? 1u : 4u); }
  void sync() const {
    if (ops_) ops_->sync();
    else if (mask_) __syncwarp(mask_);
    else __syncthreads();
  }
};

class thread_block : public thread_group {
  thread_block() : thread_group(0) {}
  friend thread_block this_thread_block();

 public:
  static unsigned size() { return emu::block_threads(); }
  static unsigned num_threads() { return size(); }
  static unsigned thread_rank() { return details::thread(); }
  static dim3 group_index() { return {blockIdx.x, blockIdx.y, blockIdx.z}; }
  static dim3 thread_index() { return {threadIdx.x, threadIdx.y, threadIdx.z}; }
  static dim3 group_dim() { return blockDim; }
  static dim3 dim_threads() { return blockDim; }
  static void sync() { __syncthreads(); }

  // On this CUDA target the block rendezvous takes place at wait.
  struct arrival_token {};
  arrival_token barrier_arrive() const { return {}; }
  void barrier_wait(arrival_token&&) const { sync(); }
};

inline thread_block this_thread_block() {
  emu::running_lane();
  return thread_block();
}

// CUDA 13.5 on sm_80 and later keeps the scratch of multi-warp tiles in reserved shared memory, so the caller's
// block_tile_memory holds no bytes and only names the largest block. Defining _CG_USER_PROVIDED_SHARED_MEMORY is not supported.
template <unsigned MaxBlockSize = 1024>
struct alignas(8) block_tile_memory {};

template <unsigned MaxBlockSize>
thread_block this_thread_block(block_tile_memory<MaxBlockSize>&) {
  return this_thread_block();
}

// The whole grid. Only a cooperative launch can synchronize it; is_valid()
// says whether this launch is one, and sync() stops in any other launch,
// where CUDA traps. CUDA 13.5 stores the grid workspace pointer over the
// type field of thread_group, so get_type() reads 0, and a copy sliced to
// thread_group reports size 0 and rank 0 and its sync() does nothing, as
// measured on GB10. The grid_group's own members are unaffected.
class grid_group : public thread_group {
  static unsigned long long product(dim3 d) { return (unsigned long long)d.x * (d.y * d.z); }
  static unsigned long long linear(dim3 i, dim3 d) {
    return ((unsigned long long)i.z * d.y + i.y) * d.x + i.x;
  }
  static void require() {
    if (!emu::cooperative()) emu::stop("grid_group synchronization outside a cooperative launch");
  }

 public:
  static constexpr unsigned id = 3;
  using arrival_token = unsigned int;

  bool is_valid() const { return emu::cooperative(); }
  void sync() const {
    require();
    emu::grid_sync();
  }
  arrival_token barrier_arrive() const {
    require();
    const unsigned long long generation = emu::grid_arrive();
    if (generation > 0xffffffffull) emu::stop("grid_group arrival token out of range");
    return arrival_token(generation);
  }
  void barrier_wait(arrival_token&& token) const {
    require();
    emu::grid_wait(token);
  }

  static unsigned long long num_blocks() { return product(gridDim); }
  static unsigned long long num_threads() { return num_blocks() * thread_block::num_threads(); }
  static unsigned long long size() { return num_threads(); }
  static unsigned long long block_rank() { return linear(block_index(), gridDim); }
  static unsigned long long thread_rank() {
    return block_rank() * thread_block::num_threads() + thread_block::thread_rank();
  }
  static dim3 dim_blocks() { return dim3(gridDim.x, gridDim.y, gridDim.z); }
  static dim3 group_dim() { return dim_blocks(); }
  static dim3 block_index() { return dim3(blockIdx.x, blockIdx.y, blockIdx.z); }
  static dim3 dim_threads() {
    return dim3(gridDim.x * blockDim.x, gridDim.y * blockDim.y, gridDim.z * blockDim.z);
  }
  static dim3 thread_index() {
    return dim3(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y,
                blockIdx.z * blockDim.z + threadIdx.z);
  }
#ifdef CUDA_EMU_ENABLE_CLUSTER
  static dim3 dim_clusters() { return __clusterGridDimInClusters(); }
  static unsigned long long num_clusters() {
    const dim3 d = dim_clusters();
    return d.x * d.y * d.z;
  }
  static dim3 cluster_index() { return __clusterIdx(); }
  static unsigned long long cluster_rank() { return linear(cluster_index(), dim_clusters()); }
#endif

 private:
  inline static constexpr group_ops ops{0, [] { return 0ull; }, [] { return 0ull; }, [] {}};
  grid_group() : thread_group(0, &ops) {}
  friend grid_group this_grid();
};

inline grid_group this_grid() {
  emu::running_lane();
  return grid_group();
}

#ifdef CUDA_EMU_ENABLE_CLUSTER
class cluster_group : public thread_group {
 public:
  static constexpr unsigned id = 6;
  struct arrival_token {};

  static arrival_token barrier_arrive() {
    __cluster_barrier_arrive();
    return {};
  }
  static void barrier_wait() { __cluster_barrier_wait(); }
  static void barrier_wait(arrival_token&&) { barrier_wait(); }
  static void sync() { barrier_wait(barrier_arrive()); }

  static unsigned query_shared_rank(const void* addr) {
    return __cluster_query_shared_rank(addr);
  }
  template <class T>
  static T* map_shared_rank(T* addr, int rank) {
    return static_cast<T*>(__cluster_map_shared_rank(addr, rank));
  }

  static dim3 block_index() { return __clusterRelativeBlockIdx(); }
  static unsigned block_rank() { return __clusterRelativeBlockRank(); }
  static dim3 dim_blocks() { return __clusterDim(); }
  static unsigned num_blocks() { return __clusterSizeInBlocks(); }
  static dim3 thread_index() {
    const auto b = block_index();
    return {b.x * blockDim.x + threadIdx.x, b.y * blockDim.y + threadIdx.y, b.z * blockDim.z + threadIdx.z};
  }
  static dim3 dim_threads() {
    const auto d = dim_blocks();
    return {d.x * blockDim.x, d.y * blockDim.y, d.z * blockDim.z};
  }
  // CUDA orders whole blocks by rank, even in a multidimensional cluster.
  static unsigned thread_rank() {
    return block_rank() * thread_block::num_threads() + thread_block::thread_rank();
  }
  static unsigned num_threads() { return num_blocks() * thread_block::num_threads(); }
  static unsigned size() { return num_threads(); }

 private:
  inline static constexpr group_ops ops{id, [] { return (unsigned long long)num_threads(); },
                                        [] { return (unsigned long long)thread_rank(); }, sync};
  cluster_group() : thread_group(0, &ops) {}
  friend cluster_group this_cluster();
};

inline cluster_group this_cluster() {
  emu::running_lane();
  return cluster_group();
}
#endif

inline thread_group tiled_partition(const thread_group& parent, unsigned n) {
  if (parent.ops_)
    emu::stop(parent.ops_->type == 6 ? "tiled_partition cannot partition a cluster group"
                                     : "tiled_partition cannot partition a grid group");
  details::check_width(n);
  return thread_group(parent.mask_ ? details::slice(parent.mask_, n) : details::tile_mask(n));
}
inline thread_group tiled_partition(const thread_block& parent, unsigned n) {
  return tiled_partition(static_cast<const thread_group&>(parent), n);
}

template <unsigned N, class Parent = void>
class thread_block_tile;

namespace details {
template <unsigned N>
class tile : public collectives<tile<N>, N> {
  static_assert(N && N <= 32 && !(N & (N - 1)),
                "single-warp tile width must be 1, 2, 4, 8, 16 or 32");
  friend class collectives<tile<N>, N>;
  static unsigned members() { return tile_mask(N); }

 public:
  static constexpr unsigned size() { return N; }
  static constexpr unsigned num_threads() { return N; }
  static unsigned thread_rank() { return lane() & (N - 1); }
  static void sync() { __syncwarp(members()); }
  template <class T, class R = plain<T>>
  R shfl_xor(T&& value, unsigned bits) const {
    return exchange(members(), value, thread_rank() ^ (bits & 31));
  }
};

// CUDA 13.5's tiles of 64 to 512 threads meet through a word of warp bits for each width and one 8-byte slot for each warp
// of the block, both in the block's reserved shared memory. The same steps run here: what a tile's warps see, and when,
// is what CUDA's own code gives them.
struct multi_warp_scratch {
  uint64_t grid = 0, block = ~0ull;
  unsigned barriers[5] = {};
  unsigned long long slots[32] = {};
};
inline multi_warp_scratch& multi_warp_memory() {
  // Blocks of a cluster run side by side, and a cluster has at most 16.
  thread_local multi_warp_scratch blocks[16];
  thread_local unsigned next = 0;
  const uint64_t grid = emu::grid_id();
  const uint64_t block = blockIdx.x + uint64_t(gridDim.x) * (blockIdx.y + uint64_t(gridDim.y) * blockIdx.z);
  for (auto& b : blocks)
    if (b.grid == grid && b.block == block) return b;
  auto& b = blocks[next++ % 16];
  b = multi_warp_scratch{};
  b.grid = grid, b.block = block;
  return b;
}
inline void wait_while(const unsigned& word, unsigned bits, unsigned set) {
  while ((word & bits) == set) emu::look_again();
}

template <unsigned N>
class multi_warp_tile {
  static_assert(N == 64 || N == 128 || N == 256 || N == 512, "Size must be one of 64/128/256/512");
  static constexpr unsigned warps = N / 32;
  static unsigned& arrived() {
    unsigned id = 0;
    for (unsigned n = N / 64; n > 1; n /= 2) ++id;
    return multi_warp_memory().barriers[id];
  }
  static unsigned warp_bit() { return 1u << thread_block::thread_rank() / 32; }
  static unsigned group_mask() {
    return warps == 32 ? ~0u : ((1u << warps) - 1) << (warps * (thread_block::thread_rank() / N));
  }
  static unsigned long long& slot(unsigned warp) { return multi_warp_memory().slots[warp]; }
  static unsigned first_warp() { return (thread_block::thread_rank() - thread_rank()) / 32; }
  static bool master() { return thread_block::thread_rank() % 32 == 0; }
  template <class T>
  static void put(unsigned long long& to, const T& value) { memcpy(&to, &value, sizeof value); }
  template <class T>
  static T get(const unsigned long long& from) {
    T value;
    memcpy(&value, &from, sizeof value);
    return value;
  }

  // The last warp to arrive does the work between the warps, then lets the others go. Each warp reads its own slot.
  template <class F, class G>
  static int vote(F in_warp, G between) {
    in_warp(slot(thread_block::thread_rank() / 32));
    __syncwarp(~0u);
    unsigned old = 0;
    if (master()) {
      old = arrived();
      arrived() |= warp_bit();
    }
    old = exchange(~0u, old, 0);
    if (((old | warp_bit()) & group_mask()) == group_mask()) {
      if (lane() < warps) between(slot(first_warp() + lane()));
      __syncwarp(~0u);
      if (master()) arrived() &= ~group_mask();
    } else {
      wait_while(arrived(), warp_bit(), warp_bit());
    }
    return get<int>(slot(thread_block::thread_rank() / 32));
  }

 protected:
  // Each warp clears its bit, then the parent meets, as CUDA's constructor does.
  template <class Parent>
  static void start(const Parent& parent) {
    __syncwarp(~0u);
    if (master()) arrived() &= ~warp_bit();
    parent.sync();
  }

 public:
  static constexpr unsigned size() { return N; }
  static constexpr unsigned num_threads() { return N; }
  static unsigned thread_rank() { return thread_block::thread_rank() % N; }
  static void sync() {
    __syncwarp(~0u);
    if (master()) {
      const unsigned old = arrived();
      arrived() |= warp_bit();
      if (((old | warp_bit()) & group_mask()) == group_mask())
        arrived() &= ~group_mask();
      else
        wait_while(arrived(), warp_bit(), warp_bit());
    }
    __syncwarp(~0u);
  }
  // The source warp puts the value in its slot, the others wait for it there. All of a tile name the same source.
  template <class T>
  T shfl(T value, unsigned src) const {
    static_assert(std::is_trivially_copyable_v<T> && sizeof(T) <= 8,
                  "Collectives with tiles larger than 32 threads are limited to types smaller then 8 bytes");
    if (src >= N) emu::stop("multi-warp tile shuffle source is outside the tile");
    const unsigned source_warp = src / 32;
    auto& from = slot(first_warp() + source_warp);
    if (thread_rank() / 32 == source_warp) {
      __syncwarp(~0u);
      if (thread_rank() == src) put(from, value);
      __syncwarp(~0u);
      if (master()) arrived() |= warp_bit();
      __syncwarp(~0u);  // the warp runs on together on a GB10: no lane looks at the bit before its master set it
      const T result = get<T>(from);
      wait_while(arrived(), warp_bit(), warp_bit());
      return result;
    }
    wait_while(arrived(), 1u << (first_warp() + source_warp), 0u);
    const T result = get<T>(from);
    sync();
    return result;
  }
  int any(int pred) const {
    const int own = details::vote(~0u, pred) != 0;
    return vote([&](unsigned long long& to) { put(to, own); },
                [](unsigned long long& to) {
                  const int seen = details::vote(low_bits(warps), get<int>(to)) != 0;
                  put(to, seen);
                });
  }
  int all(int pred) const {
    const int own = details::vote(~0u, pred) == ~0u;
    return vote([&](unsigned long long& to) { put(to, own); },
                [](unsigned long long& to) {
                  const int seen = details::vote(low_bits(warps), get<int>(to)) == low_bits(warps);
                  put(to, seen);
                });
  }
};

template <unsigned N>
using static_tile = std::conditional_t<(N > 32), multi_warp_tile<N>, tile<N>>;

template <unsigned N, bool MultiWarp = (N > 32)>
class erased_tile : public tile<N>, public thread_group {
 protected:
  erased_tile() : thread_group(tile_mask(N)) {}
};

template <unsigned N>
class erased_tile<N, true> : public multi_warp_tile<N> {};
}  // namespace details

template <unsigned N, class Parent>
class thread_block_tile : public details::static_tile<N> {
  template <unsigned M, class P>
  friend thread_block_tile<M, P> tiled_partition(const P&);
  explicit thread_block_tile(const Parent& parent) {
    if constexpr (N > 32) this->start(parent);
  }

 public:
  static unsigned meta_group_rank() { return Parent::thread_rank() / N; }
  static unsigned meta_group_size() { return (Parent::size() + N - 1) / N; }
  operator thread_block_tile<N, void>() const { return thread_block_tile<N, void>(*this); }
};

template <unsigned N>
class thread_block_tile<N, void> : public details::erased_tile<N> {
  unsigned rank_, size_;
  friend thread_block_tile<1> this_thread();
  thread_block_tile() : rank_(0), size_(1) {}

 public:
  using details::static_tile<N>::size;
  using details::static_tile<N>::num_threads;
  using details::static_tile<N>::thread_rank;
  using details::static_tile<N>::sync;
  template <class P>
  thread_block_tile(const thread_block_tile<N, P>& g)
      : rank_(g.meta_group_rank()), size_(g.meta_group_size()) {
    if constexpr (N > 32) this->start(g);  // CUDA's conversion meets the tile, too
  }
  unsigned meta_group_rank() const { return rank_; }
  unsigned meta_group_size() const { return size_; }
};

template <unsigned N, class Parent>
thread_block_tile<N, Parent> tiled_partition(const Parent& parent) {
  if constexpr (!std::is_same_v<Parent, thread_block>) {
    static_assert(std::is_base_of_v<details::static_tile<Parent::size()>, Parent>, "expected a block or tile");
    static_assert(N < Parent::size(), "nested tile must be smaller than its parent");
    static_assert(Parent::size() <= 32 || (Parent::size() == 128 && N == 64),
                  "multi-warp nested partition supports only 128-to-64 tiles");
  }
  if constexpr (N > 32) {
    if (parent.size() <= N || parent.size() % N)
      emu::stop("multi-warp tile requires a larger parent evenly divisible by tile width");
  }
  return thread_block_tile<N, Parent>(parent);
}
inline thread_block_tile<1> this_thread() { return thread_block_tile<1>(); }

namespace details { struct partition; }

class coalesced_group : public thread_group, public details::collectives<coalesced_group> {
  friend class details::collectives<coalesced_group>;
  friend struct details::partition;
  friend coalesced_group coalesced_threads();
  friend coalesced_group tiled_partition(const coalesced_group&, unsigned);
  unsigned rank_, size_;
  coalesced_group(unsigned mask, unsigned rank = 0, unsigned size = 1)
      : thread_group(mask), rank_(rank), size_(size) {}

 public:
  unsigned size() const { return details::count(members()); }
  unsigned num_threads() const { return size(); }
  unsigned thread_rank() const { return details::rank(members()); }
  unsigned meta_group_rank() const { return rank_; }
  unsigned meta_group_size() const { return size_; }
  void sync() const { thread_group::sync(); }
};

// Distinguish active groups waiting at different call instructions. This
// GNU/Linux emulator uses the return PC only as an opaque scheduler site.
__attribute__((noinline)) inline coalesced_group coalesced_threads() {
  return coalesced_group(emu::active_mask(__builtin_return_address(0)));
}
inline coalesced_group tiled_partition(const coalesced_group& parent, unsigned n) {
  details::check_width(n);
  if (parent.size() <= n) return parent;
  return coalesced_group(details::slice(parent.members(), n), parent.thread_rank() / n,
                         (parent.size() + n - 1) / n);
}

namespace details {
struct partition {
  static unsigned mask(const coalesced_group& g) { return g.members(); }
  template <unsigned N, class P>
  static unsigned mask(const thread_block_tile<N, P>&) {
    static_assert(N <= 32, "binary and labeled partition require a single-warp tile");
    return tile_mask(N);
  }

  // Binary partitions number false before true. Other labels are ranked
  // by first appearance, irrespective of label value.
  template <class G, class T>
  static coalesced_group make(const G& g, T label) {
    static_assert(std::is_integral_v<T> || std::is_pointer_v<T>, "expected an integer or pointer label");
    const unsigned parent = mask(g);
    if constexpr (std::is_same_v<T, bool>) {
      const unsigned yes = vote(parent, label);
      if (!yes || yes == parent) return coalesced_group(parent);
      return coalesced_group(label ? yes : parent ^ yes, unsigned(label), 2);
    } else {
      using Bits = std::conditional_t<(sizeof(T) <= 4), unsigned, unsigned long long>;
      const unsigned group = match<false>(parent, Bits(label));
      const unsigned leader = first(group);
      const unsigned leaders = vote(parent, member() == leader);
      return coalesced_group(group, count(leaders & (leader - 1)), count(leaders));
    }
  }
};
}  // namespace details

inline coalesced_group binary_partition(const coalesced_group& g, bool pred) {
  return details::partition::make(g, pred);
}
template <unsigned N, class P>
coalesced_group binary_partition(const thread_block_tile<N, P>& g, bool pred) {
  return details::partition::make(g, pred);
}
template <class T>
coalesced_group labeled_partition(const coalesced_group& g, T label) {
  return details::partition::make(g, label);
}
template <class T, unsigned N, class P>
coalesced_group labeled_partition(const thread_block_tile<N, P>& g, T label) {
  return details::partition::make(g, label);
}

template <class G>
void sync(const G& g) { g.sync(); }
template <class G>
auto group_size(const G& g) -> decltype(g.num_threads()) { return g.num_threads(); }
template <class G>
auto thread_rank(const G& g) -> decltype(g.thread_rank()) { return g.thread_rank(); }
}  // namespace cooperative_groups

#include <cooperative_groups/details/invoke.h>
