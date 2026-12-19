// Derived from the Xe2 grouped kernels. See lib/hal/xpu/LICENSE.
#include "moe/xpu/fused_moe.h"
#include "hal/xpu/dpas.h"

#include <algorithm>
#include <climits>

namespace causalflow::petit::xpu::moe {
namespace {

struct Route {
    int expert;
    int row;
    float weight;
};

struct Tile {
    int expert;
    int first;
    int live;
};

constexpr int kRows = 16;
constexpr int kSortedRows = 32;

int Capacity(unsigned rows, unsigned experts) {
    // Each nonempty expert can waste at most kRows - 1 lanes in its tail.
    return std::min(rows, (rows + (kRows - 1) * experts) / kRows);
}

class DeviceRoutes;
class Gather;
template <bool Gate> class Projection;
class Combine;

// One workgroup builds a compact, expert-major tile list. Route ranks live in
// the device workspace so the number of tokens does not limit SLM occupancy.
void BuildRoutes(const FusedMoE1StageParams &p, Route *routes, Tile *tiles,
                 int *tile_count) {
    const int rows = p.m * p.topk;
    const int threads = std::max(64u, (p.num_experts + 15) & ~15u);
    p.stream->submit([&](sycl::handler &h) {
        sycl::local_accessor<int> counts(threads, h);
        h.parallel_for<DeviceRoutes>(
            sycl::nd_range<1>(threads, threads),
            SmallGRF{[=](sycl::nd_item<1> it) {
                const int t = it.get_local_linear_id();
                const auto group = it.get_group();
                counts[t] = 0;
                if (!p.topk_ids) {
                    // Sorted IDs encode slot:8 | token:24. Missing slots
                    // (e.g. nonlocal experts) contribute zero.
                    for (int j = t; j < rows; j += threads)
                        routes[j] = {-1, -1, 0.f};
                    sycl::group_barrier(group);
                    const unsigned limit =
                        sycl::min(p.sorted_capacity, p.num_valid_ids[0]);
                    for (unsigned j = t; j < limit; j += threads) {
                        const unsigned id = p.sorted_token_ids[j];
                        const unsigned token = id & 0xffffff, slot = id >> 24;
                        if (token >= p.m || slot >= p.topk)
                            continue;
                        const unsigned expert =
                            p.sorted_expert_ids[j / kSortedRows];
                        if (expert < p.num_experts)
                            routes[token * p.topk + slot] = {
                                int(expert), -1,
                                sycl::bit_cast<float>(p.sorted_weights[j])};
                    }
                }
                sycl::group_barrier(group);
                for (int j = t; j < rows; j += threads) {
                    if (p.topk_ids) {
                        const int64_t expert =
                            p.ids_are_int64
                                ? static_cast<const int64_t *>(p.topk_ids)[j]
                                : static_cast<const int32_t *>(p.topk_ids)[j];
                        // Flag an invalid dynamic ID without dereferencing it
                        // or synchronizing the queue to inspect device values.
                        routes[j] =
                            uint64_t(expert) < p.num_experts
                                ? Route{int(expert), -1, p.topk_weights[j]}
                                : Route{-1, -1,
                                        sycl::bit_cast<float>(0x7fc00000u)};
                    }
                    const int e = routes[j].expert;
                    if (e < 0)
                        continue;
                    sycl::atomic_ref<int, sycl::memory_order::relaxed,
                                     sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>
                        count(counts[e]);
                    routes[j].row = count.fetch_add(1);
                }
                sycl::group_barrier(group);
                const int count = counts[t];
                const int size = (count + kRows - 1) / kRows;
                const int first = sycl::exclusive_scan_over_group(
                    group, count, sycl::plus<int>());
                const int tile = sycl::exclusive_scan_over_group(
                    group, size, sycl::plus<int>());
                if (t == threads - 1)
                    *tile_count = tile + size;
                for (int j = 0; j < size; ++j)
                    tiles[tile + j] = {t, first + j * kRows,
                                       sycl::min(kRows, count - j * kRows)};
                counts[t] = first;
                sycl::group_barrier(group);
                for (int j = t; j < rows; j += threads)
                    if (routes[j].expert >= 0)
                        routes[j].row += counts[routes[j].expert];
            }});
    });
}

// One subgroup lane owns a column. Share each 32-wide activation panel
// between the gate and up dots and accumulate the scaled blocks in FP32.
template <int Rows>
inline void Accumulate(Vec<float, Rows> &sum, Vec<uint16_t, 2 * Rows> a,
                       Words raw, uint32_t exponent) {
    constexpr int R = Rows > 8 ? 8 : Rows;
    const unsigned shift = exponent <= 246 ? 8 : 0;
    const float scale = e8m0(exponent + shift);
    const uint32_t bias = shift ? 0x3b003b00u : 0x3f003f00u;
    Pairs b[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        unpack<true>(b[t], 0, raw[t * 2], bias);
        unpack<true>(b[t], 4, raw[t * 2 + 1], bias);
    }
#pragma unroll
    for (int p = 0; p < Rows / R; ++p) {
        Vec<float, R> dot = {};
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            Vec<uint16_t, R> av;
#pragma unroll
            for (int r = 0; r < R; ++r)
                av[r] = a[t * Rows + p * R + r];
            dot = dpas<true, R>(dot, av, b[t]);
        }
#pragma unroll
        for (int r = 0; r < R; ++r)
            sum[p * R + r] += dot[r] * scale;
    }
}

inline float Bias(const BF16 *bias, int row, int width, int col) {
    // repack_moe_kernel_layout swaps the middle two base-4 digits.
    const int index = (col & ~60) | ((col & 12) << 2) | ((col & 48) >> 2);
    return bias ? float(bias[row * ((width + 255) & ~255) + index]) : 0.f;
}

template <bool Gate>
inline void Store(void *dst, int offset, float g, float u, bool openai) {
    if constexpr (Gate) {
        if (openai) {
            g = sycl::fmin(g, 7.f);
            u = sycl::clamp(u, -7.f, 7.f) + 1.f;
        }
        const float alpha = openai ? 1.702f : 1.f;
        const float act = g / (1.f + sycl::exp(-alpha * g));
        static_cast<BF16 *>(dst)[offset] = BF16(act * u);
    } else {
        static_cast<float *>(dst)[offset] = g;
    }
}

template <bool Gate, int Rows>
inline void ProjectTile(sycl::nd_item<1> it, const uint16_t *x, const Words *w,
                        const uint8_t *s, const BF16 *bias, void *dst,
                        Tile tile, int width, int k, int col, int stripes,
                        bool openai,
                        const sycl::local_accessor<float> &partial) {
    constexpr int outputs = Gate ? 2 : 1;
    const auto sg = it.get_sub_group();
    const int lane = sg.get_local_linear_id(), part = sg.get_group_linear_id();
    const int blocks = k / 32;
    const size_t stride = size_t(width) * blocks;
    const size_t base = size_t(tile.expert) * outputs * stride +
                        size_t(col - lane) * blocks + lane;
    const auto weights = stream_weights(w);
    const auto a = x + size_t(tile.first) * k;
    Vec<float, Rows> g = {}, u = {};
    for (int block = part; block < blocks; block += stripes) {
        const auto av = load_a<Rows>(a, tile.live, k, 0, block, lane);
        const size_t i = base + size_t(block) * 16;
        Accumulate<Rows>(g, av, Words(weights[i]), s[i]);
        if constexpr (Gate)
            Accumulate<Rows>(u, av, Words(weights[i + stride]), s[i + stride]);
    }
    const int row = tile.expert * outputs;
    const float b1 = Bias(bias, row, width, col);
    const float b3 = Gate ? Bias(bias, row + 1, width, col) : 0.f;
    if (stripes == 1) {
#pragma unroll
        for (int r = 0; r < Rows; ++r)
            if (r < tile.live)
                Store<Gate>(dst, (tile.first + r) * width + col, g[r] + b1,
                            u[r] + b3, openai);
        return;
    }
    const int threads = stripes * 16;
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const int slot = r * threads + part * 16 + lane;
        partial[slot] = g[r];
        if constexpr (Gate)
            partial[slot + Rows * threads] = u[r];
    }
    sycl::group_barrier(it.get_group());
    for (int r = part; r < tile.live; r += stripes) {
        float gate = 0, up = 0;
        for (int j = 0; j < stripes; ++j) {
            const int slot = r * threads + j * 16 + lane;
            gate += partial[slot];
            if constexpr (Gate)
                up += partial[slot + Rows * threads];
        }
        Store<Gate>(dst, (tile.first + r) * width + col, gate + b1, up + b3,
                    openai);
    }
}

template <bool Gate>
void Project(sycl::queue &q, const uint16_t *x, const unsigned *weights,
             const unsigned *scales, const void *bias, void *dst,
             const Tile *tiles, const int *tile_count, int capacity, int width,
             int k, bool openai) {
    const int panels = width / 16, jobs = capacity * panels;
    // Sparse experts expose fewer panels than can occupy the device.
    const int target = Gate && k >= 4096                  ? 8192
                       : Gate && k >= 2048 && jobs >= 512 ? 4096
                                                          : 2048;
    int stripes = 1;
    while (stripes < 16 && stripes * 2 <= k / 32 && jobs * stripes < target)
        stripes *= 2;
    const int threads = stripes * 16;
    q.submit([&](sycl::handler &h) {
        const int scratch = stripes > 1 ? kRows * threads * (Gate ? 2 : 1) : 1;
        sycl::local_accessor<float> partial(scratch, h);
        h.parallel_for<Projection<Gate>>(
            sycl::nd_range<1>(size_t(jobs) * threads, threads),
            SmallGRF{[=](sycl::nd_item<1> it) {
                const int job = it.get_group_linear_id();
                if (job / panels >= *tile_count)
                    return;
                const Tile tile = tiles[job / panels];
                const int col = job % panels * 16 +
                                it.get_sub_group().get_local_linear_id();
                const auto run = [&]<int Rows>() {
                    ProjectTile<Gate, Rows>(
                        it, x, reinterpret_cast<const Words *>(weights),
                        reinterpret_cast<const uint8_t *>(scales),
                        static_cast<const BF16 *>(bias), dst, tile, width, k,
                        col, stripes, openai, partial);
                };
                // Uniform dispatch per group, including the split-K barrier.
                if (tile.live == 1)
                    run.template operator()<1>();
                else if (tile.live <= 4)
                    run.template operator()<4>();
                else if (tile.live <= 8)
                    run.template operator()<8>();
                else
                    run.template operator()<16>();
            }});
    });
}

} // namespace

std::size_t FusedMoEWorkspaceSize(const FusedMoE1StageParams &p) {
    const size_t rows = size_t(p.m) * p.topk;
    return rows * (2 * (p.n + p.k) + 4 * p.n + sizeof(Route)) +
           Capacity(rows, p.num_experts) * sizeof(Tile) + sizeof(int);
}

int FusedMoEMatmul1Stage(FusedMoE1StageParams p, unsigned long solution_id) {
    const bool sorted = !p.topk_ids;
    if (!p.stream || !p.stream->is_in_order() || !p.topk || !p.num_experts ||
        !p.n || !p.k || p.n % 32 || p.k % 32)
        return kFusedMoEErrorInvalidArgument;
    if (p.num_experts > 1024 || p.topk > 255 || p.m >= (1u << 24) ||
        p.n > 16320 || p.k > 16320 ||
        size_t(p.m) * p.topk * std::max(p.n, p.k) > INT_MAX)
        return kFusedMoEErrorUnsupported;
    if (sorted
            ? p.n % 64 || p.k % 64 || solution_id != Bf16MxFp4Solution(p.n, p.k)
            : solution_id != 0)
        return kFusedMoEErrorInvalidSolution;
    if (!p.m)
        return 0;
    if (!p.act || !p.w13 || !p.w2 || !p.scales_w13 || !p.scales_w2 || !p.out ||
        !p.workspace || p.workspace_bytes < FusedMoEWorkspaceSize(p) ||
        uintptr_t(p.workspace) % 64 || uintptr_t(p.w13) % 16 ||
        uintptr_t(p.w2) % 16 || uintptr_t(p.act) % 16 ||
        uintptr_t(p.out) % alignof(BF16) ||
        uintptr_t(p.w13_bias) % alignof(BF16) ||
        uintptr_t(p.w2_bias) % alignof(BF16))
        return kFusedMoEErrorInvalidArgument;
    if (sorted &&
        (!p.sorted_token_ids || !p.sorted_weights || !p.sorted_expert_ids ||
         !p.num_valid_ids || !p.sorted_capacity ||
         p.sorted_capacity > INT_MAX ||
         p.sorted_capacity > size_t(p.max_num_m_blocks) * kSortedRows))
        return kFusedMoEErrorInvalidArgument;
    if (!sorted && !p.topk_weights)
        return kFusedMoEErrorInvalidArgument;

    const int rows = p.m * p.topk, topk = p.topk, dim = p.n;
    const int capacity = Capacity(rows, p.num_experts);
    auto a = static_cast<uint16_t *>(p.workspace);
    auto z = a + rows * p.n;
    auto down = reinterpret_cast<float *>(z + rows * p.k);
    auto routes = reinterpret_cast<Route *>(down + rows * p.n);
    auto tiles = reinterpret_cast<Tile *>(routes + rows);
    auto count = reinterpret_cast<int *>(tiles + capacity);
    auto &q = *p.stream;
    BuildRoutes(p, routes, tiles, count);
    using Chunk = Vec<uint16_t, 8>;
    const auto input = reinterpret_cast<const Chunk *>(p.act);
    const int chunks = dim / 8, jobs = rows * chunks;
    q.parallel_for<Gather>(
        sycl::nd_range<1>((jobs + 15) & ~15, 16),
        SmallGRF{[=](sycl::nd_item<1> it) {
            const int idx = it.get_global_linear_id();
            if (idx >= jobs)
                return;
            const int slot = idx / chunks;
            const int row = routes[slot].row;
            if (row >= 0)
                reinterpret_cast<Chunk *>(a)[row * chunks + idx % chunks] =
                    input[(slot / topk) * chunks + idx % chunks];
        }});
    Project<true>(q, a, p.w13, p.scales_w13, p.w13_bias, z, tiles, count,
                  capacity, p.k, p.n, sorted);
    Project<false>(q, z, p.w2, p.scales_w2, p.w2_bias, down, tiles, count,
                   capacity, p.n, p.k, sorted);
    const auto output = reinterpret_cast<BF16 *>(p.out);
    q.parallel_for<Combine>(
        sycl::nd_range<1>(size_t(p.m) * dim, 16),
        SmallGRF{[=](sycl::nd_item<1> it) {
            const int idx = it.get_global_linear_id();
            const int first = idx / dim * topk, col = idx % dim;
            const auto value = [=](Route r) {
                return r.row < 0 ? 0.f : down[r.row * dim + col];
            };
            // Fix the rounding order of the first pair explicitly. Xe2
            // contracts a two-term dot into slot 1's rounded product and
            // a fused multiply-add for slot 0. Then fold in increasing order.
            const Route a = routes[first];
            float sum;
            if (topk == 1) {
                sum = a.weight * value(a);
            } else {
                const Route b = routes[first + 1];
                sum = sycl::fma(a.weight, value(a), b.weight * value(b));
                for (int j = 2; j < topk; ++j) {
                    const Route r = routes[first + j];
                    sum = sycl::fma(r.weight, value(r), sum);
                }
            }
            output[idx] = BF16(sum);
        }});
    return 0;
}

} // namespace causalflow::petit::xpu::moe
