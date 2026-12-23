#pragma once

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

namespace sglang::device::legacy_radix_topk {

inline constexpr int kRadix = 256;

// Coarse bin: high byte of the ordered FP16 value, as in the original selectors.
__device__ __forceinline__ uint8_t coarse_key(float x) {
  const __half h = __float2half_rn(x);
  const uint16_t bits = __half_as_ushort(h);
  const uint16_t key = (bits & 0x8000u) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits | 0x8000u);
  return static_cast<uint8_t>(key >> 8);
}

__device__ __forceinline__ uint32_t exact_key(float x) {
  const uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Exact radix top-k over finite scores. A threshold bin that fits the stash
// keeps the original two-stash refinement; a larger one is refined by rescanning
// the input. Unfilled output slots stay -1.
template <int BlockSize, int OutputCapacity, int StashEntries>
__device__ __forceinline__ void
select(const float* __restrict__ input, int32_t* __restrict__ output, int row_start, int length, int topk) {
  static_assert(BlockSize >= kRadix + 1, "the block must initialize the complete radix histogram");
  static_assert(OutputCapacity <= StashEntries, "top-k output must fit in one shared-memory stash");

  alignas(128) __shared__ int histogram_buf[2][kRadix + 1];
  alignas(128) __shared__ int counter;
  alignas(128) __shared__ int threshold_bin_id;
  alignas(128) __shared__ int num_input[2];

  extern __shared__ int dynamic_smem[];
  auto* input_idx = reinterpret_cast<int (*)[StashEntries]>(dynamic_smem);
  auto& histogram = histogram_buf[0];
  const int tx = threadIdx.x;

  for (int i = tx; i < topk; i += BlockSize)
    output[i] = -1;
  if (tx < kRadix + 1) histogram[tx] = 0;
  if (tx == 0) {
    counter = 0;
    threshold_bin_id = -1;
    num_input[0] = 0;
    num_input[1] = 0;
  }
  __syncthreads();

  const float* __restrict__ row = input + row_start;
  const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15) == 0;
  const int vec_len = length >> 2;
#if !defined(USE_ROCM) && !defined(__HIP_PLATFORM_AMD__)
  if (aligned16) {
    const float4* __restrict__ row4 = reinterpret_cast<const float4*>(row);
    for (int vi = tx; vi < vec_len; vi += BlockSize) {
      const float4 v = __ldg(row4 + vi);
      const uint32_t b0 = coarse_key(v.x);
      const uint32_t b1 = coarse_key(v.y);
      const uint32_t b2 = coarse_key(v.z);
      const uint32_t b3 = coarse_key(v.w);
      if (b0 == b1 && b0 == b2 && b0 == b3) {
        const uint32_t match = __match_any_sync(__activemask(), b0);
        if ((tx & 31) == (__ffs(match) - 1)) {
          atomicAdd(&histogram[b0], 4 * __popc(match));
        }
      } else {
        atomicAdd(&histogram[b0], 1);
        atomicAdd(&histogram[b1], 1);
        atomicAdd(&histogram[b2], 1);
        atomicAdd(&histogram[b3], 1);
      }
    }
    for (int idx = (vec_len << 2) + tx; idx < length; idx += BlockSize) {
      atomicAdd(&histogram[coarse_key(__ldg(row + idx))], 1);
    }
  } else {
    for (int idx = tx; idx < length; idx += BlockSize) {
      atomicAdd(&histogram[coarse_key(__ldg(row + idx))], 1);
    }
  }
#else
  for (int idx = tx; idx < length; idx += BlockSize) {
    atomicAdd(&histogram[coarse_key(row[idx])], 1);
  }
#endif
  __syncthreads();

#if !defined(USE_ROCM) && !defined(__HIP_PLATFORM_AMD__)
  __shared__ int s_warp_tot[16];
  const auto run_cumsum = [&] {
    if (tx < kRadix) {
      const int lane = tx & 31;
      const int wid = tx >> 5;
      int val = histogram[tx];
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_down_sync(0xffffffffu, val, off);
        if (lane + off < 32) val += n;
      }
      if (lane == 0) s_warp_tot[wid] = val;
      histogram[tx] = val;
    }
    __syncthreads();
    if (tx < 8) {
      int wval = s_warp_tot[tx];
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const int n = __shfl_down_sync(0xffu, wval, off);
        if (tx + off < 8) wval += n;
      }
      const int next_w = __shfl_down_sync(0xffu, wval, 1);
      s_warp_tot[tx] = (tx < 7) ? next_w : 0;
    }
    __syncthreads();
    if (tx < kRadix) {
      histogram[tx] += s_warp_tot[tx >> 5];
    }
    if (tx == kRadix) histogram[kRadix] = 0;
    __syncthreads();
  };
#else
  const auto run_cumsum = [&] {
#pragma unroll 8
    for (int i = 0; i < 8; ++i) {
      if (tx < kRadix) {
        const int offset = 1 << i;
        const int src = i & 1;
        int value = histogram_buf[src][tx];
        if (tx < kRadix - offset) value += histogram_buf[src][tx + offset];
        histogram_buf[src ^ 1][tx] = value;
      }
      __syncthreads();
    }
  };
#endif

  run_cumsum();
  if (tx < kRadix && histogram[tx] > topk && histogram[tx + 1] <= topk) {
    threshold_bin_id = tx;
  }
  __syncthreads();

  const int coarse_threshold = threshold_bin_id;
  if (coarse_threshold < 0) return;
  const int coarse_above = histogram[coarse_threshold + 1];
  int remaining = topk - coarse_above;

  if (remaining == 0) {
    for (int idx = tx; idx < length; idx += BlockSize) {
      if (coarse_key(input[row_start + idx]) > coarse_threshold) {
        const int pos = atomicAdd(&counter, 1);
        if (pos < topk) output[pos] = idx;
      }
    }
    __syncthreads();
    return;
  }

  const int coarse_population = histogram[coarse_threshold] - histogram[coarse_threshold + 1];
  __syncthreads();
  if (coarse_population >= StashEntries) {
    // Find the exact cutoff one key byte per pass. Pass L counts byte L and
    // emits what byte L-1 placed strictly above the cutoff; pass 0 emits the
    // values above the coarse bin and pass 4 the last strict values and ties.
    uint32_t prefix = 0;
    int last_threshold = -1;
    int strict_count = 0;
#pragma unroll 1
    for (int level = 0; level <= 4; ++level) {
      const uint32_t mask = level == 0 ? 0u : (~0u << (32 - level * 8));
      const uint32_t last_mask = level <= 1 ? 0u : (~0u << (40 - level * 8));
      const int last_shift = 32 - level * 8;
      if (level < 4) {
        if (tx < kRadix + 1) histogram[tx] = 0;
        if (tx == 0) threshold_bin_id = -1;
      }
      __syncthreads();

      for (int idx = tx; idx < length; idx += BlockSize) {
        const float value = input[row_start + idx];
        const int bin = coarse_key(value);
        if (bin != coarse_threshold) {
          if (level == 0 && bin > coarse_threshold) {
            const int pos = atomicAdd(&counter, 1);
            if (pos < topk) output[pos] = idx;
          }
          continue;
        }
        const uint32_t key = exact_key(value);
        if (level > 0 && (key & last_mask) == (prefix & last_mask) &&
            static_cast<int>((key >> last_shift) & 0xFFu) > last_threshold) {
          const int pos = atomicAdd(&num_input[0], 1);
          if (pos < strict_count) output[coarse_above + pos] = idx;
        } else if ((key & mask) == prefix) {
          if (level < 4) {
            atomicAdd(&histogram[(key >> (24 - level * 8)) & 0xFFu], 1);
          } else {
            const int pos = atomicAdd(&num_input[1], 1);
            if (pos < remaining) output[coarse_above + strict_count + pos] = idx;
          }
        }
      }
      __syncthreads();
      if (level == 4) return;

      run_cumsum();
      if (tx < kRadix && histogram[tx] >= remaining && histogram[tx + 1] < remaining) {
        threshold_bin_id = tx;
      }
      __syncthreads();

      const int threshold = threshold_bin_id;
      if (threshold < 0) return;
      const int above = histogram[threshold + 1];
      strict_count += above;
      remaining -= above;
      prefix |= static_cast<uint32_t>(threshold) << (24 - level * 8);
      last_threshold = threshold;
      // All threads must read the histogram before the next pass clears it.
      __syncthreads();
    }
    return;
  }

  // The threshold bin fits the stash: original two-stash refinement.
  if (tx < kRadix + 1) histogram[tx] = 0;
  __syncthreads();
  const auto process_elem = [&](int idx, float value) {
    const int bin = coarse_key(value);
    if (bin > coarse_threshold) {
      const int pos = atomicAdd(&counter, 1);
      if (pos < topk) output[pos] = idx;
    } else if (bin == coarse_threshold) {
      const int pos = atomicAdd(&num_input[0], 1);
      if (pos < StashEntries) {
        input_idx[0][pos] = idx;
        atomicAdd(&histogram[(exact_key(value) >> 24) & 0xFFu], 1);
      }
    }
  };
#if !defined(USE_ROCM) && !defined(__HIP_PLATFORM_AMD__)
  if (aligned16) {
    const float4* __restrict__ row4 = reinterpret_cast<const float4*>(row);
    for (int vi = tx; vi < vec_len; vi += BlockSize) {
      const float4 v = __ldg(row4 + vi);
      const int base = vi << 2;
      process_elem(base, v.x);
      process_elem(base + 1, v.y);
      process_elem(base + 2, v.z);
      process_elem(base + 3, v.w);
    }
    for (int idx = (vec_len << 2) + tx; idx < length; idx += BlockSize) {
      process_elem(idx, __ldg(row + idx));
    }
  } else {
    for (int idx = tx; idx < length; idx += BlockSize) {
      process_elem(idx, __ldg(row + idx));
    }
  }
#else
  for (int idx = tx; idx < length; idx += BlockSize) {
    process_elem(idx, row[idx]);
  }
#endif
  __syncthreads();

#pragma unroll 4
  for (int round = 0; round < 4; ++round) {
    const int current = round & 1;
    const int next = current ^ 1;
    const int raw_num_input = num_input[current];
    const int current_count = raw_num_input < StashEntries ? raw_num_input : StashEntries;

    if (tx == 0) {
      threshold_bin_id = -1;
      num_input[next] = 0;
    }
    run_cumsum();
    if (tx < kRadix && histogram[tx] > remaining && histogram[tx + 1] <= remaining) {
      threshold_bin_id = tx;
    }
    __syncthreads();

    const int threshold = threshold_bin_id;
    if (threshold < 0) return;
    const int above = histogram[threshold + 1];
    const int shift = 24 - round * 8;

    __syncthreads();
    if (round < 3 && tx < kRadix + 1) histogram[tx] = 0;
    __syncthreads();
    for (int i = tx; i < current_count; i += BlockSize) {
      const int idx = input_idx[current][i];
      const float value = input[row_start + idx];
      const int bin = static_cast<int>((exact_key(value) >> shift) & 0xFFu);
      if (bin > threshold) {
        const int pos = atomicAdd(&counter, 1);
        if (pos < topk) output[pos] = idx;
      } else if (bin == threshold && round < 3) {
        const int pos = atomicAdd(&num_input[next], 1);
        if (pos < StashEntries) {
          input_idx[next][pos] = idx;
          atomicAdd(&histogram[(exact_key(value) >> (shift - 8)) & 0xFFu], 1);
        }
      }
    }
    __syncthreads();

    remaining -= above;
    if (remaining == 0) return;
    if (round == 3) {
      for (int i = tx; i < current_count; i += BlockSize) {
        const int idx = input_idx[current][i];
        if (static_cast<int>(exact_key(input[row_start + idx]) & 0xFFu) == threshold) {
          const int pos = atomicAdd(&counter, 1);
          if (pos < topk) output[pos] = idx;
        }
      }
      __syncthreads();
      return;
    }
  }
}

}  // namespace sglang::device::legacy_radix_topk
