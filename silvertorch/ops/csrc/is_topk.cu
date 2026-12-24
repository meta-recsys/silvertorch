// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <ATen/Dispatch.h> // @manual
#include <ATen/ceil_div.h> // @manual=//caffe2:ATen-cpu
#include <ATen/core/op_registration/op_registration.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/core/ScalarType.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h> // @manual
#include <torch/torch.h> // @manual
#include <ATen/cuda/DeviceUtils.cuh>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <tuple>

#include "is_topk.h"

namespace st::ops::is_topk {

using at::Tensor;

namespace {

// The k-th score of each region is found from one row sort shared by both
// regions: walking the sorted row, a block-wide prefix count of main and fresh
// members gives each candidate its rank within its own region, and the
// candidate whose rank equals k carries that region's threshold.  Both counts
// are packed into one int64 scan value (main low 32 bits, fresh high 32 bits).
// A null indices pointer places every candidate in the main region, which is
// plain is_topk.

enum RegionMode : int8_t {
  kSelectNone = 0,
  kSelectAll = 1,
  kSelectThreshold = 2,
};

constexpr int kMainRegion = 0;
constexpr int kFreshRegion = 1;
constexpr int kNoRegion = -1;
constexpr int kNumRegions = 2;
constexpr int kScanThreads = 256;
constexpr int kMaxScanWarps = kScanThreads / 32;
constexpr int64_t kFreshCountUnit = int64_t{1} << 32;
constexpr int64_t kMainCountMask = kFreshCountUnit - 1;
constexpr int64_t kGatherThreads = 256;

template <typename INDEX_T>
__device__ __forceinline__ int
region_at(const INDEX_T* indices, int64_t pos, int64_t main_size) {
  if (indices == nullptr) {
    return kMainRegion;
  }
  const auto idx = static_cast<int64_t>(indices[pos]);
  if (idx < 0) {
    return kNoRegion;
  }
  return idx < main_size ? kMainRegion : kFreshRegion;
}

// Inclusive scan across a kScanThreads-thread block, for any warp size.  The
// block total is left in warp_sums[kScanThreads / warpSize - 1]; callers must
// barrier before the next call.
__device__ __forceinline__ int64_t
block_inclusive_scan(int64_t value, int64_t* warp_sums) {
  const auto lane = threadIdx.x % warpSize;
  const auto warp = threadIdx.x / warpSize;
  const int num_warps = kScanThreads / warpSize;
  for (int delta = 1; delta < warpSize; delta *= 2) {
    const int64_t other = WARP_SHFL_UP(value, delta);
    if (lane >= delta) {
      value += other;
    }
  }
  if (lane == warpSize - 1) {
    warp_sums[warp] = value;
  }
  __syncthreads();
  if (warp == 0) {
    int64_t warp_total = lane < num_warps ? warp_sums[lane] : 0;
    for (int delta = 1; delta < num_warps; delta *= 2) {
      const int64_t other = WARP_SHFL_UP(warp_total, delta);
      if (lane >= delta) {
        warp_total += other;
      }
    }
    if (lane < num_warps) {
      warp_sums[lane] = warp_total;
    }
  }
  __syncthreads();
  return warp > 0 ? value + warp_sums[warp - 1] : value;
}

// One block per row.  region_modes / region_kth_values are (B, kNumRegions).
template <typename SCORE_T, typename INDEX_T>
__global__ void __launch_bounds__(kScanThreads) find_region_kth_values(
    const SCORE_T* sorted_scores,
    const int64_t* sorted_positions,
    const INDEX_T* indices,
    const int64_t* main_size_ptr,
    const int64_t* main_ks,
    const int64_t* fresh_ks,
    int64_t col_count,
    int8_t* region_modes,
    float* region_kth_values,
    TORCH_DSA_KERNEL_ARGS) {
  __shared__ int64_t warp_sums[kMaxScanWarps];
  __shared__ int8_t modes[kNumRegions];
  __shared__ float kth_values[kNumRegions];

  const int64_t row = blockIdx.x;
  const int64_t row_offset = row * col_count;
  const int64_t main_size = main_size_ptr == nullptr ? 0 : *main_size_ptr;
  const int64_t ks[kNumRegions] = {
      main_ks[row], fresh_ks == nullptr ? 0 : fresh_ks[row]};

  if (threadIdx.x < kNumRegions) {
    modes[threadIdx.x] = ks[threadIdx.x] > 0 ? kSelectAll : kSelectNone;
    kth_values[threadIdx.x] = 0.0f;
  }
  __syncthreads();

  int64_t carry = 0;
  for (int64_t tile = 0; tile < col_count; tile += kScanThreads) {
    const int64_t pos = tile + threadIdx.x;
    const int region = pos < col_count
        ? region_at(
              indices,
              row_offset + sorted_positions[row_offset + pos],
              main_size)
        : kNoRegion;
    const int64_t contribution = region == kMainRegion ? 1
        : region == kFreshRegion                       ? kFreshCountUnit
                                                       : 0;
    const int64_t counts =
        carry + block_inclusive_scan(contribution, warp_sums);
    if (region != kNoRegion) {
      const int64_t rank =
          region == kMainRegion ? (counts & kMainCountMask) : (counts >> 32);
      if (rank == ks[region]) {
        modes[region] = kSelectThreshold;
        kth_values[region] =
            static_cast<float>(sorted_scores[row_offset + pos]);
      }
    }
    carry += warp_sums[kScanThreads / warpSize - 1];
    __syncthreads();
    if (modes[kMainRegion] != kSelectAll && modes[kFreshRegion] != kSelectAll) {
      break;
    }
  }

  if (threadIdx.x < kNumRegions) {
    region_modes[row * kNumRegions + threadIdx.x] = modes[threadIdx.x];
    region_kth_values[row * kNumRegions + threadIdx.x] =
        kth_values[threadIdx.x];
  }
}

template <typename SCORE_T, typename INDEX_T>
__global__ void gather_is_topk(
    const SCORE_T* scores,
    const INDEX_T* indices,
    const int64_t* main_size_ptr,
    const int8_t* region_modes,
    const float* region_kth_values,
    int64_t row_count,
    int64_t col_count,
    bool largest,
    SCORE_T* is_topk_output,
    TORCH_DSA_KERNEL_ARGS) {
  const int64_t main_size = main_size_ptr == nullptr ? 0 : *main_size_ptr;
  const auto total_elements = row_count * col_count;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_elements;
       idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int region = region_at(indices, idx, main_size);
    bool result = false;
    if (region != kNoRegion) {
      const int64_t slot = (idx / col_count) * kNumRegions + region;
      const int8_t mode = region_modes[slot];
      const float score_val = static_cast<float>(scores[idx]);
      const float kth_val = region_kth_values[slot];
      result = mode == kSelectAll ||
          (mode == kSelectThreshold &&
           (largest ? score_val >= kth_val : score_val <= kth_val));
    }
    is_topk_output[idx] = static_cast<SCORE_T>(result);
  }
}

#define AT_DISPATCH_SCORE_TYPES(TYPE, NAME, ...)              \
  AT_DISPATCH_SWITCH(                                         \
      TYPE,                                                   \
      NAME,                                                   \
      AT_PRIVATE_CASE_TYPE_USING_HINT(                        \
          at::ScalarType::Float, score_t, __VA_ARGS__)        \
          AT_PRIVATE_CASE_TYPE_USING_HINT(                    \
              at::ScalarType::BFloat16, score_t, __VA_ARGS__) \
              AT_PRIVATE_CASE_TYPE_USING_HINT(                \
                  at::ScalarType::Half, score_t, __VA_ARGS__))

void region_topk_cuda(
    const Tensor& scores,
    const std::optional<Tensor>& indices,
    const std::optional<Tensor>& main_size,
    const Tensor& main_ks,
    const std::optional<Tensor>& fresh_ks,
    Tensor& is_topk_output,
    bool largest) {
  TORCH_CHECK(scores.is_cuda(), "scores must be on CUDA");
  TORCH_CHECK(
      is_topk_output.is_contiguous(), "is_topk_output must be contiguous");
  TORCH_CHECK(
      scores.size(1) < kFreshCountUnit,
      "is_topk supports fewer than 2^32 candidates per row");
  if (scores.numel() == 0) {
    return;
  }

  const at::cuda::CUDAGuard device_guard(scores.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t batch_size = scores.size(0);
  const int64_t n = scores.size(1);

  const auto scores_c = scores.contiguous();
  const auto indices_c = indices
      ? indices->contiguous()
      : at::empty({0}, main_ks.options().dtype(at::kLong));
  const auto main_ks_l = main_ks.to(at::kLong).contiguous();
  const auto fresh_ks_l =
      fresh_ks ? fresh_ks->to(at::kLong).contiguous() : Tensor();
  const auto sorted = scores_c.sort(/*dim=*/1, /*descending=*/largest);
  const auto& sorted_scores = std::get<0>(sorted);
  const auto& sorted_positions = std::get<1>(sorted);

  auto region_modes =
      at::empty({batch_size, kNumRegions}, scores.options().dtype(at::kChar));
  auto region_kth_values =
      at::empty({batch_size, kNumRegions}, scores.options().dtype(at::kFloat));

  const int64_t max_gather_blocks =
      static_cast<int64_t>(
          at::cuda::getCurrentDeviceProperties()->multiProcessorCount) *
      8;
  const auto gather_grid_size =
      std::min(at::ceil_div(batch_size * n, kGatherThreads), max_gather_blocks);
  const int64_t* main_size_ptr =
      main_size ? main_size->const_data_ptr<int64_t>() : nullptr;

  AT_DISPATCH_SCORE_TYPES(scores.scalar_type(), "region_topk_cuda", [&]() {
    AT_DISPATCH_INDEX_TYPES(indices_c.scalar_type(), "region_topk_cuda", [&]() {
      const index_t* indices_ptr =
          indices ? indices_c.const_data_ptr<index_t>() : nullptr;
      TORCH_DSA_KERNEL_LAUNCH(
          (find_region_kth_values<score_t, index_t>),
          batch_size,
          kScanThreads,
          0,
          stream,
          sorted_scores.const_data_ptr<score_t>(),
          sorted_positions.const_data_ptr<int64_t>(),
          indices_ptr,
          main_size_ptr,
          main_ks_l.const_data_ptr<int64_t>(),
          fresh_ks ? fresh_ks_l.const_data_ptr<int64_t>() : nullptr,
          n,
          region_modes.mutable_data_ptr<int8_t>(),
          region_kth_values.mutable_data_ptr<float>());
      TORCH_DSA_KERNEL_LAUNCH(
          (gather_is_topk<score_t, index_t>),
          gather_grid_size,
          kGatherThreads,
          0,
          stream,
          scores_c.const_data_ptr<score_t>(),
          indices_ptr,
          main_size_ptr,
          region_modes.const_data_ptr<int8_t>(),
          region_kth_values.const_data_ptr<float>(),
          batch_size,
          n,
          largest,
          is_topk_output.mutable_data_ptr<score_t>());
    });
  });
}

#undef AT_DISPATCH_SCORE_TYPES

} // namespace

void is_topk_cuda(
    const Tensor& scores,
    const Tensor& ks,
    Tensor& is_topk_output,
    const bool largest) {
  TORCH_CHECK(ks.is_cuda(), "ks must be on CUDA");
  TORCH_CHECK(is_topk_output.is_cuda(), "is_topk_output must be on CUDA");
  check_is_topk_args(scores, ks, is_topk_output);
  region_topk_cuda(
      scores,
      std::nullopt,
      std::nullopt,
      ks,
      std::nullopt,
      is_topk_output,
      largest);
}

void is_topk_with_fresh_region_cuda(
    const Tensor& scores,
    const Tensor& indices,
    const Tensor& main_size,
    const Tensor& main_ks,
    const Tensor& fresh_ks,
    Tensor& is_topk_output,
    const bool largest) {
  check_is_topk_with_fresh_region_args(
      scores, indices, main_size, main_ks, fresh_ks, is_topk_output);
  region_topk_cuda(
      scores, indices, main_size, main_ks, fresh_ks, is_topk_output, largest);
}

TORCH_LIBRARY_IMPL(st, CUDA, m) {
  m.impl(
      "is_topk",
      torch::dispatch(c10::DispatchKey::CUDA, TORCH_FN(is_topk_cuda)));
  m.impl(
      "is_topk_with_fresh_region",
      torch::dispatch(
          c10::DispatchKey::CUDA, TORCH_FN(is_topk_with_fresh_region_cuda)));
}

} // namespace st::ops::is_topk
