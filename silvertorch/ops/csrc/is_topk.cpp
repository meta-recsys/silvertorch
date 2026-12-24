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

#include <ATen/Parallel.h> // @manual
#include <torch/library.h> // @manual
#include <torch/torch.h> // @manual

#include <algorithm>
#include <functional>
#include <optional>
#include <vector>

#include "is_topk.h"

namespace st::ops::is_topk {

using at::Tensor;

// is_topk: For each row in a 2-D scores tensor, mark the top-k elements
// with 1 and all others with 0.  k is per-row (given by the 1-D ks tensor).
//
// The op writes into a pre-allocated output tensor (same shape/dtype as
// scores) instead of returning a new tensor so the caller controls memory.
//
// Args:
//   scores:  2-D tensor of shape (B, N). Supported dtypes: float32,
//            float16, bfloat16.
//   ks:      1-D int tensor of shape (B,). ks[i] is the number of top
//            elements to select in row i.  When ks[i] >= N every element
//            in that row is selected; when ks[i] <= 0 none is.
//   is_topk_output:  2-D tensor of shape (B, N), same dtype as scores,
//            pre-allocated by the caller.  Will be filled with 1.0 for
//            selected positions and 0.0 otherwise.
//   largest: if true, select the largest k; if false, select the smallest k.
//
// Every element that ties with the k-th value is selected, so a row may get
// more than k ones.
//
// Returns: nothing (output written in-place to is_topk_output).
//
// is_topk_with_fresh_region: is_topk over a candidate pool drawn from a
// unified [N + C] table whose rows [0, N) are the main region and rows
// [N, N + C) the fresh region.  Candidates are split by table offset and an
// independent top-k, with the is_topk rules above, is taken per region:
//
//   main:     0 <= indices[b, j] < main_size  -> top main_ks[b]
//   fresh:    indices[b, j] >= main_size       -> top fresh_ks[b]
//   empty:    indices[b, j] < 0                -> never selected
//
// Args (in addition to is_topk's):
//   indices:   2-D int32/int64 tensor (B, N) of unified table offsets.
//   main_size: 1-element int64 tensor on the scores device holding the
//              region boundary.  It is read on device, so the op never
//              synchronizes with the host on CUDA.
//   main_ks, fresh_ks: 1-D integer tensors (B,).
//
// is_topk is the single-region case: every candidate is main.

namespace {

void select_topk_members(
    const float* scores,
    const std::vector<int64_t>& members,
    int64_t k,
    bool largest,
    std::vector<float>& values,
    float* out) {
  const auto region_size = static_cast<int64_t>(members.size());
  if (k <= 0 || region_size == 0) {
    return;
  }
  if (k >= region_size) {
    for (const auto j : members) {
      out[j] = 1.0f;
    }
    return;
  }
  values.clear();
  for (const auto j : members) {
    values.push_back(scores[j]);
  }
  const auto kth_it = values.begin() + (k - 1);
  if (largest) {
    std::nth_element(values.begin(), kth_it, values.end(), std::greater<>());
  } else {
    std::nth_element(values.begin(), kth_it, values.end());
  }
  const float kth_val = *kth_it;
  for (const auto j : members) {
    if (largest ? scores[j] >= kth_val : scores[j] <= kth_val) {
      out[j] = 1.0f;
    }
  }
}

// A null indices pointer places every candidate in the main region.
template <typename INDEX_T>
void region_topk_rows(
    const float* scores,
    const INDEX_T* indices,
    int64_t main_size,
    const int64_t* main_ks,
    const int64_t* fresh_ks,
    int64_t batch_size,
    int64_t n,
    bool largest,
    float* out) {
  at::parallel_for(0, batch_size, 1, [&](int64_t begin, int64_t end) {
    std::vector<int64_t> main_members;
    std::vector<int64_t> fresh_members;
    std::vector<float> values;
    for (int64_t b = begin; b < end; ++b) {
      const int64_t row_offset = b * n;
      main_members.clear();
      fresh_members.clear();
      for (int64_t j = 0; j < n; ++j) {
        if (indices == nullptr) {
          main_members.push_back(j);
          continue;
        }
        const auto idx = static_cast<int64_t>(indices[row_offset + j]);
        if (idx >= 0) {
          (idx < main_size ? main_members : fresh_members).push_back(j);
        }
      }
      select_topk_members(
          scores + row_offset,
          main_members,
          main_ks[b],
          largest,
          values,
          out + row_offset);
      if (fresh_ks != nullptr) {
        select_topk_members(
            scores + row_offset,
            fresh_members,
            fresh_ks[b],
            largest,
            values,
            out + row_offset);
      }
    }
  });
}

void region_topk_cpu(
    const Tensor& scores,
    const std::optional<Tensor>& indices,
    int64_t main_size,
    const Tensor& main_ks,
    const std::optional<Tensor>& fresh_ks,
    Tensor& is_topk_output,
    bool largest) {
  const auto scores_f = scores.to(at::kFloat).contiguous();
  const auto indices_c =
      indices ? indices->contiguous() : at::empty({0}, at::kLong);
  const auto main_ks_l = main_ks.to(at::kLong).contiguous();
  const auto fresh_ks_l =
      fresh_ks ? fresh_ks->to(at::kLong).contiguous() : Tensor();
  auto output_f = at::zeros(scores.sizes(), scores_f.options());

  AT_DISPATCH_INDEX_TYPES(indices_c.scalar_type(), "region_topk_cpu", [&]() {
    region_topk_rows<index_t>(
        scores_f.const_data_ptr<float>(),
        indices ? indices_c.const_data_ptr<index_t>() : nullptr,
        main_size,
        main_ks_l.const_data_ptr<int64_t>(),
        fresh_ks ? fresh_ks_l.const_data_ptr<int64_t>() : nullptr,
        scores.size(0),
        scores.size(1),
        largest,
        output_f.mutable_data_ptr<float>());
  });
  is_topk_output.copy_(output_f);
}

} // namespace

static void is_topk_cpu(
    const Tensor& scores,
    const Tensor& ks,
    Tensor& is_topk_output,
    bool largest) {
  check_is_topk_args(scores, ks, is_topk_output);
  region_topk_cpu(
      scores, std::nullopt, 0, ks, std::nullopt, is_topk_output, largest);
}

static void is_topk_with_fresh_region_cpu(
    const Tensor& scores,
    const Tensor& indices,
    const Tensor& main_size,
    const Tensor& main_ks,
    const Tensor& fresh_ks,
    Tensor& is_topk_output,
    bool largest) {
  check_is_topk_with_fresh_region_args(
      scores, indices, main_size, main_ks, fresh_ks, is_topk_output);
  region_topk_cpu(
      scores,
      indices,
      main_size.item<int64_t>(),
      main_ks,
      fresh_ks,
      is_topk_output,
      largest);
}

TORCH_LIBRARY_FRAGMENT(st, m) {
  m.def(
      "is_topk("
      "Tensor scores, "
      "Tensor ks, "
      "Tensor is_topk_output, "
      "bool largest = True) "
      "-> ()");
  m.def(
      "is_topk_with_fresh_region("
      "Tensor scores, "
      "Tensor indices, "
      "Tensor main_size, "
      "Tensor main_ks, "
      "Tensor fresh_ks, "
      "Tensor(a!) is_topk_output, "
      "bool largest = True) "
      "-> ()");
}

TORCH_LIBRARY_IMPL(st, CPU, m) {
  m.impl(
      "is_topk", torch::dispatch(c10::DispatchKey::CPU, TORCH_FN(is_topk_cpu)));
  m.impl(
      "is_topk_with_fresh_region",
      torch::dispatch(
          c10::DispatchKey::CPU, TORCH_FN(is_topk_with_fresh_region_cpu)));
}

} // namespace st::ops::is_topk
