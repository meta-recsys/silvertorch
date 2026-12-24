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

#pragma once

#include <ATen/core/Tensor.h> // @manual
#include <c10/util/Exception.h> // @manual

namespace st::ops::is_topk {

inline void check_is_topk_args(
    const at::Tensor& scores,
    const at::Tensor& ks,
    const at::Tensor& is_topk_output) {
  TORCH_CHECK(scores.dim() == 2, "scores must be 2D");
  TORCH_CHECK(
      ks.dim() == 1 && ks.size(0) == scores.size(0),
      "ks must be 1D with size equal to scores batch size");
  TORCH_CHECK(
      is_topk_output.sizes() == scores.sizes(),
      "is_topk_output must have same shape as scores");
}

inline void check_is_topk_with_fresh_region_args(
    const at::Tensor& scores,
    const at::Tensor& indices,
    const at::Tensor& main_size,
    const at::Tensor& main_ks,
    const at::Tensor& fresh_ks,
    const at::Tensor& is_topk_output) {
  check_is_topk_args(scores, main_ks, is_topk_output);
  check_is_topk_args(scores, fresh_ks, is_topk_output);
  TORCH_CHECK(
      scores.scalar_type() == at::kFloat || scores.scalar_type() == at::kHalf ||
          scores.scalar_type() == at::kBFloat16,
      "scores must be float32, float16 or bfloat16");
  TORCH_CHECK(
      is_topk_output.scalar_type() == scores.scalar_type(),
      "is_topk_output must have same dtype as scores");
  TORCH_CHECK(
      indices.sizes() == scores.sizes(),
      "indices must have same shape as scores");
  TORCH_CHECK(
      indices.scalar_type() == at::kLong || indices.scalar_type() == at::kInt,
      "indices must be int32 or int64");
  TORCH_CHECK(
      main_size.numel() == 1 && main_size.scalar_type() == at::kLong,
      "main_size must be a 1-element int64 tensor");
  TORCH_CHECK(
      at::isIntegralType(main_ks.scalar_type(), /*includeBool=*/false) &&
          at::isIntegralType(fresh_ks.scalar_type(), /*includeBool=*/false),
      "main_ks and fresh_ks must be integer tensors");
  for (const auto& t :
       {indices, main_size, main_ks, fresh_ks, is_topk_output}) {
    TORCH_CHECK(
        t.device() == scores.device(),
        "all tensors must be on the same device as scores");
  }
}

} // namespace st::ops::is_topk
