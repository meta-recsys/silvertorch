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

#include <ATen/ATen.h>
#include <optional>
#include <tuple>

namespace st {
namespace ops {
namespace bloom_indexer {

using at::Tensor;

std::tuple<Tensor, Tensor> bloom_index_build_cuda(
    const Tensor& feature_ids,
    const Tensor& feature_offsets,
    const Tensor& feature_values,
    double b_multiplier,
    int64_t k,
    bool fast_build = false,
    int64_t fresh_capacity = 0,
    int64_t fresh_max_feature_count = -1);

void bloom_index_fresh_region_update_cuda(
    const Tensor& bloom_index,
    const Tensor& bloom_bundle_b_offsets,
    const Tensor& feature_ids,
    const Tensor& feature_offsets,
    const Tensor& feature_values,
    int64_t region_start,
    int64_t region_capacity,
    int64_t k,
    const std::optional<Tensor>& dest_rows);

} // namespace bloom_indexer
} // namespace ops
} // namespace st
