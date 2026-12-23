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
#include <ATen/MemoryOverlap.h>

#include <optional>

namespace st::ops::fused_kmean_ann {

// Shape, dtype, device and aliasing checks for
// fused_kmean_ann_fresh_region_update that need no tensor data.
inline void check_fresh_region_update_args(
    const at::Tensor& cluster_offsets,
    const at::Tensor& cluster_length,
    const at::Tensor& embeddings,
    const at::Tensor& fresh_embeddings,
    const at::Tensor& fresh_cluster_ids,
    int64_t num_main_clusters,
    const std::optional<at::Tensor>& per_embedding_scale,
    const std::optional<at::Tensor>& fresh_per_embedding_scale) {
  TORCH_CHECK(num_main_clusters > 0, "num_main_clusters must be positive");
  const auto device = embeddings.device();
  for (const at::Tensor* t :
       {&cluster_offsets,
        &cluster_length,
        &fresh_embeddings,
        &fresh_cluster_ids}) {
    TORCH_CHECK(t->device() == device, "all tensors must be on one device");
  }
  for (const at::Tensor* table : {&cluster_offsets, &cluster_length}) {
    TORCH_CHECK(
        table->dim() == 1 && table->scalar_type() == at::kLong,
        "cluster_offsets and cluster_length must be 1-D int64");
    TORCH_CHECK(
        table->size(0) == 2 * num_main_clusters,
        "cluster_offsets and cluster_length must have 2 * num_main_clusters "
        "entries, got ",
        table->size(0),
        " for num_main_clusters=",
        num_main_clusters);
  }
  TORCH_CHECK(embeddings.dim() == 2, "embeddings must be 2-D");
  TORCH_CHECK(fresh_embeddings.dim() == 2, "fresh_embeddings must be 2-D");
  TORCH_CHECK(
      fresh_embeddings.size(1) == embeddings.size(1),
      "fresh_embeddings dim ",
      fresh_embeddings.size(1),
      " does not match embeddings dim ",
      embeddings.size(1));
  TORCH_CHECK(
      fresh_embeddings.scalar_type() == embeddings.scalar_type(),
      "fresh_embeddings dtype must match embeddings dtype");
  TORCH_CHECK(
      fresh_cluster_ids.dim() == 1 &&
          fresh_cluster_ids.scalar_type() == at::kLong,
      "fresh_cluster_ids must be 1-D int64");
  TORCH_CHECK(
      fresh_cluster_ids.size(0) == fresh_embeddings.size(0),
      "fresh_cluster_ids must have one entry per fresh embedding");
  at::assert_no_overlap(embeddings, fresh_embeddings);

  TORCH_CHECK(
      per_embedding_scale.has_value() == fresh_per_embedding_scale.has_value(),
      "per_embedding_scale and fresh_per_embedding_scale must be given "
      "together");
  if (!per_embedding_scale.has_value()) {
    return;
  }
  for (const at::Tensor* scale :
       {&per_embedding_scale.value(), &fresh_per_embedding_scale.value()}) {
    TORCH_CHECK(scale->device() == device, "all tensors must be on one device");
    TORCH_CHECK(
        scale->dim() == 1 && scale->scalar_type() == at::kHalf,
        "per_embedding_scale and fresh_per_embedding_scale must be 1-D "
        "float16");
  }
  TORCH_CHECK(
      per_embedding_scale->size(0) == embeddings.size(0),
      "per_embedding_scale must have one entry per embedding row");
  TORCH_CHECK(
      fresh_per_embedding_scale->size(0) == fresh_embeddings.size(0),
      "fresh_per_embedding_scale must have one entry per fresh item");
  at::assert_no_overlap(*per_embedding_scale, *fresh_per_embedding_scale);
}

// Checks the data-dependent bounds and returns the fresh region capacity C.
// The cluster id range is only read when there are fresh items.
inline int64_t check_fresh_region_bounds(
    int64_t main_size,
    int64_t num_rows,
    int64_t num_fresh,
    int64_t min_cluster_id,
    int64_t max_cluster_id,
    int64_t num_main_clusters) {
  TORCH_CHECK(
      main_size >= 0 && main_size <= num_rows,
      "cluster_offsets[num_main_clusters]=",
      main_size,
      " is not a valid main size for ",
      num_rows,
      " embedding rows");
  const int64_t capacity = num_rows - main_size;
  TORCH_CHECK(
      num_fresh <= capacity,
      "fresh region overflow: ",
      num_fresh,
      " fresh items for a capacity of ",
      capacity);
  TORCH_CHECK(
      num_fresh == 0 ||
          (min_cluster_id >= 0 && max_cluster_id < num_main_clusters),
      "fresh_cluster_ids must be main cluster ids in [0, ",
      num_main_clusters,
      "), got range [",
      min_cluster_id,
      ", ",
      max_cluster_id,
      "]");
  return capacity;
}

} // namespace st::ops::fused_kmean_ann
