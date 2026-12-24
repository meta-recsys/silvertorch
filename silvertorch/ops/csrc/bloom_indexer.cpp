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

#include <ATen/ceil_div.h> // @manual=//caffe2:ATen-cpu
#include <torch/library.h>

#include "bloom_index_util.cuh"

namespace st::ops::bloom_indexer {

using namespace st::ops::bloom_index;

using at::Tensor;

namespace {

// ORs the bits of input doc `doc_id` into bloom row `row`.
void set_document_bits(
    int64_t* bloom_index,
    const int64_t* bundle_b_offsets,
    int64_t row,
    int64_t doc_id,
    const int32_t* feature_ids,
    int64_t feature_count,
    const int64_t* feature_offsets,
    const int64_t* feature_values,
    int64_t k) {
  int64_t column_bundle_id = row / C_BITS_IN_BLOOM_V2_COL_BUNDLE;
  int64_t column_offset_in_bundle =
      (row % C_BITS_IN_BLOOM_V2_COL_BUNDLE) / C_BITS_IN_UINT64;
  int64_t doc_offset_in_column = row % C_BITS_IN_UINT64;
  int64_t* bloom_index_bundle_ptr = bloom_index +
      bundle_b_offsets[column_bundle_id] * C_BLOOM_V2_COL_BUNDLE_SIZE;
  int64_t column_b = bundle_b_offsets[column_bundle_id + 1] -
      bundle_b_offsets[column_bundle_id];
  std::array<typename BIndexType<true>::type, MAX_K> used_b_p = {0};
  for (int64_t i = 0; i < feature_count; ++i) {
    int64_t value_start = feature_offsets[doc_id * feature_count + i];
    int64_t value_end = feature_offsets[doc_id * feature_count + i + 1];
    int64_t feature_id = static_cast<int64_t>(feature_ids[i]);
    while (value_start < value_end) {
      assign_one_bits_position<typename BIndexType<true>::type>(
          feature_id,
          feature_values[value_start++],
          column_b,
          k,
          used_b_p.data());
      for (int64_t j = 0; j < k; ++j) {
        bloom_index_bundle_ptr
            [used_b_p[j] * C_BLOOM_V2_COL_BUNDLE_SIZE +
             column_offset_in_bundle] |= (1LL << (63 - doc_offset_in_column));
      }
    }
  }
}

} // namespace

std::tuple<Tensor, Tensor> bloom_index_build_cpu(
    const Tensor& feature_ids,
    const Tensor& feature_offsets,
    const Tensor& feature_values,
    double b_multiplier,
    int64_t k,
    bool /*fast_build*/,
    int64_t fresh_capacity,
    int64_t fresh_max_feature_count) {
  TORCH_CHECK(feature_ids.scalar_type() == at::kInt);
  TORCH_CHECK(feature_offsets.scalar_type() == at::kLong);
  TORCH_CHECK(feature_values.scalar_type() == at::kLong);
  TORCH_CHECK(b_multiplier > 1.0, "b_multiplier must be greater than 1.0");
  int32_t* feature_ids_ptr = feature_ids.data_ptr<int32_t>();
  int64_t* feature_offsets_ptr = feature_offsets.data_ptr<int64_t>();
  int64_t* feature_values_ptr = feature_values.data_ptr<int64_t>();

  int64_t feature_count = feature_ids.numel();
  int64_t document_count = (feature_offsets.numel() - 1) / feature_count;
  TORCH_CHECK(
      fresh_capacity >= 0, "fresh_capacity must be >= 0, got ", fresh_capacity);
  int64_t fresh_b = fresh_capacity > 0 ? resolve_fresh_region_b(
                                             feature_offsets,
                                             feature_count,
                                             fresh_max_feature_count,
                                             k,
                                             b_multiplier)
                                       : 0;
  int64_t first_fresh_bundle = document_count / C_BITS_IN_BLOOM_V2_COL_BUNDLE;
  int64_t column_bundle_count = at::ceil_div(
      document_count + fresh_capacity, C_BITS_IN_BLOOM_V2_COL_BUNDLE);

  Tensor bundled_column_b_offsets =
      at::empty({column_bundle_count + 1}, at::kLong);
  int64_t* bundled_column_b_offsets_ptr =
      bundled_column_b_offsets.data_ptr<int64_t>();
  bundled_column_b_offsets_ptr[0] = 0;
  for (int i = 0; i < column_bundle_count; ++i) {
    int64_t max_feature_count_in_column = 0;
    for (int j = 0; j < C_BITS_IN_BLOOM_V2_COL_BUNDLE; ++j) {
      int64_t doc_id = i * C_BITS_IN_BLOOM_V2_COL_BUNDLE + j;
      if (doc_id < document_count) {
        int64_t doc_feature_count = 0;
        for (int f = 0; f < feature_count; ++f) {
          int64_t feature_idx = doc_id * feature_count + f;
          doc_feature_count += feature_offsets_ptr[feature_idx + 1] -
              feature_offsets_ptr[feature_idx];
        }
        max_feature_count_in_column =
            std::max(max_feature_count_in_column, doc_feature_count);
      }
    }
    int64_t column_b = static_cast<int64_t>(
        static_cast<double>(max_feature_count_in_column * k) * b_multiplier);
    if (i >= first_fresh_bundle) {
      column_b = std::max(column_b, fresh_b);
    }
    bundled_column_b_offsets_ptr[i + 1] =
        bundled_column_b_offsets_ptr[i] + column_b;
  }

  Tensor bloom_index = at::zeros(
      {bundled_column_b_offsets_ptr[column_bundle_count] *
       C_BLOOM_V2_COL_BUNDLE_SIZE},
      at::kLong);
  int64_t* bloom_index_ptr = bloom_index.data_ptr<int64_t>();
  for (int64_t doc_id = 0; doc_id < document_count; ++doc_id) {
    set_document_bits(
        bloom_index_ptr,
        bundled_column_b_offsets_ptr,
        doc_id,
        doc_id,
        feature_ids_ptr,
        feature_count,
        feature_offsets_ptr,
        feature_values_ptr,
        k);
  }
  return std::make_tuple(
      std::move(bloom_index), std::move(bundled_column_b_offsets));
}

void bloom_index_fresh_region_update_cpu(
    const Tensor& bloom_index,
    const Tensor& bloom_bundle_b_offsets,
    const Tensor& feature_ids,
    const Tensor& feature_offsets,
    const Tensor& feature_values,
    int64_t region_start,
    int64_t region_capacity,
    int64_t k,
    const std::optional<Tensor>& dest_rows) {
  TORCH_CHECK(bloom_index.is_cpu(), "bloom_index must be on CPU");
  Tensor b_offsets = check_bloom_fresh_region_update_args(
      bloom_index,
      bloom_bundle_b_offsets,
      feature_ids,
      feature_offsets,
      feature_values,
      region_start,
      region_capacity,
      k,
      dest_rows);
  const int64_t* b_offsets_ptr = b_offsets.data_ptr<int64_t>();
  auto* bloom_index_ptr =
      reinterpret_cast<uint64_t*>(bloom_index.data_ptr<int64_t>());
  const int64_t region_end = region_start + region_capacity;

  for (int64_t column = region_start / C_BITS_IN_UINT64;
       column * C_BITS_IN_UINT64 < region_end;
       ++column) {
    const int64_t bundle = column / C_BLOOM_V2_COL_BUNDLE_SIZE;
    const uint64_t keep =
        ~doc_range_mask_in_column(column, region_start, region_end);
    uint64_t* column_ptr = bloom_index_ptr +
        b_offsets_ptr[bundle] * C_BLOOM_V2_COL_BUNDLE_SIZE +
        column % C_BLOOM_V2_COL_BUNDLE_SIZE;
    for (int64_t pos = 0;
         pos < b_offsets_ptr[bundle + 1] - b_offsets_ptr[bundle];
         ++pos) {
      column_ptr[pos * C_BLOOM_V2_COL_BUNDLE_SIZE] &= keep;
    }
  }

  const int64_t feature_count = feature_ids.numel();
  const int64_t doc_count = (feature_offsets.numel() - 1) / feature_count;
  const int64_t* dest_rows_ptr =
      dest_rows.has_value() ? dest_rows->data_ptr<int64_t>() : nullptr;
  for (int64_t doc_id = 0; doc_id < doc_count; ++doc_id) {
    set_document_bits(
        bloom_index.data_ptr<int64_t>(),
        b_offsets_ptr,
        dest_rows_ptr != nullptr ? dest_rows_ptr[doc_id]
                                 : region_start + doc_id,
        doc_id,
        feature_ids.data_ptr<int32_t>(),
        feature_count,
        feature_offsets.data_ptr<int64_t>(),
        feature_values.data_ptr<int64_t>(),
        k);
  }
}

TORCH_LIBRARY_FRAGMENT(st, m) {
  // bloom_index_build: build a bloom index (v2 layout) over N docs.
  //
  // Layout: docs are grouped into columns of 64 docs and column bundles of
  // 32 columns (2048 docs). Each bundle has its own b, derived from the
  // largest per-doc value count in it; bloom_bundle_b_offsets[i] is the
  // prefix sum of b over bundles. Bit p of doc d lives in the int64 word
  // (b_offsets[d / 2048] + p) * 32 + (d / 64) % 32, at bit 63 - d % 64.
  //
  // fresh_capacity = C > 0 sizes the index for a unified [N + C] doc space:
  // main docs in [0, N) and a reserved fresh region [N, N + C) that starts
  // empty (no bits set) and is later rewritten in place by
  // bloom_index_fresh_region_update. Every bundle overlapping the region gets
  // b >= the sizing rule applied to fresh_max_feature_count values per doc
  // (negative: the largest per-doc value count of the main docs). Main doc
  // bits do not depend on C except through the b of the bundle shared with
  // the region start.
  m.def(
      "bloom_index_build("
      "Tensor feature_ids, "
      "Tensor feature_offsets, "
      "Tensor feature_values, "
      "float b_multiplier, "
      "int k, "
      "bool fast_build=False, "
      "int fresh_capacity=0, "
      "int fresh_max_feature_count=-1"
      ") -> (Tensor, Tensor)");

  // bloom_index_fresh_region_update: rewrite the fresh region of a unified
  // [N + C] bloom index in place, keeping the layout (bloom_bundle_b_offsets)
  // of the original build.
  //
  // Clears every bit of docs [region_start, region_start + region_capacity)
  // and then sets the bits of the M <= region_capacity given docs into rows
  // [region_start, region_start + M): doc i goes to row dest_rows[i] if
  // dest_rows is given (e.g. the rows returned by
  // fused_kmean_ann_fresh_region_update, so the bloom rows line up with the
  // embedding rows), else to row region_start + i. Rows [region_start + M,
  // region_start + region_capacity) stay empty. Bits of docs outside the
  // region, including main docs sharing a 64-doc column with the region
  // boundary, are never modified. Validation happens before any write.
  //
  // Args:
  //   bloom_index, bloom_bundle_b_offsets: output of bloom_index_build with
  //     fresh_capacity >= region_capacity (every bundle overlapping the region
  //     must have b >= k).
  //   feature_ids, feature_offsets, feature_values: the M fresh docs, in the
  //     same format as bloom_index_build.
  //   region_start: N, the first row of the fresh region.
  //   region_capacity: C.
  //   k: the k passed to bloom_index_build.
  //   dest_rows: optional 1-D int64 (M), a permutation of
  //     [region_start, region_start + M).
  m.def(
      "bloom_index_fresh_region_update("
      "Tensor(a!) bloom_index, "
      "Tensor bloom_bundle_b_offsets, "
      "Tensor feature_ids, "
      "Tensor feature_offsets, "
      "Tensor feature_values, "
      "int region_start, "
      "int region_capacity, "
      "int k, "
      "Tensor? dest_rows=None"
      ") -> ()");
}

TORCH_LIBRARY_IMPL(st, CPU, m) {
  m.impl(
      "bloom_index_build",
      torch::dispatch(c10::DispatchKey::CPU, TORCH_FN(bloom_index_build_cpu)));
  m.impl(
      "bloom_index_fresh_region_update",
      torch::dispatch(
          c10::DispatchKey::CPU,
          TORCH_FN(bloom_index_fresh_region_update_cpu)));
}

} // namespace st::ops::bloom_indexer
