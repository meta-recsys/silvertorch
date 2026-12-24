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

#include <ATen/ATen.h>
#include <c10/util/Exception.h>
#include <algorithm>
#include <cstdint>
#include <cstring>

#include "bloom_index_util.h"

namespace st::ops::bloom_index {

using at::Tensor;

int32_t get_max_stack_size_impl(
    const std::vector<Operator>& operators,
    const std::vector<int32_t>& offsets) {
  int32_t max_stack_size = 0;
  int32_t stack_size = 0;
  for (size_t j = 0; j < operators.size(); ++j) {
    switch (operators[j]) {
      case Operator::TERM:
      case Operator::EMPTY:
        stack_size++;
        break;

      case Operator::AND:
      case Operator::OR:
      case Operator::NOT:
        // NOLINTNEXTLINE: Array accesses with `[]` will segfault
        int32_t children = offsets[j + 1] - offsets[j];
        stack_size -= children;
        stack_size += 1;
        break;
    }

    if (stack_size > max_stack_size) {
      max_stack_size = stack_size;
    }

    TORCH_CHECK(
        stack_size >= 0,
        "stack size can't never go negative, it means some coding problem in decode_query.");
  }
  return max_stack_size;
}

template <bool is_bloom_index_v2>
int32_t get_max_stack_size(
    const std::vector<QueryPlan<is_bloom_index_v2>>& query_plans) {
  int32_t max_stack_size = 0;
  for (const auto& query_plan : query_plans) {
    int32_t s =
        get_max_stack_size_impl(query_plan.operators, query_plan.offsets);
    if (s > max_stack_size) {
      max_stack_size = s;
    }
  }
  return max_stack_size;
}

size_t align_size(size_t size) {
  static constexpr size_t c_MEMORY_ALIGN = 8;
  if (size % c_MEMORY_ALIGN != 0) {
    size = (size / c_MEMORY_ALIGN + 1) * c_MEMORY_ALIGN;
  }
  return size;
}

template <typename T>
void _add_size_and_data(
    const std::vector<T>& vec,
    std::vector<char>& query_plan_data_vec /* output */,
    std::vector<size_t>& query_plan_data_offsets_vec /* output */) {
  using ValueType = std::conditional_t<std::is_same_v<T, Operator>, uint8_t, T>;
  auto offset = query_plan_data_vec.size();
  query_plan_data_vec.resize(
      offset + align_size(vec.size() * sizeof(ValueType)));
  // @lint-ignore CLANGSECURITY facebook-security-vulnerable-memcpy
  if (!vec.empty()) {
    std::memcpy(
        query_plan_data_vec.data() + offset,
        vec.data(),
        vec.size() * sizeof(ValueType));
  }
  query_plan_data_offsets_vec.push_back(offset);
  query_plan_data_offsets_vec.push_back(
      offset + vec.size() * sizeof(ValueType));
}

template <bool is_bloom_index_v2>
uint32_t encode_query_plans(
    const std::vector<QueryPlan<is_bloom_index_v2>>& query_plans,
    std::vector<char>& query_plan_data_vec /* output */,
    std::vector<size_t>& query_plan_data_offsets_vec /* output */) {
  TORCH_CHECK(query_plan_data_vec.empty());
  TORCH_CHECK(query_plan_data_offsets_vec.empty());
  static_assert(
      sizeof(QueryPlan<is_bloom_index_v2>) == 96,
      "Need to update C_NUM_OFFSETS_PER_PLAN, QueryPlanCuda and below code if you add fields to QueryPlan");
  uint32_t max_stack_size = get_max_stack_size<is_bloom_index_v2>(query_plans);
  for (const auto& plan : query_plans) {
    _add_size_and_data(
        plan.operators, query_plan_data_vec, query_plan_data_offsets_vec);
    _add_size_and_data(
        plan.offsets, query_plan_data_vec, query_plan_data_offsets_vec);
    _add_size_and_data(
        plan.parameters, query_plan_data_vec, query_plan_data_offsets_vec);
    _add_size_and_data(
        plan.oneBitsPosition, query_plan_data_vec, query_plan_data_offsets_vec);
  }
  return max_stack_size;
}

template <bool is_bloom_index_v2>
void decode_query_plan(
    const Tensor& query_plan_data_cuda,
    const Tensor& query_plan_offsets,
    size_t offset,
    Tensor& operators /* output */,
    Tensor& offsets /* output */,
    Tensor& parameters /* output */,
    Tensor& oneBitsPosition /* output */) {
  static_assert(
      sizeof(QueryPlan<is_bloom_index_v2>) == 96,
      "Need to update C_NUM_OFFSETS_PER_PLAN, QueryPlanCuda and below code if you add fields to QueryPlan");

  auto query_plan_offsets_acc = query_plan_offsets.accessor<int64_t, 1>();
  // NOLINTBEGIN(bugprone-narrowing-conversions,cppcoreguidelines-narrowing-conversions)
  auto operators_start = query_plan_offsets_acc[offset];
  auto operators_end = query_plan_offsets_acc[offset + 1];
  auto offsets_start = query_plan_offsets_acc[offset + 2];
  auto offsets_end = query_plan_offsets_acc[offset + 3];
  auto parameters_start = query_plan_offsets_acc[offset + 4];
  auto parameters_end = query_plan_offsets_acc[offset + 5];
  auto oneBitsPosition_start = query_plan_offsets_acc[offset + 6];
  auto oneBitsPosition_end = query_plan_offsets_acc[offset + 7];
  // NOLINTEND(bugprone-narrowing-conversions,cppcoreguidelines-narrowing-conversions)

  operators = at::from_blob(
      query_plan_data_cuda.data_ptr<int8_t>() + operators_start,
      {static_cast<int64_t>(operators_end - operators_start)}, // size
      c10::TensorOptions().dtype(c10::CppTypeToScalarType<uint8_t>::value));

  offsets = at::from_blob(
      query_plan_data_cuda.data_ptr<int8_t>() + offsets_start,
      {static_cast<int64_t>(
          (offsets_end - offsets_start) * sizeof(int8_t) /
          sizeof(int32_t))}, // size
      c10::TensorOptions().dtype(c10::CppTypeToScalarType<int32_t>::value));

  parameters = at::from_blob(
      query_plan_data_cuda.data_ptr<int8_t>() + parameters_start,
      {static_cast<int64_t>(
          (parameters_end - parameters_start) * sizeof(int8_t) /
          sizeof(int32_t))}, // size
      c10::TensorOptions().dtype(c10::CppTypeToScalarType<int32_t>::value));

  oneBitsPosition = at::from_blob(
      query_plan_data_cuda.data_ptr<int8_t>() + oneBitsPosition_start,
      {static_cast<int64_t>(
          (oneBitsPosition_end - oneBitsPosition_start) * sizeof(int8_t) /
          sizeof(typename QueryPlanOneBitsPType<
                 is_bloom_index_v2>::type))}, // size
      c10::TensorOptions().dtype(
          c10::CppTypeToScalarType<
              typename QueryPlanOneBitsPType<is_bloom_index_v2>::type>::value));
}

int64_t resolve_fresh_region_b(
    const Tensor& feature_offsets,
    int64_t feature_count,
    int64_t fresh_max_feature_count,
    int64_t k,
    double b_multiplier) {
  TORCH_CHECK(
      fresh_max_feature_count != 0,
      "fresh_max_feature_count must be positive, or negative to derive it "
      "from the main docs");
  int64_t max_feature_count = fresh_max_feature_count;
  if (max_feature_count < 0) {
    max_feature_count = 1;
    int64_t main_doc_count = (feature_offsets.numel() - 1) / feature_count;
    if (main_doc_count > 0) {
      Tensor doc_bounds = feature_offsets.slice(
          0, 0, main_doc_count * feature_count + 1, feature_count);
      max_feature_count = std::max<int64_t>(
          max_feature_count,
          (doc_bounds.slice(0, 1) - doc_bounds.slice(0, 0, main_doc_count))
              .max()
              .item<int64_t>());
    }
  }
  int64_t b = static_cast<int64_t>(
      static_cast<double>(max_feature_count * k) * b_multiplier);
  TORCH_CHECK(
      b <= MAX_B_V2, "fresh region b ", b, " exceeds MAX_B_V2 ", MAX_B_V2);
  return b;
}

Tensor check_bloom_fresh_region_update_args(
    const Tensor& bloom_index,
    const Tensor& bloom_bundle_b_offsets,
    const Tensor& feature_ids,
    const Tensor& feature_offsets,
    const Tensor& feature_values,
    int64_t region_start,
    int64_t region_capacity,
    int64_t k,
    const std::optional<Tensor>& dest_rows) {
  const auto device = bloom_index.device();
  TORCH_CHECK(
      bloom_index.dim() == 1 && bloom_index.scalar_type() == at::kLong &&
          bloom_index.is_contiguous(),
      "bloom_index must be a contiguous 1-D int64 tensor");
  TORCH_CHECK(
      bloom_bundle_b_offsets.dim() == 1 &&
          bloom_bundle_b_offsets.scalar_type() == at::kLong &&
          bloom_bundle_b_offsets.numel() >= 1,
      "bloom_bundle_b_offsets must be a non-empty 1-D int64 tensor");
  TORCH_CHECK(
      feature_ids.scalar_type() == at::kInt && feature_ids.dim() == 1 &&
          feature_ids.numel() > 0 && feature_ids.is_contiguous(),
      "feature_ids must be a non-empty contiguous 1-D int32 tensor");
  TORCH_CHECK(
      feature_offsets.scalar_type() == at::kLong &&
          feature_offsets.dim() == 1 && feature_offsets.numel() >= 1 &&
          feature_offsets.is_contiguous(),
      "feature_offsets must be a non-empty contiguous 1-D int64 tensor");
  TORCH_CHECK(
      feature_values.scalar_type() == at::kLong && feature_values.dim() == 1 &&
          feature_values.is_contiguous(),
      "feature_values must be a contiguous 1-D int64 tensor");
  for (const Tensor* t :
       {&bloom_bundle_b_offsets,
        &feature_ids,
        &feature_offsets,
        &feature_values}) {
    TORCH_CHECK(
        t->device() == device,
        "all inputs must be on the bloom_index device ",
        device,
        ", got ",
        t->device());
  }
  const int64_t feature_count = feature_ids.numel();
  TORCH_CHECK(
      (feature_offsets.numel() - 1) % feature_count == 0,
      "feature_offsets size ",
      feature_offsets.numel(),
      " must be 1 + a multiple of the feature_ids size ",
      feature_count);
  const int64_t doc_count = (feature_offsets.numel() - 1) / feature_count;
  TORCH_CHECK(
      k > 0 && k <= static_cast<int64_t>(MAX_K),
      "k must be in [1, ",
      MAX_K,
      "], got ",
      k);
  TORCH_CHECK(
      region_start >= 0, "region_start must be >= 0, got ", region_start);
  TORCH_CHECK(
      region_capacity >= 0,
      "region_capacity must be >= 0, got ",
      region_capacity);
  TORCH_CHECK(
      doc_count <= region_capacity,
      "fresh doc count ",
      doc_count,
      " exceeds region_capacity ",
      region_capacity);

  Tensor b_offsets = bloom_bundle_b_offsets.to(at::kCPU).contiguous();
  const int64_t* b_offsets_ptr = b_offsets.data_ptr<int64_t>();
  const int64_t bundle_count = b_offsets.numel() - 1;
  const int64_t region_end = region_start + region_capacity;
  TORCH_CHECK(
      region_end <= bundle_count * C_BITS_IN_BLOOM_V2_COL_BUNDLE,
      "fresh region [",
      region_start,
      ", ",
      region_end,
      ") exceeds the ",
      bundle_count * C_BITS_IN_BLOOM_V2_COL_BUNDLE,
      " docs addressable by the bloom index");
  TORCH_CHECK(
      bloom_index.numel() ==
          b_offsets_ptr[bundle_count] * C_BLOOM_V2_COL_BUNDLE_SIZE,
      "bloom_index size ",
      bloom_index.numel(),
      " does not match bloom_bundle_b_offsets[-1] * ",
      C_BLOOM_V2_COL_BUNDLE_SIZE,
      " = ",
      b_offsets_ptr[bundle_count] * C_BLOOM_V2_COL_BUNDLE_SIZE);
  if (region_capacity > 0) {
    for (int64_t bundle = region_start / C_BITS_IN_BLOOM_V2_COL_BUNDLE;
         bundle * C_BITS_IN_BLOOM_V2_COL_BUNDLE < region_end;
         ++bundle) {
      const int64_t b = b_offsets_ptr[bundle + 1] - b_offsets_ptr[bundle];
      TORCH_CHECK(
          b >= k,
          "column bundle ",
          bundle,
          " overlapping the fresh region has b = ",
          b,
          " < k = ",
          k,
          "; build the index with fresh_capacity covering the region");
    }
  }

  const int64_t value_end = feature_offsets[-1].item<int64_t>();
  TORCH_CHECK(
      value_end <= feature_values.numel(),
      "feature_offsets[-1] = ",
      value_end,
      " exceeds the feature_values size ",
      feature_values.numel());

  if (dest_rows.has_value()) {
    TORCH_CHECK(
        dest_rows->scalar_type() == at::kLong && dest_rows->dim() == 1 &&
            dest_rows->is_contiguous() && dest_rows->device() == device,
        "dest_rows must be a contiguous 1-D int64 tensor on the bloom_index device");
    TORCH_CHECK(
        dest_rows->numel() == doc_count,
        "dest_rows size ",
        dest_rows->numel(),
        " must equal the fresh doc count ",
        doc_count);
    if (doc_count > 0) {
      auto [min_row, max_row] = at::aminmax(*dest_rows);
      TORCH_CHECK(
          min_row.item<int64_t>() >= region_start &&
              max_row.item<int64_t>() < region_start + doc_count,
          "dest_rows must lie in [region_start, region_start + M) = [",
          region_start,
          ", ",
          region_start + doc_count,
          ")");
      TORCH_CHECK(
          std::get<0>(at::_unique(*dest_rows, /*sorted=*/false)).numel() ==
              doc_count,
          "dest_rows must not contain duplicates");
    }
  }
  return b_offsets;
}

// Template instantiations
template int32_t get_max_stack_size<false>(
    const std::vector<QueryPlan<false>>&);

template int32_t get_max_stack_size<true>(const std::vector<QueryPlan<true>>&);

template uint32_t encode_query_plans<false>(
    const std::vector<QueryPlan<false>>&,
    std::vector<char>&,
    std::vector<size_t>&);

template uint32_t encode_query_plans<true>(
    const std::vector<QueryPlan<true>>&,
    std::vector<char>&,
    std::vector<size_t>&);

template void decode_query_plan<false>(
    const at::Tensor&,
    const at::Tensor&,
    size_t,
    at::Tensor&,
    at::Tensor&,
    at::Tensor&,
    at::Tensor&);

template void decode_query_plan<true>(
    const at::Tensor&,
    const at::Tensor&,
    size_t,
    at::Tensor&,
    at::Tensor&,
    at::Tensor&,
    at::Tensor&);

} // namespace st::ops::bloom_index

// OSS-only: provide a Python module entry point so `import silvertorch._C`
// works after `pip install`. Internal BUCK builds load the .so via
// torch.ops.load_library which uses dlopen directly (no PyInit needed) and
// do not define TORCH_EXTENSION_NAME, so this block is excluded internally.
// All ops register themselves via TORCH_LIBRARY_FRAGMENT static initializers
// elsewhere in the extension; this module body is intentionally empty.
#ifdef TORCH_EXTENSION_NAME
#include <torch/extension.h> // @manual  OSS-only entry point; cpp_extension provides this
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  (void)m;
}
#endif
