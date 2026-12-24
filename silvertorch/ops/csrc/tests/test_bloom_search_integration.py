# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pyre-unsafe

import unittest

import silvertorch.ops._load_ops  # noqa: F401
import torch

# Keep integration test library loading aligned with the dedicated bloom tests.
# @oss-disable[end= ]: torch.ops.load_library("//silvertorch/oss/ops/csrc:bloom_indexer")
# @oss-disable[end= ]: torch.ops.load_library("//silvertorch/oss/ops/csrc:bloom_indexer_gpu")
# @oss-disable[end= ]: torch.ops.load_library("//silvertorch/oss/ops/csrc:bloom_index_search")
torch.ops.load_library(
    "//silvertorch/oss/ops/csrc:bloom_index_search_gpu"
# @oss-disable[end= ]: )
torch.ops.load_library(
    "//silvertorch/oss/ops/csrc:expression_query_parser"
# @oss-disable[end= ]: )


def _make_features(
    num_docs: int,
    features_per_doc: list[list[tuple[int, int]]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build feature tensors from per-document feature lists.

    Args:
        num_docs: number of documents
        features_per_doc: list of [(feature_id, feature_value), ...] per doc.
            All documents must reference the same set of feature_ids.

    Returns:
        feature_ids, feature_offsets, feature_values
    """
    all_feat_ids = sorted({fid for doc in features_per_doc for fid, _ in doc})
    feature_ids = torch.tensor(all_feat_ids, dtype=torch.int32)
    num_features = len(all_feat_ids)

    # Build per-(doc, feature_id) value lists
    doc_feat_values: list[list[list[int]]] = []
    for doc_feats in features_per_doc:
        feat_map: dict[int, list[int]] = {fid: [] for fid in all_feat_ids}
        for fid, fval in doc_feats:
            feat_map[fid].append(fval)
        doc_feat_values.append([sorted(feat_map[fid]) for fid in all_feat_ids])

    values = []
    offsets = [0]
    for doc_idx in range(num_docs):
        for feat_idx in range(num_features):
            vals = doc_feat_values[doc_idx][feat_idx]
            values.extend(vals)
            offsets.append(len(values))

    feature_values = torch.tensor(values, dtype=torch.long)
    feature_offsets = torch.tensor(offsets, dtype=torch.long)
    return feature_ids, feature_offsets, feature_values


def _build_and_search(
    features_per_doc: list[list[tuple[int, int]]],
    expressions: list[str],
    k: int = 3,
    hash_k: int = 7,
    b_multiplier: float = 2.0,
    return_bool_mask: bool = True,
) -> torch.Tensor:
    """End-to-end: build bloom index → parse expressions → search."""
    num_docs = len(features_per_doc)
    feature_ids, feature_offsets, feature_values = _make_features(
        num_docs, features_per_doc
    )

    bloom_index, bundle_b_offsets = torch.ops.st.bloom_index_build(
        feature_ids, feature_offsets, feature_values, b_multiplier, hash_k
    )

    silvertorch_ks = torch.ones(1, dtype=torch.long)
    _, tensors = torch.ops.st.parse_expression_query_batch(
        expressions, silvertorch_ks, hash_k, True, 5
    )

    return torch.ops.st.bloom_index_search_batch(
        bloom_index,
        bundle_b_offsets,
        tensors[0],
        tensors[1],
        k,
        hash_k,
        return_bool_mask,
    )


class TestBloomSearchIntegration(unittest.TestCase):
    """End-to-end integration tests: bloom_indexer → expression_parser → search."""

    def test_single_feature_match(self) -> None:
        # Doc 0 has feature (1, 100)
        result = _build_and_search(
            features_per_doc=[[(1, 100)]],
            expressions=["1:100"],
        )
        self.assertEqual(result.dim(), 2)
        self.assertEqual(result.size(0), 1)  # 1 query
        self.assertTrue(result[0, 0].item())  # doc 0 should match

    def test_no_match(self) -> None:
        # Doc 0 has feature (1, 100), query for (2, 200) which doesn't exist
        result = _build_and_search(
            features_per_doc=[[(1, 100)]],
            expressions=["2:200"],
            return_bool_mask=False,
        )
        self.assertEqual(result.dtype, torch.long)
        self.assertEqual(result.size(0), 1)

    def test_and_query(self) -> None:
        # Doc 0 has both features
        result = _build_and_search(
            features_per_doc=[[(1, 100), (2, 200)]],
            expressions=["1:100 AND 2:200"],
        )
        self.assertTrue(result[0, 0].item())

    def test_or_query(self) -> None:
        # Doc 0 has only feature (1, 100), OR should still match
        result = _build_and_search(
            features_per_doc=[[(1, 100)]],
            expressions=["1:100 OR 2:200"],
        )
        self.assertTrue(result[0, 0].item())

    def test_not_query(self) -> None:
        # Doc 0 has feature (1, 100), NOT 2:200 should match (2:200 not present)
        result = _build_and_search(
            features_per_doc=[[(1, 100)]],
            expressions=["NOT 2:200"],
        )
        self.assertTrue(result[0, 0].item())

    def test_multi_doc(self) -> None:
        # Multiple documents with different features
        result = _build_and_search(
            features_per_doc=[
                [(1, 100), (2, 200)],  # doc 0: has both
                [(1, 100)],  # doc 1: has only (1, 100)
                [(2, 200)],  # doc 2: has only (2, 200)
            ],
            expressions=["1:100 AND 2:200"],
        )
        self.assertEqual(result.size(0), 1)  # 1 query

    def test_batch_queries(self) -> None:
        result = _build_and_search(
            features_per_doc=[[(1, 100), (2, 200)]],
            expressions=["1:100", "2:200", "1:100 AND 2:200"],
        )
        self.assertEqual(result.size(0), 3)

    def test_output_bool_mask(self) -> None:
        result = _build_and_search(
            features_per_doc=[[(1, 100)]],
            expressions=["1:100"],
            return_bool_mask=True,
        )
        self.assertEqual(result.dtype, torch.bool)

    def test_output_bitmask(self) -> None:
        result = _build_and_search(
            features_per_doc=[[(1, 100)]],
            expressions=["1:100"],
            return_bool_mask=False,
        )
        self.assertEqual(result.dtype, torch.long)


def _member_bits(
    response: tuple[torch.Tensor, torch.Tensor, torch.Tensor], lengths: list[int]
) -> list[list[bool]]:
    """Decodes a partial response into one match bit per probed doc."""
    cumsum, firsts, words = (t.tolist() for t in response)
    bits = []
    start_column = 0
    for j, length in enumerate(lengths):
        positions = [firsts[j] + i for i in range(length)]
        bits.append(
            [
                bool((words[start_column + p // 64] >> (63 - p % 64)) & 1)
                for p in positions
            ]
        )
        start_column = cumsum[j]
    return bits


class TestBloomSearchFreshRegion(unittest.TestCase):
    """End-to-end over a unified [N + C] doc space: build with a reserved
    fresh region, stream fresh docs into it, and search with paired
    [main | fresh] clusters (main cluster c is paired with sub-bucket c + K)."""

    K = 2
    HASH_K = 7
    CAPACITY = 4
    # Main clusters: docs [0, 3) and [3, 5); N = main_size = 5.
    MAIN_OFFSETS = [0, 3]
    MAIN_LENGTHS = [3, 2]
    MAIN_DOCS = [[(1, 100 + d), (2, 7)] for d in range(5)]

    def setUp(self) -> None:
        self.main_size = len(self.MAIN_DOCS)
        feature_ids, offsets, values = _make_features(self.main_size, self.MAIN_DOCS)
        self.feature_ids = feature_ids
        self.bloom_index, self.b_offsets = torch.ops.st.bloom_index_build(
            feature_ids, offsets, values, 2.0, self.HASH_K, False, self.CAPACITY
        )

    def _stream(self, fresh: list[tuple[int, list[tuple[int, int]]]]) -> list[int]:
        """Writes (cluster id, features) items grouped by sub-bucket and returns
        the [2K] cluster offsets followed by the [2K] cluster lengths."""
        order = sorted(range(len(fresh)), key=lambda i: fresh[i][0])
        dest_rows = [0] * len(fresh)
        for position, i in enumerate(order):
            dest_rows[i] = self.main_size + position
        offsets = torch.zeros(1, dtype=torch.long)
        values = torch.zeros(0, dtype=torch.long)
        if fresh:
            _, offsets, values = _make_features(
                len(fresh), [features for _, features in fresh]
            )
        torch.ops.st.bloom_index_fresh_region_update(
            self.bloom_index,
            self.b_offsets,
            self.feature_ids,
            offsets,
            values,
            self.main_size,
            self.CAPACITY,
            self.HASH_K,
            torch.tensor(dest_rows, dtype=torch.long),
        )
        fresh_lengths = [sum(c == k for c, _ in fresh) for k in range(self.K)]
        fresh_offsets = [self.main_size + sum(fresh_lengths[:k]) for k in range(self.K)]
        return self.MAIN_OFFSETS + fresh_offsets + self.MAIN_LENGTHS + fresh_lengths

    def _parse(self, expression: str) -> tuple[torch.Tensor, torch.Tensor]:
        _, tensors = torch.ops.st.parse_expression_query_batch(
            [expression], torch.ones(1, dtype=torch.long), self.HASH_K, True, 5
        )
        return tensors[0], tensors[1]

    def _probe(
        self, expression: str, cluster: int, layout: list[int]
    ) -> tuple[list[int], list[int], list[list[bool]], torch.Tensor]:
        """Probes main cluster `cluster` and its fresh sub-bucket."""
        offsets = [layout[cluster], layout[cluster + self.K]]
        lengths = [layout[2 * self.K + cluster], layout[3 * self.K + cluster]]
        plans_data, plans_offsets = self._parse(expression)
        response = torch.ops.st.bloom_index_search_batch_return_partial_response(
            self.bloom_index,
            self.b_offsets,
            plans_data,
            plans_offsets,
            torch.tensor([offsets]),
            torch.tensor([lengths]),
            3,
            self.HASH_K,
        )
        return offsets, lengths, _member_bits(response, lengths), response[0]

    def test_fresh_docs_found_through_paired_probe(self) -> None:
        layout = self._stream([(1, [(1, 900), (2, 8)]), (0, [(1, 901), (2, 8)])])
        offsets, _, bits, _ = self._probe("1:900", 1, layout)
        # The sub-bucket of cluster 1 starts after the one of cluster 0.
        self.assertEqual(offsets[1], self.main_size + 1)
        self.assertGreaterEqual(offsets[1], self.main_size)  # is_from_fresh
        self.assertEqual(bits[1], [True])

        _, _, bits, _ = self._probe("2:7", 0, layout)
        self.assertEqual(bits[0], [True, True, True])

    def test_replaced_region_drops_stale_docs(self) -> None:
        self._stream([(1, [(1, 900), (2, 8)]), (0, [(1, 901), (2, 8)])])
        layout = self._stream([(1, [(1, 902), (2, 8)])])
        # Sub-bucket of cluster 0 is now empty and contributes no column.
        _, lengths, bits, column_counts_cumsum = self._probe("1:901", 0, layout)
        self.assertEqual(lengths[1], 0)
        self.assertEqual(bits[1], [])
        self.assertEqual(column_counts_cumsum[1].item(), column_counts_cumsum[0].item())
        _, _, bits, _ = self._probe("1:902", 1, layout)
        self.assertEqual(bits[1], [True])

        full = torch.ops.st.bloom_index_search_batch(
            self.bloom_index,
            self.b_offsets,
            *self._parse("1:900"),
            3,
            self.HASH_K,
            True,
        )
        # Row N + 1 is empty after the second update.
        self.assertFalse(full[0, self.main_size + 1].item())

    def test_empty_update_clears_region(self) -> None:
        self._stream([(1, [(1, 900), (2, 8)])])
        layout = self._stream([])
        self.assertEqual(layout[3 * self.K :], [0, 0])
        _, _, bits, _ = self._probe("2:7", 1, layout)
        self.assertEqual(bits, [[True, True], []])
