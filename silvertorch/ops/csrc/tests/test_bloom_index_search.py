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

"""Tests for bloom_index_search_batch and generate_column_info_for_clusters
-- CPU and GPU cross-validated."""

import unittest

import silvertorch.ops._load_ops  # noqa: F401
import torch

# fmt: off
# @oss-disable[end= ]: torch.ops.load_library("//silvertorch/oss/ops/csrc:bloom_indexer")
# @oss-disable[end= ]: torch.ops.load_library("//silvertorch/oss/ops/csrc:bloom_indexer_gpu")
# @oss-disable[end= ]: torch.ops.load_library("//silvertorch/oss/ops/csrc:bloom_index_search")
# @oss-disable[end= ]: torch.ops.load_library("//silvertorch/oss/ops/csrc:bloom_index_search_gpu")
# @oss-disable[end= ]: torch.ops.load_library("//silvertorch/oss/ops/csrc:expression_query_parser")
# fmt: on

HAS_CUDA = torch.cuda.is_available()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_features(
    num_docs: int, num_features: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    feature_ids = torch.arange(num_features, dtype=torch.int32)
    values = []
    offsets = [0]
    for doc in range(num_docs):
        for feat in range(num_features):
            values.append(doc * 100 + feat)
            offsets.append(len(values))
    feature_values = torch.tensor(values, dtype=torch.long)
    feature_offsets = torch.tensor(offsets, dtype=torch.long)
    return feature_ids, feature_offsets, feature_values


def _build_index(
    feature_ids: torch.Tensor,
    feature_offsets: torch.Tensor,
    feature_values: torch.Tensor,
    device: str = "cpu",
    hash_k: int = 7,
    b_multiplier: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.st.bloom_index_build(
        feature_ids.to(device),
        feature_offsets.to(device),
        feature_values.to(device),
        b_multiplier,
        hash_k,
    )


def _parse_queries(
    expressions: list[str], hash_k: int = 7
) -> tuple[torch.Tensor, torch.Tensor]:
    silvertorch_ks = torch.ones(1, dtype=torch.long)
    _, tensors = torch.ops.st.parse_expression_query_batch(
        expressions, silvertorch_ks, hash_k, True, 5
    )
    return tensors[0], tensors[1]


def _search(
    bloom_index: torch.Tensor,
    bundle_b_offsets: torch.Tensor,
    plans_data: torch.Tensor,
    plans_offsets: torch.Tensor,
    device: str = "cpu",
    k: int = 3,
    hash_k: int = 7,
    return_bool_mask: bool = True,
) -> torch.Tensor:
    return torch.ops.st.bloom_index_search_batch(
        bloom_index.to(device),
        bundle_b_offsets.to(device),
        plans_data.to(device),
        plans_offsets.to(device),
        k,
        hash_k,
        return_bool_mask,
    )


def _build_and_search(
    num_docs: int,
    num_features: int,
    expression: str,
    device: str = "cpu",
    k: int = 3,
    hash_k: int = 7,
    return_bool_mask: bool = True,
) -> torch.Tensor:
    """Full pipeline: build index -> parse expression -> search, all on one device."""
    feature_ids, feature_offsets, feature_values = _make_features(
        num_docs, num_features
    )
    bloom_index, bundle_b_offsets = _build_index(
        feature_ids, feature_offsets, feature_values, device, hash_k
    )
    plans_data, plans_offsets = _parse_queries([expression], hash_k)
    return _search(
        bloom_index,
        bundle_b_offsets,
        plans_data,
        plans_offsets,
        device,
        k,
        hash_k,
        return_bool_mask,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestBloomIndexSearch(unittest.TestCase):
    """Each test runs on CPU and GPU, then asserts identical results."""

    def _run_on_both(
        self,
        num_docs: int,
        num_features: int,
        expressions: list[str],
        k: int = 3,
        hash_k: int = 7,
        return_bool_mask: bool = True,
    ) -> torch.Tensor:
        """Run the full build-parse-search pipeline on CPU (and GPU if available).
        Asserts that shapes, dtypes, and values match across devices.
        Returns the CPU result."""
        feature_ids, feature_offsets, feature_values = _make_features(
            num_docs, num_features
        )
        # Build index on CPU (used for both CPU search and as reference for GPU)
        bloom_cpu, offsets_cpu = _build_index(
            feature_ids, feature_offsets, feature_values, "cpu", hash_k
        )
        plans_data, plans_offsets = _parse_queries(expressions, hash_k)

        result_cpu = _search(
            bloom_cpu,
            offsets_cpu,
            plans_data,
            plans_offsets,
            "cpu",
            k,
            hash_k,
            return_bool_mask,
        )

        if return_bool_mask:
            self.assertEqual(result_cpu.dtype, torch.bool, "[cpu] dtype")
        else:
            self.assertEqual(result_cpu.dtype, torch.long, "[cpu] dtype")
        self.assertEqual(result_cpu.size(0), len(expressions), "[cpu] batch dim")

        if HAS_CUDA:
            result_gpu = _search(
                bloom_cpu,
                offsets_cpu,
                plans_data,
                plans_offsets,
                "cuda",
                k,
                hash_k,
                return_bool_mask,
            )
            self.assertEqual(result_gpu.size(0), len(expressions), "[cuda] batch dim")
            torch.testing.assert_close(
                result_cpu,
                result_gpu.cpu(),
                msg=lambda m: f"CPU/GPU mismatch: {m}",
            )

        return result_cpu

    # ---- single query tests ----

    def test_single_query_bool(self) -> None:
        result = self._run_on_both(10, 2, ["0:0"], return_bool_mask=True)
        self.assertEqual(result.dim(), 2)

    def test_single_query_bitmask(self) -> None:
        result = self._run_on_both(10, 2, ["0:0"], return_bool_mask=False)
        self.assertEqual(result.dtype, torch.long)

    def test_and_query(self) -> None:
        self._run_on_both(10, 3, ["0:0 AND 1:1"])

    def test_or_query(self) -> None:
        self._run_on_both(10, 3, ["0:0 OR 1:1"])

    def test_not_query(self) -> None:
        self._run_on_both(10, 3, ["NOT 0:0"])

    # ---- batch query tests ----

    def test_batch_queries(self) -> None:
        result = self._run_on_both(10, 3, ["0:0", "1:1", "0:0 AND 1:1"])
        self.assertEqual(result.size(0), 3)

    # ---- generate_column_info tests ----

    def test_generate_column_info(self) -> None:
        offsets = torch.tensor([0, 100, 200], dtype=torch.long)
        lengths = torch.tensor([100, 50, 80], dtype=torch.long)

        column_counts_cpu, start_ids_cpu, first_offsets_cpu = (
            torch.ops.st.generate_column_info_for_clusters(offsets, lengths)
        )
        self.assertEqual(column_counts_cpu.dtype, torch.int32)
        self.assertEqual(start_ids_cpu.dtype, torch.int32)
        self.assertEqual(column_counts_cpu.numel(), 3)

        if HAS_CUDA:
            column_counts_gpu, start_ids_gpu, first_offsets_gpu = (
                torch.ops.st.generate_column_info_for_clusters(
                    offsets.cuda(), lengths.cuda()
                )
            )
            self.assertTrue(column_counts_gpu.is_cuda)
            torch.testing.assert_close(column_counts_cpu, column_counts_gpu.cpu())
            torch.testing.assert_close(start_ids_cpu, start_ids_gpu.cpu())
            torch.testing.assert_close(first_offsets_cpu, first_offsets_gpu.cpu())

    # ---- GPU-specific build + search test ----

    def test_build_on_gpu_search_on_gpu(self) -> None:
        """Build the index directly on GPU, then search on GPU."""
        if not HAS_CUDA:
            self.skipTest("CUDA not available")

        feature_ids, feature_offsets, feature_values = _make_features(10, 3)
        bloom_gpu, offsets_gpu = _build_index(
            feature_ids, feature_offsets, feature_values, "cuda"
        )
        plans_data, plans_offsets = _parse_queries(["0:0"])
        result = _search(bloom_gpu, offsets_gpu, plans_data, plans_offsets, "cuda")
        self.assertTrue(result.is_cuda)
        self.assertEqual(result.size(0), 1)

        # Cross-check: build on CPU, search on CPU, compare
        bloom_cpu, offsets_cpu = _build_index(
            feature_ids, feature_offsets, feature_values, "cpu"
        )
        result_cpu = _search(bloom_cpu, offsets_cpu, plans_data, plans_offsets, "cpu")
        torch.testing.assert_close(result_cpu, result.cpu())


# ---------------------------------------------------------------------------
# bloom_index_search_batch_return_partial_response tests
# ---------------------------------------------------------------------------


def _search_partial(
    bloom_index: torch.Tensor,
    bundle_b_offsets: torch.Tensor,
    plans_data: torch.Tensor,
    plans_offsets: torch.Tensor,
    selected_cluster_offsets: torch.Tensor,
    selected_cluster_lengths: torch.Tensor,
    device: str = "cpu",
    k: int = 3,
    hash_k: int = 7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.st.bloom_index_search_batch_return_partial_response(
        bloom_index.to(device),
        bundle_b_offsets.to(device),
        plans_data.to(device),
        plans_offsets.to(device),
        selected_cluster_offsets.to(device),
        selected_cluster_lengths.to(device),
        k,
        hash_k,
    )


class TestBloomIndexSearchReturnPartialResponse(unittest.TestCase):
    """Tests for bloom_index_search_batch_return_partial_response op."""

    def _build_test_data(
        self,
        num_docs: int = 256,
        num_features: int = 3,
        hash_k: int = 7,
        num_queries: int = 2,
        num_clusters: int = 2,
    ) -> dict:
        feature_ids, feature_offsets, feature_values = _make_features(
            num_docs, num_features
        )
        bloom_index, bundle_b_offsets = _build_index(
            feature_ids, feature_offsets, feature_values, "cpu", hash_k
        )
        plans_data, plans_offsets = _parse_queries(["0:0"] * num_queries, hash_k)
        docs_per_cluster = num_docs // num_clusters
        offsets = []
        lengths = []
        for _ in range(num_queries):
            row_offsets = []
            row_lengths = []
            for c in range(num_clusters):
                row_offsets.append(c * docs_per_cluster)
                row_lengths.append(docs_per_cluster)
            offsets.append(row_offsets)
            lengths.append(row_lengths)
        selected_cluster_offsets = torch.tensor(offsets, dtype=torch.long)
        selected_cluster_lengths = torch.tensor(lengths, dtype=torch.long)
        return {
            "bloom_index": bloom_index,
            "bundle_b_offsets": bundle_b_offsets,
            "plans_data": plans_data,
            "plans_offsets": plans_offsets,
            "selected_cluster_offsets": selected_cluster_offsets,
            "selected_cluster_lengths": selected_cluster_lengths,
            "hash_k": hash_k,
        }

    def test_cpu_basic(self) -> None:
        data = self._build_test_data()
        col_cumsum, offsets_in_col, col_mask = _search_partial(
            data["bloom_index"],
            data["bundle_b_offsets"],
            data["plans_data"],
            data["plans_offsets"],
            data["selected_cluster_offsets"],
            data["selected_cluster_lengths"],
            "cpu",
            hash_k=data["hash_k"],
        )
        self.assertEqual(col_cumsum.dtype, torch.int32)
        self.assertEqual(offsets_in_col.dtype, torch.int8)
        self.assertEqual(col_mask.dtype, torch.long)
        num_queries = data["selected_cluster_offsets"].size(0)
        num_clusters = data["selected_cluster_offsets"].size(1)
        self.assertEqual(col_cumsum.numel(), num_queries * num_clusters)
        self.assertEqual(offsets_in_col.numel(), num_queries * num_clusters)
        self.assertGreater(col_mask.numel(), 0)

    def test_cpu_gpu_match(self) -> None:
        if not HAS_CUDA:
            self.skipTest("CUDA not available")
        data = self._build_test_data()
        cpu_result = _search_partial(
            data["bloom_index"],
            data["bundle_b_offsets"],
            data["plans_data"],
            data["plans_offsets"],
            data["selected_cluster_offsets"],
            data["selected_cluster_lengths"],
            "cpu",
            hash_k=data["hash_k"],
        )
        gpu_result = _search_partial(
            data["bloom_index"],
            data["bundle_b_offsets"],
            data["plans_data"],
            data["plans_offsets"],
            data["selected_cluster_offsets"],
            data["selected_cluster_lengths"],
            "cuda",
            hash_k=data["hash_k"],
        )
        for i in range(3):
            torch.testing.assert_close(
                cpu_result[i],
                gpu_result[i].cpu(),
                msg=lambda m: f"CPU/GPU mismatch on output {i}: {m}",
            )

    def test_single_query_single_cluster(self) -> None:
        data = self._build_test_data(num_docs=128, num_queries=1, num_clusters=1)
        col_cumsum, offsets_in_col, col_mask = _search_partial(
            data["bloom_index"],
            data["bundle_b_offsets"],
            data["plans_data"],
            data["plans_offsets"],
            data["selected_cluster_offsets"],
            data["selected_cluster_lengths"],
            "cpu",
            hash_k=data["hash_k"],
        )
        self.assertEqual(col_cumsum.numel(), 1)
        self.assertEqual(offsets_in_col.numel(), 1)

    def test_multiple_queries(self) -> None:
        data = self._build_test_data(num_docs=256, num_queries=4, num_clusters=2)
        col_cumsum, offsets_in_col, col_mask = _search_partial(
            data["bloom_index"],
            data["bundle_b_offsets"],
            data["plans_data"],
            data["plans_offsets"],
            data["selected_cluster_offsets"],
            data["selected_cluster_lengths"],
            "cpu",
            hash_k=data["hash_k"],
        )
        self.assertEqual(col_cumsum.numel(), 4 * 2)
        self.assertEqual(offsets_in_col.numel(), 4 * 2)


# ---------------------------------------------------------------------------
# bloom_index_search_batch_return_partial_response_multiple tests
# ---------------------------------------------------------------------------


def _search_partial_multiple(
    list_bloom_index: list[torch.Tensor],
    list_bundle_b_offsets: list[torch.Tensor],
    plans_data: torch.Tensor,
    plans_offsets: torch.Tensor,
    list_selected_cluster_offsets: list[torch.Tensor],
    list_selected_cluster_lengths: list[torch.Tensor],
    device: str = "cpu",
    k: int = 3,
    hash_k: int = 7,
    fuse: bool = False,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    return torch.ops.st.bloom_index_search_batch_return_partial_response_multiple(
        [t.to(device) for t in list_bloom_index],
        [t.to(device) for t in list_bundle_b_offsets],
        plans_data.to(device),
        plans_offsets.to(device),
        [t.to(device) for t in list_selected_cluster_offsets],
        [t.to(device) for t in list_selected_cluster_lengths],
        k,
        hash_k,
        None,  # query_plan_index
        fuse,
    )


class TestBloomIndexSearchReturnPartialResponseMultiple(unittest.TestCase):
    """Tests for bloom_index_search_batch_return_partial_response_multiple op."""

    def _build_multi_test_data(
        self,
        docs: tuple[int, ...] = (256, 128),
        num_features: int = 3,
        hash_k: int = 7,
        num_queries: int = 2,
        num_clusters: int = 2,
    ) -> dict:
        list_bloom_index = []
        list_bundle_b_offsets = []
        list_selected_cluster_offsets = []
        list_selected_cluster_lengths = []
        for num_docs in docs:
            feature_ids, feature_offsets, feature_values = _make_features(
                num_docs, num_features
            )
            bloom_index, bundle_b_offsets = _build_index(
                feature_ids, feature_offsets, feature_values, "cpu", hash_k
            )
            list_bloom_index.append(bloom_index)
            list_bundle_b_offsets.append(bundle_b_offsets)
            docs_per_cluster = num_docs // num_clusters
            offsets = []
            lengths = []
            for _ in range(num_queries):
                offsets.append([c * docs_per_cluster for c in range(num_clusters)])
                lengths.append([docs_per_cluster for _ in range(num_clusters)])
            list_selected_cluster_offsets.append(
                torch.tensor(offsets, dtype=torch.long)
            )
            list_selected_cluster_lengths.append(
                torch.tensor(lengths, dtype=torch.long)
            )
        plans_data, plans_offsets = _parse_queries(["0:0"] * num_queries, hash_k)
        return {
            "list_bloom_index": list_bloom_index,
            "list_bundle_b_offsets": list_bundle_b_offsets,
            "plans_data": plans_data,
            "plans_offsets": plans_offsets,
            "list_selected_cluster_offsets": list_selected_cluster_offsets,
            "list_selected_cluster_lengths": list_selected_cluster_lengths,
            "hash_k": hash_k,
        }

    def test_cpu_basic(self) -> None:
        data = self._build_multi_test_data()
        num_chunks = len(data["list_bloom_index"])
        list_cc, list_fio, list_cmr = _search_partial_multiple(
            data["list_bloom_index"],
            data["list_bundle_b_offsets"],
            data["plans_data"],
            data["plans_offsets"],
            data["list_selected_cluster_offsets"],
            data["list_selected_cluster_lengths"],
            "cpu",
            hash_k=data["hash_k"],
        )
        self.assertEqual(len(list_cc), num_chunks)
        self.assertEqual(len(list_fio), num_chunks)
        self.assertEqual(len(list_cmr), num_chunks)
        for i in range(num_chunks):
            self.assertEqual(list_cc[i].dtype, torch.int32)
            self.assertEqual(list_fio[i].dtype, torch.int8)
            self.assertEqual(list_cmr[i].dtype, torch.long)
            num_queries = data["list_selected_cluster_offsets"][i].size(0)
            num_clusters = data["list_selected_cluster_offsets"][i].size(1)
            self.assertEqual(list_cc[i].numel(), num_queries * num_clusters)
            self.assertEqual(list_fio[i].numel(), num_queries * num_clusters)

    def test_matches_single_looped(self) -> None:
        # The multiple op must match the single-chunk op looped over chunks.
        data = self._build_multi_test_data(docs=(256, 128, 192))
        list_cc, list_fio, list_cmr = _search_partial_multiple(
            data["list_bloom_index"],
            data["list_bundle_b_offsets"],
            data["plans_data"],
            data["plans_offsets"],
            data["list_selected_cluster_offsets"],
            data["list_selected_cluster_lengths"],
            "cpu",
            hash_k=data["hash_k"],
        )
        for i in range(len(data["list_bloom_index"])):
            cc_single, fio_single, cmr_single = _search_partial(
                data["list_bloom_index"][i],
                data["list_bundle_b_offsets"][i],
                data["plans_data"],
                data["plans_offsets"],
                data["list_selected_cluster_offsets"][i],
                data["list_selected_cluster_lengths"][i],
                "cpu",
                hash_k=data["hash_k"],
            )
            self.assertTrue(torch.equal(cc_single, list_cc[i]))
            self.assertTrue(torch.equal(fio_single, list_fio[i]))
            self.assertTrue(torch.equal(cmr_single, list_cmr[i]))

    def test_cpu_gpu_match(self) -> None:
        if not HAS_CUDA:
            self.skipTest("CUDA not available")
        data = self._build_multi_test_data(docs=(256, 128, 192))
        cpu_result = _search_partial_multiple(
            data["list_bloom_index"],
            data["list_bundle_b_offsets"],
            data["plans_data"],
            data["plans_offsets"],
            data["list_selected_cluster_offsets"],
            data["list_selected_cluster_lengths"],
            "cpu",
            hash_k=data["hash_k"],
        )
        gpu_result = _search_partial_multiple(
            data["list_bloom_index"],
            data["list_bundle_b_offsets"],
            data["plans_data"],
            data["plans_offsets"],
            data["list_selected_cluster_offsets"],
            data["list_selected_cluster_lengths"],
            "cuda",
            hash_k=data["hash_k"],
        )
        for out_idx in range(3):
            for i in range(len(cpu_result[out_idx])):
                torch.testing.assert_close(
                    cpu_result[out_idx][i],
                    gpu_result[out_idx][i].cpu(),
                    msg=lambda m: f"CPU/GPU mismatch on output {out_idx} chunk {i}: {m}",
                )

    def test_fuse_matches_nofuse(self) -> None:
        if not HAS_CUDA:
            self.skipTest("CUDA not available")
        data = self._build_multi_test_data(docs=(256, 128, 192))
        nofuse = _search_partial_multiple(
            data["list_bloom_index"],
            data["list_bundle_b_offsets"],
            data["plans_data"],
            data["plans_offsets"],
            data["list_selected_cluster_offsets"],
            data["list_selected_cluster_lengths"],
            "cuda",
            hash_k=data["hash_k"],
            fuse=False,
        )
        fused = _search_partial_multiple(
            data["list_bloom_index"],
            data["list_bundle_b_offsets"],
            data["plans_data"],
            data["plans_offsets"],
            data["list_selected_cluster_offsets"],
            data["list_selected_cluster_lengths"],
            "cuda",
            hash_k=data["hash_k"],
            fuse=True,
        )
        for out_idx in range(3):
            for i in range(len(nofuse[out_idx])):
                torch.testing.assert_close(
                    fused[out_idx][i].cpu(),
                    nofuse[out_idx][i].cpu(),
                    msg=lambda m: f"fuse/no-fuse mismatch on output {out_idx} chunk {i}: {m}",
                )


# ---------------------------------------------------------------------------
# Fresh region: unified [N + C] doc space searched with paired [main | fresh]
# clusters. Main cluster c is paired with fresh sub-bucket c + K.
# ---------------------------------------------------------------------------


def _encode_docs(doc_values: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """One value per feature per doc; doc_values[d][f] is the value."""
    values = [v for doc in doc_values for v in doc]
    return (
        torch.arange(len(values) + 1, dtype=torch.long),
        torch.tensor(values, dtype=torch.long),
    )


def _expected_column_info(
    offsets: list[int], lengths: list[int]
) -> tuple[list[int], list[int], list[int]]:
    counts, starts, firsts = [], [], []
    for offset, length in zip(offsets, lengths):
        first = offset % 64
        counts.append((length + first + 63) // 64 if length > 0 else 0)
        starts.append(offset // 64)
        firsts.append(first)
    return counts, starts, firsts


def _decode_partial_response(
    column_counts_cumsum: torch.Tensor,
    first_item_offsets: torch.Tensor,
    column_masks: torch.Tensor,
    lengths: list[int],
) -> list[list[bool]]:
    """Per selected cluster, the match bit of each of its docs."""
    cumsum = column_counts_cumsum.tolist()
    firsts = first_item_offsets.tolist()
    words = column_masks.tolist()
    result = []
    start_column = 0
    for j, length in enumerate(lengths):
        positions = [firsts[j] + i for i in range(length)]
        result.append(
            [
                bool((words[start_column + p // 64] >> (63 - p % 64)) & 1)
                for p in positions
            ]
        )
        start_column = cumsum[j]
    return result


class TestBloomFreshRegionSearch(unittest.TestCase):
    """Partial-response search over a bloom index whose fresh region was
    rewritten in place, probed with paired [main | fresh] clusters."""

    NUM_FEATURES = 2
    HASH_K = 7
    K = 3
    MAIN_COUNT = 2100
    CAPACITY = 300
    MAIN_CLUSTER_OFFSETS = [0, 700, 1500]
    PROBES = [[0, 2], [1, 0], [2, 1], [2, 0]]
    FRESH_VALUE_BASE = 1_000_000

    def setUp(self) -> None:
        self.feature_ids = torch.arange(self.NUM_FEATURES, dtype=torch.int32)
        self.main_docs = [
            [d * 100 + f for f in range(self.NUM_FEATURES)]
            for d in range(self.MAIN_COUNT)
        ]
        self.devices = ["cpu"] + (["cuda"] if HAS_CUDA else [])

    def _build(self, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        offsets, values = _encode_docs(self.main_docs)
        return torch.ops.st.bloom_index_build(
            self.feature_ids.to(device),
            offsets.to(device),
            values.to(device),
            2.0,
            self.HASH_K,
            False,
            self.CAPACITY,
        )

    def _fresh_update(
        self,
        bloom_index: torch.Tensor,
        b_offsets: torch.Tensor,
        fresh_cluster_ids: list[int],
        value_base: int,
    ) -> tuple[list[int], list[int], list[int]]:
        """Writes fresh docs grouped by sub-bucket (input order kept within a
        sub-bucket) and returns (dest_rows, cluster_offsets[2K],
        cluster_lengths[2K])."""
        fresh_docs = [
            [value_base + i * 100 + f for f in range(self.NUM_FEATURES)]
            for i in range(len(fresh_cluster_ids))
        ]
        order = sorted(
            range(len(fresh_cluster_ids)), key=lambda i: fresh_cluster_ids[i]
        )
        dest_rows = [0] * len(order)
        for position, i in enumerate(order):
            dest_rows[i] = self.MAIN_COUNT + position
        fresh_lengths = [fresh_cluster_ids.count(c) for c in range(self.K)]
        fresh_offsets = [
            self.MAIN_COUNT + sum(fresh_lengths[:c]) for c in range(self.K)
        ]
        main_ends = self.MAIN_CLUSTER_OFFSETS[1:] + [self.MAIN_COUNT]
        main_lengths = [e - o for o, e in zip(self.MAIN_CLUSTER_OFFSETS, main_ends)]
        device = bloom_index.device
        offsets, values = _encode_docs(fresh_docs)
        torch.ops.st.bloom_index_fresh_region_update(
            bloom_index,
            b_offsets,
            self.feature_ids.to(device),
            offsets.to(device),
            values.to(device),
            self.MAIN_COUNT,
            self.CAPACITY,
            self.HASH_K,
            torch.tensor(dest_rows, dtype=torch.long, device=device),
        )
        return (
            dest_rows,
            self.MAIN_CLUSTER_OFFSETS + fresh_offsets,
            main_lengths + fresh_lengths,
        )

    def _paired_selection(
        self, cluster_offsets: list[int], cluster_lengths: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        selected = [
            [x for c in probe for x in (c, c + self.K)] for probe in self.PROBES
        ]
        return (
            torch.tensor([[cluster_offsets[c] for c in row] for row in selected]),
            torch.tensor([[cluster_lengths[c] for c in row] for row in selected]),
        )

    def test_generate_column_info_paired_clusters(self) -> None:
        # Fresh sub-buckets start at N = 150 (not 64-aligned); empty ones have
        # length 0, including one at offset N.
        offsets = torch.tensor([[0, 150, 40, 150], [90, 170, 40, 150]])
        lengths = torch.tensor([[40, 0, 50, 20], [60, 0, 50, 20]])
        expected = _expected_column_info(
            offsets.flatten().tolist(), lengths.flatten().tolist()
        )
        for device in self.devices:
            with self.subTest(device=device):
                result = torch.ops.st.generate_column_info_for_clusters(
                    offsets.to(device), lengths.to(device)
                )
                for got, want in zip(result, expected):
                    self.assertEqual(got.cpu().tolist(), want)

    def test_paired_probing_matches_full_search(self) -> None:
        base = self.FRESH_VALUE_BASE
        plans_data, plans_offsets = _parse_queries(
            [
                f"0:{base}",
                f"1:{5 * 100 + 1}",
                f"0:{base + 300} OR 0:{1500 * 100}",
                f"NOT 1:{base + 200 + 1}",
            ],
            self.HASH_K,
        )
        # Sub-bucket 1 stays empty.
        fresh_cluster_ids = [2, 0, 2, 0, 2]
        results = []
        for device in self.devices:
            with self.subTest(device=device):
                bloom_index, b_offsets = self._build(device)
                main_before = _search(
                    bloom_index, b_offsets, plans_data, plans_offsets, device
                )[:, : self.MAIN_COUNT].cpu()
                dest_rows, cluster_offsets, cluster_lengths = self._fresh_update(
                    bloom_index, b_offsets, fresh_cluster_ids, base
                )
                full = _search(
                    bloom_index, b_offsets, plans_data, plans_offsets, device
                ).cpu()
                torch.testing.assert_close(full[:, : self.MAIN_COUNT], main_before)
                self.assertTrue(full[0, dest_rows[0]].item())
                # Region rows no fresh doc was written to have no bits.
                self.assertFalse(
                    full[0, self.MAIN_COUNT + len(fresh_cluster_ids) :].any().item()
                )

                sel_offsets, sel_lengths = self._paired_selection(
                    cluster_offsets, cluster_lengths
                )
                response = _search_partial(
                    bloom_index,
                    b_offsets,
                    plans_data,
                    plans_offsets,
                    sel_offsets,
                    sel_lengths,
                    device,
                    hash_k=self.HASH_K,
                )
                response = tuple(t.cpu() for t in response)
                flat_offsets = sel_offsets.flatten().tolist()
                flat_lengths = sel_lengths.flatten().tolist()
                counts, _, firsts = _expected_column_info(flat_offsets, flat_lengths)
                self.assertEqual(
                    response[0].tolist(), torch.tensor(counts).cumsum(0).tolist()
                )
                self.assertEqual(response[1].tolist(), firsts)
                decoded = _decode_partial_response(
                    response[0], response[1], response[2], flat_lengths
                )
                for j, (offset, length) in enumerate(zip(flat_offsets, flat_lengths)):
                    q = j // sel_offsets.size(1)
                    self.assertEqual(
                        decoded[j], full[q, offset : offset + length].tolist()
                    )
                results.append(response)
        for other in results[1:]:
            for a, b in zip(results[0], other):
                torch.testing.assert_close(a, b)

    def test_paired_probing_multiple_chunks(self) -> None:
        plans_data, plans_offsets = _parse_queries(
            ["0:1000000", "1:2000101", "0:0", "NOT 0:100"], self.HASH_K
        )
        chunk_fresh = [([0, 1, 1, 0], 1_000_000), ([2, 2, 1], 2_000_000)]
        outputs = {}
        for device in self.devices:
            chunks = []
            for fresh_cluster_ids, value_base in chunk_fresh:
                bloom_index, b_offsets = self._build(device)
                _, cluster_offsets, cluster_lengths = self._fresh_update(
                    bloom_index, b_offsets, fresh_cluster_ids, value_base
                )
                chunks.append(
                    (bloom_index, b_offsets)
                    + self._paired_selection(cluster_offsets, cluster_lengths)
                )
            indices, b_offsets_list, sel_offsets_list, sel_lengths_list = map(
                list, zip(*chunks)
            )
            for fuse in [False, True] if device == "cuda" else [False]:
                multiple = _search_partial_multiple(
                    indices,
                    b_offsets_list,
                    plans_data,
                    plans_offsets,
                    sel_offsets_list,
                    sel_lengths_list,
                    device,
                    hash_k=self.HASH_K,
                    fuse=fuse,
                )
                outputs[(device, fuse)] = [[t.cpu() for t in out] for out in multiple]
            for i, chunk in enumerate(chunks):
                single = _search_partial(
                    chunk[0],
                    chunk[1],
                    plans_data,
                    plans_offsets,
                    chunk[2],
                    chunk[3],
                    device,
                    hash_k=self.HASH_K,
                )
                for out_idx in range(3):
                    torch.testing.assert_close(
                        outputs[(device, False)][out_idx][i], single[out_idx].cpu()
                    )
        reference = outputs[("cpu", False)]
        for out in outputs.values():
            for out_idx in range(3):
                for a, b in zip(reference[out_idx], out[out_idx]):
                    torch.testing.assert_close(a, b)
