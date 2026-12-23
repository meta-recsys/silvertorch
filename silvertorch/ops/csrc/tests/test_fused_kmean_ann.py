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

"""Tests for fused_kmean_ann and knn_expand_cluster_offset_batch ops.

Each test computes expected results independently, then verifies both the
CPU and GPU implementations produce matching outputs.
"""

import unittest

import silvertorch.ops._load_ops  # noqa: F401
import torch

# @oss-disable[end= ]: torch.ops.load_library("//silvertorch/oss/ops/csrc:fused_kmean_ann")
# @oss-disable[end= ]: torch.ops.load_library("//silvertorch/oss/ops/csrc:fused_kmean_ann_gpu")

HAS_CUDA = torch.cuda.is_available()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_valid(
    scores: torch.Tensor, indices: torch.Tensor, invalid_index: int = -1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract non-padding entries per row, sort by doc index, flatten."""
    all_scores = []
    all_indices = []
    for b in range(indices.size(0)):
        mask = indices[b] != invalid_index
        row_idx = indices[b][mask]
        row_sc = scores[b][mask]
        order = row_idx.argsort()
        all_indices.append(row_idx[order])
        all_scores.append(row_sc[order])
    return torch.cat(all_scores), torch.cat(all_indices)


def _compute_expected_scores(
    cluster_offsets: torch.Tensor,
    cluster_ids: torch.Tensor,
    cluster_length: torch.Tensor,
    embeddings: torch.Tensor,
    queries: torch.Tensor,
    divisor_for_int8: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation: compute dot-product scores on CPU.

    Returns flattened (scores, doc_indices) sorted by doc index, with no
    padding -- only valid entries.
    """
    is_int8 = embeddings.dtype == torch.int8
    batch_size = cluster_ids.size(0)
    n_probes = cluster_ids.size(1)

    all_scores = []
    all_indices = []
    for b in range(batch_size):
        row_scores = []
        row_indices = []
        for p in range(n_probes):
            cid = int(cluster_ids[b, p].item())
            clen = int(cluster_length[b, p].item())
            doc_start = int(cluster_offsets[cid].item())
            for i in range(clen):
                doc_idx = doc_start + i
                if is_int8:
                    e = embeddings[doc_idx].to(torch.int32)
                    q = queries[b].to(torch.int32)
                    raw = (e * q).sum().item()
                    if divisor_for_int8 != -1:
                        row_scores.append(float(raw) / float(divisor_for_int8))
                    else:
                        row_scores.append(raw)
                else:
                    e = embeddings[doc_idx].to(torch.float64)
                    q = queries[b].to(torch.float64)
                    row_scores.append((e * q).sum().item())
                row_indices.append(doc_idx)
        order = sorted(range(len(row_indices)), key=lambda k: row_indices[k])
        all_scores.extend([row_scores[k] for k in order])
        all_indices.extend([row_indices[k] for k in order])

    if is_int8:
        if divisor_for_int8 != -1:
            score_t = torch.tensor(all_scores, dtype=torch.float16)
        else:
            score_t = torch.tensor(all_scores, dtype=torch.int32)
    elif embeddings.dtype == torch.float16:
        score_t = torch.tensor(all_scores, dtype=torch.float16)
    elif embeddings.dtype == torch.bfloat16:
        score_t = torch.tensor(all_scores, dtype=torch.bfloat16)
    else:
        score_t = torch.tensor(all_scores, dtype=torch.float32)

    idx_t = torch.tensor(all_indices, dtype=torch.int32)
    return score_t, idx_t


def _run_on_device(
    device: str,
    cluster_offsets: torch.Tensor,
    cluster_ids: torch.Tensor,
    cluster_length: torch.Tensor,
    embeddings: torch.Tensor,
    queries: torch.Tensor,
    max_size: int,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.st.fused_kmean_ann(
        cluster_offsets.to(device),
        cluster_ids.to(device),
        cluster_length.to(device),
        embeddings.to(device),
        queries.to(device),
        max_size,
        **kwargs,
    )


def _make_all_pass_partial_masks(
    cluster_offsets: torch.Tensor,
    cluster_ids: torch.Tensor,
    cluster_length: torch.Tensor,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate all-pass partial masks (all bits set) for testing."""
    batch_size = cluster_ids.size(0)
    num_probes = cluster_ids.size(1)

    cumsum_list = []
    offset_list = []
    mask_list = []
    col_acc = 0
    for b in range(batch_size):
        for p in range(num_probes):
            cid = int(cluster_ids[b, p].item())
            clen = int(cluster_length[b, p].item())
            doc_start = int(cluster_offsets[cid].item())
            offset_in_col = doc_start % 64
            num_cols = (clen + offset_in_col + 63) // 64 if clen > 0 else 0
            col_acc += num_cols
            cumsum_list.append(col_acc)
            offset_list.append(offset_in_col)
            for _ in range(num_cols):
                mask_list.append(-1)

    col_cumsum = torch.tensor(cumsum_list, dtype=torch.int32, device=device)
    first_offsets = torch.tensor(offset_list, dtype=torch.int8, device=device)
    col_masks = torch.tensor(mask_list, dtype=torch.long, device=device)
    return col_cumsum, first_offsets, col_masks


# ---------------------------------------------------------------------------
# Registration tests
# ---------------------------------------------------------------------------


class TestOpsRegistered(unittest.TestCase):
    def test_fused_kmean_ann_registered(self) -> None:
        self.assertTrue(hasattr(torch.ops.st, "fused_kmean_ann"))


# ---------------------------------------------------------------------------
# fused_kmean_ann tests
# ---------------------------------------------------------------------------


class TestFusedKmeanAnn(unittest.TestCase):
    """Each test verifies CPU and GPU against independently computed expected
    results, ensuring both implementations are correct and agree."""

    def _verify_on_device(
        self,
        device: str,
        cluster_offsets: torch.Tensor,
        cluster_ids: torch.Tensor,
        cluster_length: torch.Tensor,
        embeddings: torch.Tensor,
        queries: torch.Tensor,
        max_size: int,
        expected_scores: torch.Tensor,
        expected_indices: torch.Tensor,
        atol: float,
        rtol: float,
        **kwargs,
    ) -> None:
        scores, indices = _run_on_device(
            device,
            cluster_offsets,
            cluster_ids,
            cluster_length,
            embeddings,
            queries,
            max_size,
            **kwargs,
        )
        scores = scores.cpu()
        indices = indices.cpu()

        invalid = kwargs.get("invalid_index_value", -1)
        sc, idx = _extract_valid(scores, indices, invalid)
        self.assertEqual(
            idx.numel(),
            expected_indices.numel(),
            f"[{device}] valid count mismatch: got {idx.numel()}, "
            f"expected {expected_indices.numel()}",
        )
        torch.testing.assert_close(
            idx, expected_indices, msg=lambda m: f"[{device}] indices: {m}"
        )
        torch.testing.assert_close(
            sc,
            expected_scores,
            atol=atol,
            rtol=rtol,
            msg=lambda m: f"[{device}] scores: {m}",
        )

    def _run_cpu_and_gpu(
        self,
        cluster_offsets: torch.Tensor,
        cluster_ids: torch.Tensor,
        cluster_length: torch.Tensor,
        embeddings: torch.Tensor,
        queries: torch.Tensor,
        max_size: int,
        expected_scores: torch.Tensor,
        expected_indices: torch.Tensor,
        atol: float = 1e-4,
        rtol: float = 1e-4,
        **kwargs,
    ) -> None:
        self._verify_on_device(
            "cpu",
            cluster_offsets,
            cluster_ids,
            cluster_length,
            embeddings,
            queries,
            max_size,
            expected_scores,
            expected_indices,
            atol,
            rtol,
            **kwargs,
        )
        if HAS_CUDA:
            self._verify_on_device(
                "cuda",
                cluster_offsets,
                cluster_ids,
                cluster_length,
                embeddings,
                queries,
                max_size,
                expected_scores,
                expected_indices,
                atol,
                rtol,
                **kwargs,
            )

    def _run_random(
        self,
        n_clusters: int,
        cluster_size: int,
        dim: int,
        batch_size: int,
        n_probes: int,
        embedding_dtype: torch.dtype = torch.float32,
        atol: float = 1e-4,
        rtol: float = 1e-4,
        **kwargs,
    ) -> None:
        """Generate random data, compute expected, then verify CPU + GPU."""
        total_docs = n_clusters * cluster_size
        cluster_offsets = torch.arange(
            0, total_docs + 1, cluster_size, dtype=torch.long
        )
        if embedding_dtype == torch.int8:
            embeddings = torch.randint(-128, 127, (total_docs, dim), dtype=torch.int8)
            queries = torch.randint(-128, 127, (batch_size, dim), dtype=torch.int8)
        else:
            embeddings = torch.randn(total_docs, dim, dtype=embedding_dtype)
            queries = torch.randn(batch_size, dim, dtype=embedding_dtype)
        cluster_ids = torch.randint(0, n_clusters, (batch_size, n_probes)).long()
        cluster_length = torch.full(
            (batch_size, n_probes), cluster_size, dtype=torch.long
        )
        max_size = n_probes * cluster_size

        divisor = kwargs.get("divisor_for_int8", -1)
        expected_scores, expected_indices = _compute_expected_scores(
            cluster_offsets, cluster_ids, cluster_length, embeddings, queries, divisor
        )

        self._run_cpu_and_gpu(
            cluster_offsets,
            cluster_ids,
            cluster_length,
            embeddings,
            queries,
            max_size,
            expected_scores,
            expected_indices,
            atol,
            rtol,
            **kwargs,
        )

    # ---- deterministic correctness tests ----

    def test_correctness_float32_manual(self) -> None:
        """Hand-crafted data with known dot products."""
        cluster_offsets = torch.tensor([0, 3, 6], dtype=torch.long)
        embeddings = torch.randn(6, 16, dtype=torch.float32)
        queries = torch.randn(1, 16, dtype=torch.float32)
        cluster_ids = torch.tensor([[0, 1]], dtype=torch.long)
        cluster_length = torch.tensor([[3, 3]], dtype=torch.long)

        expected_scores, expected_indices = _compute_expected_scores(
            cluster_offsets, cluster_ids, cluster_length, embeddings, queries
        )

        self._run_cpu_and_gpu(
            cluster_offsets,
            cluster_ids,
            cluster_length,
            embeddings,
            queries,
            6,
            expected_scores,
            expected_indices,
            atol=1e-5,
            rtol=1e-5,
        )

    def test_correctness_int8_with_divisor(self) -> None:
        # Use dim=16 (minimum GPU-supported dim). Pad values with zeros.
        cluster_offsets = torch.tensor([0, 2], dtype=torch.long)
        emb = torch.zeros(2, 16, dtype=torch.int8)
        emb[0, :4] = torch.tensor([1, 2, 3, 4], dtype=torch.int8)
        emb[1, :4] = torch.tensor([-1, -2, -3, -4], dtype=torch.int8)
        qry = torch.zeros(1, 16, dtype=torch.int8)
        qry[0, :4] = torch.tensor([10, 20, 30, 40], dtype=torch.int8)
        cluster_ids = torch.tensor([[0]], dtype=torch.long)
        cluster_length = torch.tensor([[2]], dtype=torch.long)

        # doc0: 1*10+2*20+3*30+4*40+0*..=300 -> 300/100=3.0
        # doc1: -300/100=-3.0
        expected_scores = torch.tensor([3.0, -3.0], dtype=torch.float16)
        expected_indices = torch.tensor([0, 1], dtype=torch.int32)

        self._run_cpu_and_gpu(
            cluster_offsets,
            cluster_ids,
            cluster_length,
            emb,
            qry,
            2,
            expected_scores,
            expected_indices,
            atol=0.01,
            rtol=0.01,
            divisor_for_int8=100,
        )

    def test_correctness_int8_no_divisor(self) -> None:
        cluster_offsets = torch.tensor([0, 2], dtype=torch.long)
        emb = torch.zeros(2, 16, dtype=torch.int8)
        emb[0, :2] = torch.tensor([1, 2], dtype=torch.int8)
        emb[1, :2] = torch.tensor([3, 4], dtype=torch.int8)
        qry = torch.zeros(1, 16, dtype=torch.int8)
        qry[0, :2] = torch.tensor([5, 6], dtype=torch.int8)
        cluster_ids = torch.tensor([[0]], dtype=torch.long)
        cluster_length = torch.tensor([[2]], dtype=torch.long)

        # doc0: 1*5+2*6=17, doc1: 3*5+4*6=39
        expected_scores = torch.tensor([17, 39], dtype=torch.int32)
        expected_indices = torch.tensor([0, 1], dtype=torch.int32)

        self._run_cpu_and_gpu(
            cluster_offsets,
            cluster_ids,
            cluster_length,
            emb,
            qry,
            2,
            expected_scores,
            expected_indices,
            atol=0,
            rtol=0,
            divisor_for_int8=-1,
        )

    def test_indices_are_global_doc_ids(self) -> None:
        cluster_offsets = torch.tensor([0, 3, 7], dtype=torch.long)
        embeddings = torch.randn(7, 16, dtype=torch.float32)
        queries = torch.randn(1, 16, dtype=torch.float32)
        cluster_ids = torch.tensor([[1]], dtype=torch.long)
        cluster_length = torch.tensor([[4]], dtype=torch.long)

        expected_scores, expected_indices = _compute_expected_scores(
            cluster_offsets, cluster_ids, cluster_length, embeddings, queries
        )
        torch.testing.assert_close(
            expected_indices, torch.tensor([3, 4, 5, 6], dtype=torch.int32)
        )

        self._run_cpu_and_gpu(
            cluster_offsets,
            cluster_ids,
            cluster_length,
            embeddings,
            queries,
            4,
            expected_scores,
            expected_indices,
        )

    def test_multi_probe_ordering(self) -> None:
        cluster_offsets = torch.tensor([0, 2, 5], dtype=torch.long)
        embeddings = torch.randn(5, 16, dtype=torch.float32)
        queries = torch.randn(1, 16, dtype=torch.float32)
        cluster_ids = torch.tensor([[0, 1]], dtype=torch.long)
        cluster_length = torch.tensor([[2, 3]], dtype=torch.long)

        expected_scores, expected_indices = _compute_expected_scores(
            cluster_offsets, cluster_ids, cluster_length, embeddings, queries
        )

        self._run_cpu_and_gpu(
            cluster_offsets,
            cluster_ids,
            cluster_length,
            embeddings,
            queries,
            5,
            expected_scores,
            expected_indices,
        )

    def test_padding_values(self) -> None:
        """Padding positions: scores=-FLT_MAX, indices=invalid_index_value."""
        cluster_offsets = torch.tensor([0, 2], dtype=torch.long)
        embeddings = torch.randn(2, 16, dtype=torch.float32)
        queries = torch.randn(1, 16, dtype=torch.float32)
        cluster_ids = torch.tensor([[0]], dtype=torch.long)
        cluster_length = torch.tensor([[2]], dtype=torch.long)

        for device in ["cpu", "cuda"] if HAS_CUDA else ["cpu"]:
            scores, indices = _run_on_device(
                device,
                cluster_offsets,
                cluster_ids,
                cluster_length,
                embeddings,
                queries,
                32,
                invalid_index_value=-99,
            )
            scores = scores.cpu()
            indices = indices.cpu()
            self.assertGreater(scores[0, 0].item(), -1e30)
            self.assertGreater(scores[0, 1].item(), -1e30)
            for c in range(2, scores.size(1)):
                self.assertEqual(indices[0, c].item(), -99, f"[{device}] col {c}")

    # ---- randomized float32 tests ----

    def test_float32_single_cluster(self) -> None:
        self._run_random(
            n_clusters=1, cluster_size=32, dim=64, batch_size=1, n_probes=1
        )

    def test_float32_multi_probe(self) -> None:
        self._run_random(
            n_clusters=5, cluster_size=32, dim=64, batch_size=2, n_probes=3
        )

    def test_float32_small_cluster(self) -> None:
        self._run_random(
            n_clusters=3, cluster_size=10, dim=32, batch_size=2, n_probes=2
        )

    def test_float32_large_cluster(self) -> None:
        self._run_random(
            n_clusters=4, cluster_size=100, dim=64, batch_size=2, n_probes=2
        )

    def test_float32_dim_128(self) -> None:
        self._run_random(
            n_clusters=3, cluster_size=32, dim=128, batch_size=2, n_probes=2
        )

    def test_float32_dim_256(self) -> None:
        self._run_random(
            n_clusters=3, cluster_size=32, dim=256, batch_size=1, n_probes=2
        )

    def test_float32_cluster_size_1(self) -> None:
        self._run_random(n_clusters=4, cluster_size=1, dim=32, batch_size=2, n_probes=3)

    def test_float32_cluster_size_31(self) -> None:
        self._run_random(
            n_clusters=3, cluster_size=31, dim=32, batch_size=1, n_probes=2
        )

    def test_float32_cluster_size_33(self) -> None:
        self._run_random(
            n_clusters=3, cluster_size=33, dim=32, batch_size=1, n_probes=2
        )

    def test_float32_batch_4(self) -> None:
        self._run_random(
            n_clusters=5, cluster_size=50, dim=64, batch_size=4, n_probes=3
        )

    # ---- float16 tests ----

    def test_half_basic(self) -> None:
        self._run_random(
            n_clusters=3,
            cluster_size=32,
            dim=64,
            batch_size=2,
            n_probes=2,
            embedding_dtype=torch.float16,
            atol=0.05,
            rtol=0.05,
        )

    def test_half_large_cluster(self) -> None:
        self._run_random(
            n_clusters=4,
            cluster_size=100,
            dim=64,
            batch_size=2,
            n_probes=2,
            embedding_dtype=torch.float16,
            atol=0.1,
            rtol=0.1,
        )

    # ---- int8 tests ----

    def test_int8_with_divisor_random(self) -> None:
        self._run_random(
            n_clusters=3,
            cluster_size=32,
            dim=64,
            batch_size=2,
            n_probes=2,
            embedding_dtype=torch.int8,
            divisor_for_int8=127,
            atol=0.02,
            rtol=0.02,
        )

    def test_int8_no_divisor_random(self) -> None:
        self._run_random(
            n_clusters=3,
            cluster_size=32,
            dim=64,
            batch_size=1,
            n_probes=2,
            embedding_dtype=torch.int8,
            divisor_for_int8=-1,
            atol=0,
            rtol=0,
        )

    def test_int8_small_cluster(self) -> None:
        self._run_random(
            n_clusters=5,
            cluster_size=10,
            dim=32,
            batch_size=2,
            n_probes=3,
            embedding_dtype=torch.int8,
            divisor_for_int8=64,
            atol=0.02,
            rtol=0.02,
        )

    # ---- dtype output tests ----

    def test_dtype_float32(self) -> None:
        scores, _ = _run_on_device("cpu", *self._quick_data(torch.float32), 8)
        self.assertEqual(scores.dtype, torch.float32)

    def test_dtype_float16(self) -> None:
        scores, _ = _run_on_device("cpu", *self._quick_data(torch.float16), 8)
        self.assertEqual(scores.dtype, torch.float16)

    def test_dtype_int8_no_divisor(self) -> None:
        scores, _ = _run_on_device(
            "cpu", *self._quick_data(torch.int8), 8, divisor_for_int8=-1
        )
        self.assertEqual(scores.dtype, torch.int32)

    def test_dtype_int8_with_divisor(self) -> None:
        scores, _ = _run_on_device(
            "cpu", *self._quick_data(torch.int8), 8, divisor_for_int8=127
        )
        self.assertEqual(scores.dtype, torch.float16)

    def _quick_data(
        self, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cluster_offsets = torch.tensor([0, 4, 8], dtype=torch.long)
        cluster_ids = torch.tensor([[0, 1]], dtype=torch.long)
        cluster_length = torch.tensor([[4, 4]], dtype=torch.long)
        if dtype == torch.int8:
            embeddings = torch.randint(-128, 127, (8, 16), dtype=torch.int8)
            queries = torch.randint(-128, 127, (1, 16), dtype=torch.int8)
        else:
            embeddings = torch.randn(8, 16, dtype=dtype)
            queries = torch.randn(1, 16, dtype=dtype)
        return cluster_offsets, cluster_ids, cluster_length, embeddings, queries


# ---------------------------------------------------------------------------
# fused_kmean_ann_with_partial_masks tests
# ---------------------------------------------------------------------------


class TestFusedKmeanAnnWithPartialMasks(unittest.TestCase):
    """Tests for fused_kmean_ann_with_partial_masks op."""

    def test_registered(self) -> None:
        self.assertTrue(hasattr(torch.ops.st, "fused_kmean_ann_with_partial_masks"))
        self.assertTrue(
            hasattr(torch.ops.st, "fused_kmean_ann_with_partial_masks_multiple")
        )

    def _make_partial_masks(
        self,
        cluster_offsets: torch.Tensor,
        cluster_ids: torch.Tensor,
        cluster_length: torch.Tensor,
        device: str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _make_all_pass_partial_masks(
            cluster_offsets, cluster_ids, cluster_length, device
        )

    def _run_multiple(
        self,
        device: str,
        queries: torch.Tensor,
        list_cluster_offsets: list[torch.Tensor],
        list_cluster_ids: list[torch.Tensor],
        list_cluster_lengths: list[torch.Tensor],
        list_embeddings: list[torch.Tensor],
        list_max_sizes: list[int],
        list_col_cumsum: list[torch.Tensor],
        list_first_offsets: list[torch.Tensor],
        list_col_masks: list[torch.Tensor],
        fuse: bool = False,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        return torch.ops.st.fused_kmean_ann_with_partial_masks_multiple(
            queries.to(device),
            [t.to(device) for t in list_cluster_offsets],
            [t.to(device) for t in list_cluster_ids],
            [t.to(device) for t in list_cluster_lengths],
            [t.to(device) for t in list_embeddings],
            list_max_sizes,
            [t.to(device) for t in list_col_cumsum],
            [t.to(device) for t in list_first_offsets],
            [t.to(device) for t in list_col_masks],
            -1,
            -1,
            None,
            None,
            fuse,
        )

    def _verify_results(
        self,
        indices: torch.Tensor,
        scores: torch.Tensor,
        expected_indices: torch.Tensor,
        expected_scores: torch.Tensor,
    ) -> None:
        sorted_indices, sort_order = indices.sort(dim=1, descending=True)
        sorted_scores = torch.gather(scores, 1, sort_order)
        sorted_expected_indices, expected_sort_order = expected_indices.sort(
            dim=1, descending=True
        )
        sorted_expected_scores = torch.gather(expected_scores, 1, expected_sort_order)
        torch.testing.assert_close(
            sorted_indices, sorted_expected_indices.to(torch.int32)
        )
        torch.testing.assert_close(
            sorted_scores,
            sorted_expected_scores,
            atol=0.005,
            rtol=0.01,
        )

    def _build_multiple_case(
        self,
        dim: int,
        batch_size: int,
        cluster_lengths_per_index: list[list[int]],
        dtype: torch.dtype = torch.float32,
    ) -> tuple[
        torch.Tensor,
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[int],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
    ]:
        if dtype == torch.int8:
            queries = torch.randint(-16, 16, (batch_size, dim), dtype=dtype)
        else:
            queries = torch.randn(batch_size, dim, dtype=dtype)

        list_cluster_offsets = []
        list_cluster_ids = []
        list_cluster_lengths = []
        list_embeddings = []
        list_max_sizes = []
        list_col_cumsum = []
        list_first_offsets = []
        list_col_masks = []

        for index_id, cluster_lengths in enumerate(cluster_lengths_per_index):
            cluster_lengths_t = torch.tensor(cluster_lengths, dtype=torch.long)
            cluster_offsets = torch.cat(
                [
                    torch.zeros(1, dtype=torch.long),
                    cluster_lengths_t.cumsum(0)[:-1],
                ]
            )
            total_docs = int(cluster_lengths_t.sum().item())
            if dtype == torch.int8:
                embeddings = torch.randint(-16, 16, (total_docs, dim), dtype=dtype)
            else:
                embeddings = torch.randn(total_docs, dim, dtype=dtype)
            n_clusters = len(cluster_lengths)
            n_probes = min(3, n_clusters)
            cluster_ids = (
                torch.arange(batch_size * n_probes, dtype=torch.long)
                .view(batch_size, n_probes)
                .add(index_id)
                .remainder(n_clusters)
            )
            selected_cluster_lengths = cluster_lengths_t[cluster_ids]
            max_size = int(selected_cluster_lengths.sum(-1).max().item())
            col_cumsum, first_offsets, col_masks = self._make_partial_masks(
                cluster_offsets,
                cluster_ids,
                selected_cluster_lengths,
            )

            list_cluster_offsets.append(cluster_offsets)
            list_cluster_ids.append(cluster_ids)
            list_cluster_lengths.append(selected_cluster_lengths)
            list_embeddings.append(embeddings)
            list_max_sizes.append(max_size)
            list_col_cumsum.append(col_cumsum)
            list_first_offsets.append(first_offsets)
            list_col_masks.append(col_masks)

        return (
            queries,
            list_cluster_offsets,
            list_cluster_ids,
            list_cluster_lengths,
            list_embeddings,
            list_max_sizes,
            list_col_cumsum,
            list_first_offsets,
            list_col_masks,
        )

    def test_cpu_basic(self) -> None:
        n_clusters = 3
        cluster_size = 32
        dim = 64
        total_docs = n_clusters * cluster_size
        cluster_offsets = torch.arange(
            0, total_docs + 1, cluster_size, dtype=torch.long
        )
        embeddings = torch.randn(total_docs, dim)
        queries = torch.randn(2, dim)
        cluster_ids = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        cluster_length = torch.full((2, 2), cluster_size, dtype=torch.long)
        max_size = 2 * cluster_size

        col_cumsum, first_offsets, col_masks = self._make_partial_masks(
            cluster_offsets, cluster_ids, cluster_length
        )

        scores, indices = torch.ops.st.fused_kmean_ann_with_partial_masks(
            cluster_offsets,
            cluster_ids,
            cluster_length,
            embeddings,
            queries,
            max_size,
            col_cumsum,
            first_offsets,
            col_masks,
        )
        self.assertEqual(scores.size(0), 2)
        self.assertEqual(indices.size(0), 2)
        self.assertEqual(scores.dtype, torch.float32)
        self.assertEqual(indices.dtype, torch.int32)

    def test_gpu_runs(self) -> None:
        if not HAS_CUDA:
            self.skipTest("CUDA not available")

        n_clusters = 3
        cluster_size = 32
        dim = 64
        total_docs = n_clusters * cluster_size
        cluster_offsets = torch.arange(
            0, total_docs + 1, cluster_size, dtype=torch.long
        )
        embeddings = torch.randn(total_docs, dim)
        queries = torch.randn(2, dim)
        cluster_ids = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        cluster_length = torch.full((2, 2), cluster_size, dtype=torch.long)
        max_size = 2 * cluster_size

        col_cumsum, first_offsets, col_masks = self._make_partial_masks(
            cluster_offsets, cluster_ids, cluster_length, "cuda"
        )

        scores, indices = torch.ops.st.fused_kmean_ann_with_partial_masks(
            cluster_offsets.cuda(),
            cluster_ids.cuda(),
            cluster_length.cuda(),
            embeddings.cuda(),
            queries.cuda(),
            max_size,
            col_cumsum,
            first_offsets,
            col_masks,
        )
        self.assertTrue(scores.is_cuda)
        self.assertEqual(scores.size(0), 2)

    def test_int8_with_partial_masks(self) -> None:
        if not HAS_CUDA:
            self.skipTest("CUDA not available")

        n_clusters = 2
        cluster_size = 32
        dim = 64
        total_docs = n_clusters * cluster_size
        cluster_offsets = torch.arange(
            0, total_docs + 1, cluster_size, dtype=torch.long
        )
        embeddings = torch.randint(-128, 127, (total_docs, dim), dtype=torch.int8)
        queries = torch.randint(-128, 127, (1, dim), dtype=torch.int8)
        cluster_ids = torch.tensor([[0, 1]], dtype=torch.long)
        cluster_length = torch.full((1, 2), cluster_size, dtype=torch.long)
        max_size = 2 * cluster_size

        col_cumsum, first_offsets, col_masks = self._make_partial_masks(
            cluster_offsets, cluster_ids, cluster_length, "cuda"
        )

        scores, indices = torch.ops.st.fused_kmean_ann_with_partial_masks(
            cluster_offsets.cuda(),
            cluster_ids.cuda(),
            cluster_length.cuda(),
            embeddings.cuda(),
            queries.cuda(),
            max_size,
            col_cumsum,
            first_offsets,
            col_masks,
            divisor_for_int8=127,
        )
        self.assertEqual(scores.dtype, torch.float16)

    def test_fused_kmean_ann_with_partial_masks_multiple_matches_individual_cpu(
        self,
    ) -> None:
        (
            queries,
            list_cluster_offsets,
            list_cluster_ids,
            list_cluster_lengths,
            list_embeddings,
            list_max_sizes,
            list_col_cumsum,
            list_first_offsets,
            list_col_masks,
        ) = self._build_multiple_case(
            dim=64,
            batch_size=2,
            cluster_lengths_per_index=[[31, 33, 8], [16, 32, 24], [20, 40, 12]],
        )

        multi_scores, multi_indices = self._run_multiple(
            "cpu",
            queries,
            list_cluster_offsets,
            list_cluster_ids,
            list_cluster_lengths,
            list_embeddings,
            list_max_sizes,
            list_col_cumsum,
            list_first_offsets,
            list_col_masks,
        )

        self.assertEqual(len(multi_scores), len(list_cluster_offsets))
        self.assertEqual(len(multi_indices), len(list_cluster_offsets))
        for i in range(len(list_cluster_offsets)):
            individual_scores, individual_indices = (
                torch.ops.st.fused_kmean_ann_with_partial_masks(
                    list_cluster_offsets[i],
                    list_cluster_ids[i],
                    list_cluster_lengths[i],
                    list_embeddings[i],
                    queries,
                    list_max_sizes[i],
                    list_col_cumsum[i],
                    list_first_offsets[i],
                    list_col_masks[i],
                )
            )
            self._verify_results(
                multi_indices[i],
                multi_scores[i],
                individual_indices,
                individual_scores,
            )

    def test_fused_kmean_ann_with_partial_masks_multiple_fuse_parity_gpu(
        self,
    ) -> None:
        if not HAS_CUDA:
            self.skipTest("CUDA not available")

        for dim, num_indices, batch_size in (
            (64, 1, 4),
            (96, 2, 4),
            (128, 4, 8),
        ):
            with self.subTest(dim=dim, num_indices=num_indices, batch_size=batch_size):
                cluster_lengths_per_index = [
                    [31 + i, 32, 33, 17 + i] for i in range(num_indices)
                ]
                (
                    queries,
                    list_cluster_offsets,
                    list_cluster_ids,
                    list_cluster_lengths,
                    list_embeddings,
                    list_max_sizes,
                    list_col_cumsum,
                    list_first_offsets,
                    list_col_masks,
                ) = self._build_multiple_case(
                    dim=dim,
                    batch_size=batch_size,
                    cluster_lengths_per_index=cluster_lengths_per_index,
                    dtype=torch.float16,
                )

                nonfused_scores, nonfused_indices = self._run_multiple(
                    "cuda",
                    queries,
                    list_cluster_offsets,
                    list_cluster_ids,
                    list_cluster_lengths,
                    list_embeddings,
                    list_max_sizes,
                    list_col_cumsum,
                    list_first_offsets,
                    list_col_masks,
                    fuse=False,
                )
                fused_scores, fused_indices = self._run_multiple(
                    "cuda",
                    queries,
                    list_cluster_offsets,
                    list_cluster_ids,
                    list_cluster_lengths,
                    list_embeddings,
                    list_max_sizes,
                    list_col_cumsum,
                    list_first_offsets,
                    list_col_masks,
                    fuse=True,
                )

                self.assertEqual(len(nonfused_scores), num_indices)
                self.assertEqual(len(fused_scores), num_indices)
                for i in range(num_indices):
                    self._verify_results(
                        fused_indices[i],
                        fused_scores[i],
                        nonfused_indices[i],
                        nonfused_scores[i],
                    )
                    individual_scores, individual_indices = (
                        torch.ops.st.fused_kmean_ann_with_partial_masks(
                            list_cluster_offsets[i].cuda(),
                            list_cluster_ids[i].cuda(),
                            list_cluster_lengths[i].cuda(),
                            list_embeddings[i].cuda(),
                            queries.cuda(),
                            list_max_sizes[i],
                            list_col_cumsum[i].cuda(),
                            list_first_offsets[i].cuda(),
                            list_col_masks[i].cuda(),
                        )
                    )
                    self._verify_results(
                        fused_indices[i],
                        fused_scores[i],
                        individual_indices,
                        individual_scores,
                    )


# ---------------------------------------------------------------------------
# Unified main + fresh layout
#
# One [N + C] embedding table (main rows [0, N), fresh region [N, N + C)) and
# [2K] cluster tables, where fresh items reuse the main centroids and live in
# sub-bucket c + K of their nearest main cluster c.
# ---------------------------------------------------------------------------

DEVICES: list[str] = ["cpu"] + (["cuda"] if HAS_CUDA else [])


def _random_embeddings(rows: int, dim: int, dtype: torch.dtype) -> torch.Tensor:
    if dtype == torch.int8:
        return torch.randint(-16, 16, (rows, dim), dtype=torch.int8)
    return torch.randn(rows, dim).to(dtype)


def _build_unified_tables(
    main_lengths: list[int], capacity: int, dim: int, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Main index extended with an empty fresh region of `capacity` rows."""
    lengths = torch.tensor(main_lengths, dtype=torch.long)
    main_size = int(lengths.sum().item())
    main_offsets = lengths.cumsum(0) - lengths
    cluster_offsets = torch.cat(
        [main_offsets, torch.full_like(main_offsets, main_size)]
    )
    cluster_length = torch.cat([lengths, torch.zeros_like(lengths)])
    embeddings = torch.cat(
        [
            _random_embeddings(main_size, dim, dtype),
            torch.zeros(capacity, dim, dtype=dtype),
        ]
    )
    return cluster_offsets, cluster_length, embeddings


def _expected_fresh_layout(
    main_size: int, num_main_clusters: int, fresh_cluster_ids: list[int]
) -> tuple[list[int], list[int], list[int]]:
    """(fresh offsets, fresh lengths, destination row of each fresh item)."""
    offsets = []
    lengths = []
    dest_rows = [0] * len(fresh_cluster_ids)
    next_row = main_size
    for c in range(num_main_clusters):
        members = [i for i, cid in enumerate(fresh_cluster_ids) if cid == c]
        offsets.append(next_row)
        lengths.append(len(members))
        for i in members:
            dest_rows[i] = next_row
            next_row += 1
    return offsets, lengths, dest_rows


def _fresh_update(
    device: str,
    cluster_offsets: torch.Tensor,
    cluster_length: torch.Tensor,
    embeddings: torch.Tensor,
    fresh_embeddings: torch.Tensor,
    fresh_cluster_ids: torch.Tensor,
    num_main_clusters: int,
    per_embedding_scale: torch.Tensor | None = None,
    fresh_per_embedding_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.ops.st.fused_kmean_ann_fresh_region_update(
        cluster_offsets,
        cluster_length,
        embeddings,
        fresh_embeddings.to(device),
        fresh_cluster_ids.to(device),
        num_main_clusters,
        per_embedding_scale,
        None
        if fresh_per_embedding_scale is None
        else fresh_per_embedding_scale.to(device),
    )


class TestFreshRegionUpdate(unittest.TestCase):
    MAIN_LENGTHS: list[int] = [3, 5, 0, 2]
    K: int = 4
    N: int = 10
    C: int = 8
    DIM: int = 16

    def test_registered(self) -> None:
        self.assertTrue(hasattr(torch.ops.st, "fused_kmean_ann_fresh_region_update"))

    def _update_and_verify(
        self,
        device: str,
        tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        fresh_cluster_ids: list[int],
        main_lengths: list[int],
        capacity: int,
    ) -> torch.Tensor:
        cluster_offsets, cluster_length, embeddings = tables
        k = len(main_lengths)
        main_size = sum(main_lengths)
        main_offsets_before = cluster_offsets[:k].clone()
        main_lengths_before = cluster_length[:k].clone()
        main_rows_before = embeddings[:main_size].clone()
        fresh_embeddings = _random_embeddings(
            len(fresh_cluster_ids), embeddings.size(1), embeddings.dtype
        )

        dest_rows = _fresh_update(
            device,
            cluster_offsets,
            cluster_length,
            embeddings,
            fresh_embeddings,
            torch.tensor(fresh_cluster_ids, dtype=torch.long),
            k,
        )

        exp_offsets, exp_lengths, exp_dest = _expected_fresh_layout(
            main_size, k, fresh_cluster_ids
        )
        num_fresh = len(fresh_cluster_ids)
        self.assertEqual(dest_rows.dtype, torch.long)
        self.assertEqual(dest_rows.cpu().tolist(), exp_dest)
        self.assertEqual(cluster_offsets[k:].cpu().tolist(), exp_offsets)
        self.assertEqual(cluster_length[k:].cpu().tolist(), exp_lengths)
        self.assertEqual(int(cluster_offsets[k].item()), main_size)
        torch.testing.assert_close(cluster_offsets[:k], main_offsets_before)
        torch.testing.assert_close(cluster_length[:k], main_lengths_before)
        torch.testing.assert_close(embeddings[:main_size], main_rows_before)
        if num_fresh > 0:
            torch.testing.assert_close(
                embeddings[torch.tensor(exp_dest, device=device)].cpu(),
                fresh_embeddings,
            )
        stale = embeddings[main_size + num_fresh : main_size + capacity]
        self.assertTrue(bool((stale == 0).all()), f"[{device}] stale rows not zeroed")
        return dest_rows

    def _tables(
        self, device: str, dtype: torch.dtype = torch.float32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        offsets, lengths, embeddings = _build_unified_tables(
            self.MAIN_LENGTHS, self.C, self.DIM, dtype
        )
        return offsets.to(device), lengths.to(device), embeddings.to(device)

    def test_groups_fresh_items_by_main_cluster(self) -> None:
        for device in DEVICES:
            for dtype in (torch.float32, torch.float16, torch.bfloat16, torch.int8):
                with self.subTest(device=device, dtype=dtype):
                    self._update_and_verify(
                        device,
                        self._tables(device, dtype),
                        [3, 0, 3, 1, 0, 3],
                        self.MAIN_LENGTHS,
                        self.C,
                    )

    def test_repeated_updates_shrink_and_grow(self) -> None:
        for device in DEVICES:
            with self.subTest(device=device):
                tables = self._tables(device)
                for fresh_cluster_ids in (
                    [2, 2, 1, 0, 3, 3, 1],
                    [1, 1],
                    [0, 3, 2, 0, 1],
                ):
                    self._update_and_verify(
                        device, tables, fresh_cluster_ids, self.MAIN_LENGTHS, self.C
                    )

    def test_empty_update_clears_region(self) -> None:
        for device in DEVICES:
            with self.subTest(device=device):
                tables = self._tables(device)
                self._update_and_verify(
                    device, tables, [0, 1, 2], self.MAIN_LENGTHS, self.C
                )
                self._update_and_verify(device, tables, [], self.MAIN_LENGTHS, self.C)
                self.assertEqual(tables[0][self.K :].cpu().tolist(), [self.N] * self.K)
                self.assertEqual(tables[1][self.K :].cpu().tolist(), [0] * self.K)

    def test_full_capacity(self) -> None:
        for device in DEVICES:
            with self.subTest(device=device):
                self._update_and_verify(
                    device,
                    self._tables(device),
                    [1, 1, 1, 1, 0, 0, 2, 2],
                    self.MAIN_LENGTHS,
                    self.C,
                )

    def test_per_embedding_scale(self) -> None:
        for device in DEVICES:
            with self.subTest(device=device):
                cluster_offsets, cluster_length, embeddings = self._tables(
                    device, torch.int8
                )
                scale = (torch.rand(self.N + self.C) + 0.5).half().to(device)
                main_scale_before = scale[: self.N].clone()
                fresh_cluster_ids = [2, 0, 2]
                fresh_scale = torch.tensor([1.5, 2.5, 3.5], dtype=torch.half)

                _fresh_update(
                    device,
                    cluster_offsets,
                    cluster_length,
                    embeddings,
                    _random_embeddings(3, self.DIM, torch.int8),
                    torch.tensor(fresh_cluster_ids, dtype=torch.long),
                    self.K,
                    scale,
                    fresh_scale,
                )

                _, _, exp_dest = _expected_fresh_layout(
                    self.N, self.K, fresh_cluster_ids
                )
                torch.testing.assert_close(scale[: self.N], main_scale_before)
                torch.testing.assert_close(
                    scale[torch.tensor(exp_dest, device=device)].cpu(), fresh_scale
                )
                self.assertTrue(bool((scale[self.N + 3 :] == 0).all()))

    def test_cpu_and_gpu_agree(self) -> None:
        if not HAS_CUDA:
            self.skipTest("CUDA not available")
        main_lengths = torch.randint(0, 40, (64,)).tolist()
        capacity = 500
        for dtype, dim in (
            (torch.float16, 128),
            (torch.float32, 96),
            (torch.int8, 3),
            (torch.float16, 3),
        ):
            with self.subTest(dtype=dtype, dim=dim):
                cpu_tables = _build_unified_tables(main_lengths, capacity, dim, dtype)
                gpu_tables = (
                    cpu_tables[0].cuda(),
                    cpu_tables[1].cuda(),
                    cpu_tables[2].cuda(),
                )
                fresh_embeddings = _random_embeddings(400, dim, dtype)
                fresh_cluster_ids = torch.randint(0, 64, (400,))

                cpu_dest = _fresh_update(
                    "cpu", *cpu_tables, fresh_embeddings, fresh_cluster_ids, 64
                )
                gpu_dest = _fresh_update(
                    "cuda", *gpu_tables, fresh_embeddings, fresh_cluster_ids, 64
                )

                torch.testing.assert_close(gpu_dest.cpu(), cpu_dest)
                for cpu_t, gpu_t in zip(cpu_tables, gpu_tables):
                    torch.testing.assert_close(gpu_t.cpu(), cpu_t, atol=0, rtol=0)

    def test_invalid_inputs_raise_and_leave_tables_unchanged(self) -> None:
        good_ids = torch.tensor([0, 1], dtype=torch.long)
        cases = {
            "overflow": (
                _random_embeddings(self.C + 1, self.DIM, torch.float32),
                torch.zeros(self.C + 1, dtype=torch.long),
                self.K,
            ),
            "cluster_id_too_large": (
                _random_embeddings(2, self.DIM, torch.float32),
                torch.tensor([0, self.K]),
                self.K,
            ),
            "negative_cluster_id": (
                _random_embeddings(2, self.DIM, torch.float32),
                torch.tensor([-1, 0]),
                self.K,
            ),
            "wrong_table_size": (
                _random_embeddings(2, self.DIM, torch.float32),
                good_ids,
                self.K + 1,
            ),
            "dtype_mismatch": (
                _random_embeddings(2, self.DIM, torch.float16),
                good_ids,
                self.K,
            ),
            "dim_mismatch": (
                _random_embeddings(2, self.DIM + 1, torch.float32),
                good_ids,
                self.K,
            ),
        }
        for device in DEVICES:
            for name, (fresh_embeddings, fresh_ids, k) in cases.items():
                with self.subTest(device=device, case=name):
                    tables = self._tables(device)
                    before = [t.clone() for t in tables]
                    with self.assertRaises(RuntimeError):
                        _fresh_update(device, *tables, fresh_embeddings, fresh_ids, k)
                    for t, b in zip(tables, before):
                        torch.testing.assert_close(t, b, atol=0, rtol=0)
            with self.subTest(device=device, case="scale_without_fresh_scale"):
                tables = self._tables(device)
                with self.assertRaises(RuntimeError):
                    _fresh_update(
                        device,
                        *tables,
                        _random_embeddings(2, self.DIM, torch.float32),
                        good_ids,
                        self.K,
                        torch.ones(self.N + self.C, dtype=torch.half, device=device),
                    )


class TestFusedKmeanAnnUnifiedLayout(unittest.TestCase):
    """Paired probing [c..., c + K...] over a unified table, checked against a
    brute-force search over the main and fresh items."""

    MAIN_LENGTHS: list[int] = [40, 0, 7, 33, 64, 1, 12, 20]
    CAPACITY: int = 120
    DIM: int = 64
    BATCH: int = 6
    PROBES: int = 3

    def _paired_probes(
        self, cluster_length: torch.Tensor, main_probes: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        k = len(self.MAIN_LENGTHS)
        cluster_ids = torch.cat([main_probes, main_probes + k], dim=1)
        lengths = cluster_length.cpu()[cluster_ids]
        return cluster_ids, lengths, max(int(lengths.sum(1).max().item()), 1)

    def _brute_force(
        self,
        main_embeddings: torch.Tensor,
        fresh_embeddings: torch.Tensor,
        fresh_cluster_ids: list[int],
        queries: torch.Tensor,
        main_probes: torch.Tensor,
        scale: torch.Tensor | None,
        fresh_scale: torch.Tensor | None,
    ) -> list[dict[tuple[str, int], float]]:
        """Per query: {("main", row) or ("fresh", item): score}."""
        main_cluster_of_row = torch.repeat_interleave(
            torch.arange(len(self.MAIN_LENGTHS)), torch.tensor(self.MAIN_LENGTHS)
        ).tolist()
        expected = []
        for b in range(queries.size(0)):
            probed = set(main_probes[b].tolist())
            q = queries[b].double()
            row_scores = {}
            for row, c in enumerate(main_cluster_of_row):
                if c in probed:
                    s = float(main_embeddings[row].double() @ q)
                    row_scores[("main", row)] = (
                        s if scale is None else s / float(scale[row])
                    )
            for item, c in enumerate(fresh_cluster_ids):
                if c in probed:
                    s = float(fresh_embeddings[item].double() @ q)
                    row_scores[("fresh", item)] = (
                        s if fresh_scale is None else s / float(fresh_scale[item])
                    )
            expected.append(row_scores)
        return expected

    def _decode(
        self,
        scores: torch.Tensor,
        indices: torch.Tensor,
        main_size: int,
        dest_rows: torch.Tensor | None,
    ) -> list[dict[tuple[str, int], float]]:
        item_of_row = {}
        if dest_rows is not None:
            item_of_row = {int(r): i for i, r in enumerate(dest_rows.tolist())}
        decoded = []
        for b in range(indices.size(0)):
            row_scores = {}
            for idx, score in zip(indices[b].tolist(), scores[b].float().tolist()):
                if idx < 0:
                    continue
                is_from_fresh = idx >= main_size
                key = ("fresh", item_of_row[idx]) if is_from_fresh else ("main", idx)
                self.assertNotIn(key, row_scores)
                row_scores[key] = score
            decoded.append(row_scores)
        return decoded

    def _assert_matches(
        self,
        got: list[dict[tuple[str, int], float]],
        expected: list[dict[tuple[str, int], float]],
        atol: float,
        rtol: float,
        tag: str,
    ) -> None:
        for b, (g, e) in enumerate(zip(got, expected)):
            self.assertEqual(set(g), set(e), f"[{tag}] query {b} hit set")
            keys = sorted(e)
            torch.testing.assert_close(
                torch.tensor([g[key] for key in keys], dtype=torch.float64),
                torch.tensor([e[key] for key in keys], dtype=torch.float64),
                atol=atol,
                rtol=rtol,
                msg=lambda m, b=b: f"[{tag}] query {b} scores: {m}",
            )

    def _run_scenario(
        self,
        device: str,
        dtype: torch.dtype,
        fresh_cluster_ids: list[int] | None,
        use_scale: bool = False,
        use_partial_masks: bool = False,
    ) -> None:
        k = len(self.MAIN_LENGTHS)
        main_size = sum(self.MAIN_LENGTHS)
        cluster_offsets, cluster_length, embeddings = (
            t.to(device)
            for t in _build_unified_tables(
                self.MAIN_LENGTHS, self.CAPACITY, self.DIM, dtype
            )
        )
        main_embeddings = embeddings[:main_size].cpu()
        scale = fresh_scale = None
        if use_scale:
            scale = (torch.rand(main_size + self.CAPACITY) * 64 + 32).half()
            scale = scale.to(device)

        dest_rows = None
        fresh_ids = fresh_cluster_ids or []
        fresh_embeddings = _random_embeddings(len(fresh_ids), self.DIM, dtype)
        if use_scale:
            fresh_scale = (torch.rand(len(fresh_ids)) * 64 + 32).half()
        if fresh_cluster_ids is not None:
            dest_rows = _fresh_update(
                device,
                cluster_offsets,
                cluster_length,
                embeddings,
                fresh_embeddings,
                torch.tensor(fresh_ids, dtype=torch.long),
                k,
                scale,
                fresh_scale,
            ).cpu()

        queries = _random_embeddings(self.BATCH, self.DIM, dtype)
        main_probes = torch.stack(
            [torch.randperm(k)[: self.PROBES] for _ in range(self.BATCH)]
        )
        cluster_ids, lengths, max_size = self._paired_probes(
            cluster_length, main_probes
        )
        divisor = 1 if dtype == torch.int8 and not use_scale else -1
        common = (
            cluster_offsets,
            cluster_ids.to(device),
            lengths.to(device),
            embeddings,
            queries.to(device),
            max_size,
        )
        if use_partial_masks:
            masks = _make_all_pass_partial_masks(
                cluster_offsets.cpu(), cluster_ids, lengths, device
            )
            scores, indices = torch.ops.st.fused_kmean_ann_with_partial_masks(
                *common,
                *masks,
                divisor_for_int8=divisor,
                per_embedding_scale=scale,
            )
        else:
            scores, indices = torch.ops.st.fused_kmean_ann(
                *common, divisor_for_int8=divisor, per_embedding_scale=scale
            )
        scores, indices = scores.cpu(), indices.cpu()

        main_size_from_table = int(cluster_offsets[k].item())
        self.assertEqual(main_size_from_table, main_size)
        got = self._decode(scores, indices, main_size_from_table, dest_rows)
        expected = self._brute_force(
            main_embeddings,
            fresh_embeddings,
            fresh_ids,
            queries,
            main_probes,
            None if scale is None else scale.cpu(),
            fresh_scale,
        )
        precise = dtype == torch.float32
        tag = f"{device} {dtype} scale={use_scale} masks={use_partial_masks}"
        self._assert_matches(
            got,
            expected,
            atol=1e-3 if precise else 0.1,
            rtol=1e-3 if precise else 1e-2,
            tag=tag,
        )
        padding = indices == -1
        self.assertTrue(bool((scores[padding].float() <= -6e4).all()), tag)

    def _fresh_ids_with_big_bucket(self) -> list[int]:
        return [4] * 40 + torch.randint(0, len(self.MAIN_LENGTHS), (50,)).tolist()

    def test_cold_boot_all_fresh_buckets_empty(self) -> None:
        for device in DEVICES:
            with self.subTest(device=device):
                self._run_scenario(device, torch.float32, None)

    def test_after_update(self) -> None:
        for device in DEVICES:
            for dtype in (torch.float32, torch.float16):
                with self.subTest(device=device, dtype=dtype):
                    self._run_scenario(device, dtype, self._fresh_ids_with_big_bucket())

    def test_full_region_trailing_buckets_end_at_table_end(self) -> None:
        fresh_ids = [0] * 70 + [3] * 50
        for device in DEVICES:
            with self.subTest(device=device):
                self._run_scenario(device, torch.float32, fresh_ids)

    def test_after_emptying_update(self) -> None:
        for device in DEVICES:
            with self.subTest(device=device):
                self._run_scenario(device, torch.float32, [])

    def test_int8_with_per_embedding_scale(self) -> None:
        for device in DEVICES:
            with self.subTest(device=device):
                self._run_scenario(
                    device,
                    torch.int8,
                    self._fresh_ids_with_big_bucket(),
                    use_scale=True,
                )

    def test_with_partial_masks_gpu(self) -> None:
        if not HAS_CUDA:
            self.skipTest("CUDA not available")
        self._run_scenario(
            "cuda",
            torch.float16,
            self._fresh_ids_with_big_bucket(),
            use_partial_masks=True,
        )
