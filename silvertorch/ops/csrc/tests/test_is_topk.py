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

"""Tests for is_topk ops -- CPU and GPU cross-validated."""

import unittest

import silvertorch.ops._load_ops  # noqa: F401
import torch

# @oss-disable[end= ]: torch.ops.load_library("//silvertorch/oss/ops/csrc:is_topk")
# @oss-disable[end= ]: torch.ops.load_library("//silvertorch/oss/ops/csrc:is_topk_gpu")

HAS_CUDA = torch.cuda.is_available()


def _is_topk_reference(
    scores: torch.Tensor, ks: torch.Tensor, largest: bool
) -> torch.Tensor:
    """Pure-Python reference: double argsort to produce a boolean mask."""
    batch_size, n = scores.shape
    result = torch.zeros_like(scores)
    for b in range(batch_size):
        k = min(int(ks[b].item()), n)
        if k <= 0:
            continue
        row = scores[b].float()
        _, idx = row.sort(descending=largest)
        result[b][idx[:k]] = 1.0
    return result


class TestIsTopk(unittest.TestCase):
    """Each test verifies CPU and GPU against the same expected results."""

    def _run_on_device(
        self,
        device: str,
        scores: torch.Tensor,
        ks: torch.Tensor,
        largest: bool = True,
    ) -> torch.Tensor:
        s = scores.to(device)
        k = ks.to(device)
        output = torch.zeros_like(s)
        torch.ops.st.is_topk(s, k, output, largest)
        return output.cpu()

    def _verify_on_devices(
        self,
        scores: torch.Tensor,
        ks: torch.Tensor,
        expected: torch.Tensor,
        largest: bool = True,
    ) -> None:
        result_cpu = self._run_on_device("cpu", scores, ks, largest)
        torch.testing.assert_close(result_cpu, expected, msg=lambda m: f"[cpu] {m}")

        if HAS_CUDA:
            result_gpu = self._run_on_device("cuda", scores, ks, largest)
            torch.testing.assert_close(
                result_gpu, expected, msg=lambda m: f"[cuda] {m}"
            )

    # ---- deterministic tests ----

    def test_simple_largest(self) -> None:
        scores = torch.tensor(
            [
                [0.5, 0.4, 0.8, 1.2],
                [1.8, 1.9, 0.4, 0.3],
                [0.8, 0.7, 0.9, 0.6],
            ],
            dtype=torch.float32,
        )
        ks = torch.tensor([1, 2, 3], dtype=torch.int64)
        expected = torch.tensor(
            [
                [0.0, 0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0, 0.0],
                [1.0, 1.0, 1.0, 0.0],
            ],
            dtype=torch.float32,
        )
        self._verify_on_devices(scores, ks, expected, largest=True)

    def test_simple_smallest(self) -> None:
        scores = torch.tensor(
            [
                [0.5, 0.4, 0.8, 1.2],
                [1.8, 1.9, 0.4, 0.3],
                [0.8, 0.7, 0.9, 0.6],
            ],
            dtype=torch.float32,
        )
        ks = torch.tensor([1, 2, 3], dtype=torch.int64)
        expected = torch.tensor(
            [
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 1.0],
                [1.0, 1.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )
        self._verify_on_devices(scores, ks, expected, largest=False)

    def test_k_greater_than_n(self) -> None:
        """When k >= n, all elements should be selected."""
        scores = torch.rand(2, 3, dtype=torch.float32)
        ks = torch.tensor([5, 10], dtype=torch.int64)
        expected = torch.ones_like(scores)
        self._verify_on_devices(scores, ks, expected, largest=True)

    def test_k_zero_selects_nothing(self) -> None:
        scores = torch.rand(2, 4, dtype=torch.float32)
        ks = torch.tensor([0, -1], dtype=torch.int64)
        self._verify_on_devices(scores, ks, torch.zeros_like(scores), largest=True)

    def test_k_equals_n(self) -> None:
        scores = torch.rand(2, 4, dtype=torch.float32)
        ks = torch.tensor([4, 4], dtype=torch.int64)
        expected = torch.ones_like(scores)
        self._verify_on_devices(scores, ks, expected, largest=True)

    # ---- randomized cross-device tests ----

    def _run_random(
        self,
        batch_size: int,
        n: int,
        dtype: torch.dtype = torch.float32,
        largest: bool = True,
    ) -> None:
        scores = torch.randn(batch_size, n, dtype=dtype)
        # Use unique scores to avoid tie-breaking ambiguity
        scores = scores + torch.arange(n).float() * 1e-6
        ks = torch.randint(1, n + 1, (batch_size,), dtype=torch.int64)
        expected = _is_topk_reference(scores, ks, largest)
        self._verify_on_devices(scores, ks, expected, largest)

    def test_random_float32_largest(self) -> None:
        self._run_random(batch_size=5, n=100, dtype=torch.float32, largest=True)

    def test_random_float32_smallest(self) -> None:
        self._run_random(batch_size=5, n=100, dtype=torch.float32, largest=False)

    def test_random_float16(self) -> None:
        self._run_random(batch_size=3, n=50, dtype=torch.float16, largest=True)

    def test_random_bfloat16(self) -> None:
        self._run_random(batch_size=3, n=50, dtype=torch.bfloat16, largest=True)

    def test_random_large(self) -> None:
        self._run_random(batch_size=4, n=1000, dtype=torch.float32, largest=True)

    def test_random_single_row(self) -> None:
        self._run_random(batch_size=1, n=200, dtype=torch.float32, largest=True)

    # ---- registration test ----

    def test_registered(self) -> None:
        self.assertTrue(hasattr(torch.ops.st, "is_topk"))


def _region_topk_reference(
    scores: torch.Tensor,
    indices: torch.Tensor,
    main_size: int,
    main_ks: torch.Tensor,
    fresh_ks: torch.Tensor,
    largest: bool,
) -> torch.Tensor:
    """Per region, select every candidate that ties with or beats the k-th."""
    result = torch.zeros(scores.shape, dtype=torch.float32)
    for b in range(scores.shape[0]):
        row = scores[b].float()
        idx = indices[b].long()
        regions = (
            ((idx >= 0) & (idx < main_size), int(main_ks[b])),
            ((idx >= 0) & (idx >= main_size), int(fresh_ks[b])),
        )
        for mask, k in regions:
            count = int(mask.sum())
            if k <= 0 or count == 0:
                continue
            if k >= count:
                result[b][mask] = 1.0
                continue
            kth = row[mask].sort(descending=largest).values[k - 1]
            beats = row >= kth if largest else row <= kth
            result[b][mask & beats] = 1.0
    return result.to(scores.dtype)


def _random_pool(
    gen: torch.Generator,
    batch_size: int,
    n: int,
    main_size: int,
    fresh_size: int,
    sentinel_rate: float = 0.1,
    fresh_rate: float = 0.3,
) -> torch.Tensor:
    """Unified-offset candidate pool: main in [0, N), fresh in [N, N + C)."""
    main = torch.randint(0, max(main_size, 1), (batch_size, n), generator=gen)
    fresh = torch.randint(
        main_size, main_size + max(fresh_size, 1), (batch_size, n), generator=gen
    )
    u = torch.rand(batch_size, n, generator=gen)
    indices = torch.where(u < fresh_rate, fresh, main)
    if main_size == 0:
        indices = fresh
    if fresh_size == 0:
        indices = main
    return torch.where(u > 1.0 - sentinel_rate, torch.full_like(indices, -1), indices)


class TestIsTopkWithFreshRegion(unittest.TestCase):
    """Each test checks CPU, and GPU when available, against the same result."""

    def _run_on_device(
        self,
        device: str,
        scores: torch.Tensor,
        indices: torch.Tensor,
        main_size: int,
        main_ks: torch.Tensor,
        fresh_ks: torch.Tensor,
        largest: bool,
    ) -> torch.Tensor:
        s = scores.to(device)
        output = torch.full_like(s, 7.0)
        torch.ops.st.is_topk_with_fresh_region(
            s,
            indices.to(device),
            torch.tensor([main_size], dtype=torch.int64, device=device),
            main_ks.to(device),
            fresh_ks.to(device),
            output,
            largest,
        )
        return output.cpu()

    def _verify_on_devices(
        self,
        scores: torch.Tensor,
        indices: torch.Tensor,
        main_size: int,
        main_ks: torch.Tensor,
        fresh_ks: torch.Tensor,
        expected: torch.Tensor,
        largest: bool = True,
    ) -> None:
        args = (scores, indices, main_size, main_ks, fresh_ks, largest)
        torch.testing.assert_close(
            self._run_on_device("cpu", *args), expected, msg=lambda m: f"[cpu] {m}"
        )
        if HAS_CUDA:
            torch.testing.assert_close(
                self._run_on_device("cuda", *args),
                expected,
                msg=lambda m: f"[cuda] {m}",
            )

    def _verify_against_reference(
        self,
        scores: torch.Tensor,
        indices: torch.Tensor,
        main_size: int,
        main_ks: torch.Tensor,
        fresh_ks: torch.Tensor,
        largest: bool = True,
    ) -> None:
        expected = _region_topk_reference(
            scores, indices, main_size, main_ks, fresh_ks, largest
        )
        self._verify_on_devices(
            scores, indices, main_size, main_ks, fresh_ks, expected, largest
        )

    # ---- deterministic tests ----

    def test_mixed_regions_largest(self) -> None:
        # main_size = 10: offsets < 10 are main, >= 10 fresh, -1 is empty.
        scores = torch.tensor(
            [
                [0.9, 0.1, 0.8, 0.7, 0.3, 0.5],
                [0.2, 0.6, 0.4, 0.95, 0.1, 0.3],
            ]
        )
        indices = torch.tensor(
            [
                [3, 11, 12, 5, -1, 14],
                [-1, 2, 10, 13, 7, 4],
            ]
        )
        main_ks = torch.tensor([1, 2])
        fresh_ks = torch.tensor([2, 1])
        expected = torch.tensor(
            [
                [1.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            ]
        )
        self._verify_on_devices(scores, indices, 10, main_ks, fresh_ks, expected)

    def test_mixed_regions_smallest(self) -> None:
        scores = torch.tensor([[0.9, 0.1, 0.8, 0.7, 0.3, 0.5]])
        indices = torch.tensor([[3, 11, 12, 5, -1, 14]])
        expected = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0, 0.0]])
        self._verify_on_devices(
            scores,
            indices,
            10,
            torch.tensor([1]),
            torch.tensor([1]),
            expected,
            largest=False,
        )

    def test_sentinel_never_selected(self) -> None:
        """Empty slots lose even with the best score and an unbounded k."""
        scores = torch.tensor([[100.0, 0.1, 0.2, -100.0]])
        indices = torch.tensor([[-1, 1, 20, -1]])
        expected = torch.tensor([[0.0, 1.0, 1.0, 0.0]])
        for largest in (True, False):
            self._verify_on_devices(
                scores,
                indices,
                10,
                torch.tensor([5]),
                torch.tensor([5]),
                expected,
                largest,
            )

    def test_k_zero_selects_nothing_in_region(self) -> None:
        scores = torch.tensor([[0.9, 0.1, 0.8, 0.7]])
        indices = torch.tensor([[1, 2, 10, 11]])
        expected_fresh_only = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
        self._verify_on_devices(
            scores,
            indices,
            10,
            torch.tensor([0]),
            torch.tensor([2]),
            expected_fresh_only,
        )
        self._verify_on_devices(
            scores,
            indices,
            10,
            torch.tensor([0]),
            torch.tensor([0]),
            torch.zeros_like(scores),
        )

    def test_k_exceeds_region_selects_whole_region(self) -> None:
        """A region smaller than k does not borrow slots from the other."""
        scores = torch.tensor([[0.1, 0.2, 0.9, 0.8, 0.7]])
        indices = torch.tensor([[1, 2, 10, 11, 12]])
        expected = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]])
        self._verify_on_devices(
            scores, indices, 10, torch.tensor([4]), torch.tensor([1]), expected
        )

    def test_cold_boot_no_fresh_candidates(self) -> None:
        scores = torch.tensor([[0.5, 0.4, 0.8, 1.2]])
        indices = torch.tensor([[0, 1, 2, 3]])
        expected = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
        self._verify_on_devices(
            scores, indices, 4, torch.tensor([2]), torch.tensor([3]), expected
        )

    def test_all_fresh(self) -> None:
        scores = torch.tensor([[0.5, 0.4, 0.8, 1.2]])
        indices = torch.tensor([[0, 1, 2, 3]])
        expected = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
        self._verify_on_devices(
            scores, indices, 0, torch.tensor([3]), torch.tensor([2]), expected
        )

    def test_ties_match_is_topk(self) -> None:
        """Ties at the k-th score are all selected, as in is_topk."""
        scores = torch.tensor([[0.5, 0.7, 0.7, 0.2, 0.7, 0.1]])
        indices = torch.tensor([[0, 1, 2, 10, 11, 12]])
        expected = torch.tensor([[0.0, 1.0, 1.0, 0.0, 1.0, 0.0]])
        self._verify_on_devices(
            scores, indices, 10, torch.tensor([1]), torch.tensor([1]), expected
        )

    def test_all_main_matches_is_topk(self) -> None:
        gen = torch.Generator().manual_seed(0)
        batch_size, n = 6, 300
        scores = torch.randn(batch_size, n, generator=gen).round(decimals=1)
        indices = torch.arange(n).repeat(batch_size, 1)
        main_ks = torch.randint(1, n + 5, (batch_size,), generator=gen)
        for largest in (True, False):
            expected = torch.zeros_like(scores)
            torch.ops.st.is_topk(scores, main_ks, expected, largest)
            self._verify_on_devices(
                scores,
                indices,
                n,
                main_ks,
                torch.zeros(batch_size, dtype=torch.int64),
                expected,
                largest,
            )

    def test_per_row_ks(self) -> None:
        gen = torch.Generator().manual_seed(1)
        scores = torch.randn(8, 40, generator=gen)
        indices = _random_pool(gen, 8, 40, main_size=100, fresh_size=20)
        main_ks = torch.tensor([0, 1, 3, 5, 40, 2, 7, 100])
        fresh_ks = torch.tensor([4, 0, 1, 40, 2, 9, 0, 3])
        self._verify_against_reference(scores, indices, 100, main_ks, fresh_ks)

    def test_empty_pool(self) -> None:
        scores = torch.empty(3, 0)
        indices = torch.empty(3, 0, dtype=torch.int64)
        ks = torch.ones(3, dtype=torch.int64)
        self._verify_on_devices(scores, indices, 5, ks, ks, scores.clone())

    # ---- randomized cross-device tests ----

    def _run_random(
        self,
        batch_size: int,
        n: int,
        dtype: torch.dtype = torch.float32,
        index_dtype: torch.dtype = torch.int64,
        largest: bool = True,
        main_size: int = 1000,
        fresh_size: int = 200,
        seed: int = 0,
    ) -> None:
        gen = torch.Generator().manual_seed(seed)
        scores = torch.randn(batch_size, n, generator=gen).to(dtype)
        indices = _random_pool(gen, batch_size, n, main_size, fresh_size).to(
            index_dtype
        )
        main_ks = torch.randint(0, n + 2, (batch_size,), generator=gen)
        fresh_ks = torch.randint(0, n // 2 + 2, (batch_size,), generator=gen)
        self._verify_against_reference(
            scores, indices, main_size, main_ks, fresh_ks, largest
        )

    def test_random_float32_largest(self) -> None:
        self._run_random(batch_size=5, n=100, largest=True)

    def test_random_float32_smallest(self) -> None:
        self._run_random(batch_size=5, n=100, largest=False, seed=1)

    def test_random_float16(self) -> None:
        self._run_random(batch_size=4, n=300, dtype=torch.float16, seed=2)

    def test_random_bfloat16(self) -> None:
        """bfloat16 rounding produces many ties within each region."""
        self._run_random(batch_size=4, n=300, dtype=torch.bfloat16, seed=3)

    def test_random_int32_indices(self) -> None:
        self._run_random(batch_size=4, n=200, index_dtype=torch.int32, seed=4)

    def test_random_cold_boot(self) -> None:
        self._run_random(batch_size=4, n=200, fresh_size=0, seed=5)

    def test_random_all_fresh(self) -> None:
        self._run_random(batch_size=4, n=200, main_size=0, seed=6)

    def test_random_large_multi_tile(self) -> None:
        """Rows longer than one scan tile and a grid of many gather blocks."""
        for largest in (True, False):
            self._run_random(
                batch_size=33,
                n=5000,
                largest=largest,
                main_size=100000,
                fresh_size=5000,
                seed=7,
            )

    # ---- GPU-only ----

    @unittest.skipIf(not HAS_CUDA, "CUDA not available")
    def test_cuda_graph_capture(self) -> None:
        """Capture fails on any host sync, e.g. reading main_size on host."""
        gen = torch.Generator().manual_seed(8)
        scores = torch.randn(4, 600, generator=gen)
        indices = _random_pool(gen, 4, 600, 1000, 100)
        main_ks = torch.tensor([0, 5, 50, 700])
        fresh_ks = torch.tensor([3, 0, 500, 10])
        expected = _region_topk_reference(
            scores, indices, 1000, main_ks, fresh_ks, True
        )
        args = [
            t.cuda() for t in (scores, indices, torch.tensor([1000]), main_ks, fresh_ks)
        ]
        output = torch.empty_like(args[0])
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            torch.ops.st.is_topk_with_fresh_region(*args, output, True)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            torch.ops.st.is_topk_with_fresh_region(*args, output, True)
        output.zero_()
        graph.replay()
        torch.testing.assert_close(output.cpu(), expected)

    @unittest.skipIf(not HAS_CUDA, "CUDA not available")
    def test_cuda_non_contiguous_inputs(self) -> None:
        gen = torch.Generator().manual_seed(9)
        scores = torch.randn(300, 6, generator=gen)
        indices = _random_pool(gen, 300, 6, 50, 10)
        main_ks = torch.randint(0, 200, (6,), generator=gen)
        fresh_ks = torch.randint(0, 50, (6,), generator=gen)
        expected = _region_topk_reference(
            scores.t(), indices.t(), 50, main_ks, fresh_ks, True
        )
        output = torch.empty(6, 300, device="cuda")
        torch.ops.st.is_topk_with_fresh_region(
            scores.cuda().t(),
            indices.cuda().t(),
            torch.tensor([50], device="cuda"),
            main_ks.cuda(),
            fresh_ks.cuda(),
            output,
            True,
        )
        torch.testing.assert_close(output.cpu(), expected)

    # ---- error cases ----

    def _call(
        self,
        device: str,
        scores: torch.Tensor | None = None,
        indices: torch.Tensor | None = None,
        main_size: torch.Tensor | None = None,
        main_ks: torch.Tensor | None = None,
        fresh_ks: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
    ) -> None:
        def default(t: torch.Tensor | None, fallback: torch.Tensor) -> torch.Tensor:
            return fallback if t is None else t

        torch.ops.st.is_topk_with_fresh_region(
            default(scores, torch.rand(2, 4, device=device)),
            default(indices, torch.zeros(2, 4, dtype=torch.int64, device=device)),
            default(main_size, torch.tensor([1], device=device)),
            default(main_ks, torch.ones(2, dtype=torch.int64, device=device)),
            default(fresh_ks, torch.ones(2, dtype=torch.int64, device=device)),
            default(output, torch.empty(2, 4, device=device)),
            True,
        )

    def _assert_errors(self, device: str) -> None:
        bad_args = {
            "scores 1D": {"scores": torch.rand(4)},
            "indices shape": {"indices": torch.zeros(2, 3, dtype=torch.int64)},
            "indices float": {"indices": torch.zeros(2, 4)},
            "main_size numel": {"main_size": torch.tensor([1, 2])},
            "main_size dtype": {"main_size": torch.tensor([1], dtype=torch.int32)},
            "main_ks size": {"main_ks": torch.ones(3, dtype=torch.int64)},
            "fresh_ks float": {"fresh_ks": torch.ones(2)},
            "output shape": {"output": torch.empty(2, 5)},
            "output dtype": {"output": torch.empty(2, 4, dtype=torch.float16)},
        }
        for name, kwargs in bad_args.items():
            with (
                self.subTest(device=device, case=name),
                self.assertRaises(RuntimeError),
            ):
                self._call(device, **{k: v.to(device) for k, v in kwargs.items()})

    def test_invalid_args_cpu(self) -> None:
        self._assert_errors("cpu")

    @unittest.skipIf(not HAS_CUDA, "CUDA not available")
    def test_invalid_args_cuda(self) -> None:
        self._assert_errors("cuda")
        with self.assertRaises(RuntimeError):
            self._call("cuda", main_size=torch.tensor([1]))

    def test_registered(self) -> None:
        self.assertTrue(hasattr(torch.ops.st, "is_topk_with_fresh_region"))
