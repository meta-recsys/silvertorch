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

torch.ops.load_library(
    "//silvertorch/oss/ops/csrc:fresh_index_post_processing"
# @oss-disable[end= ]: )
torch.ops.load_library(
    "//silvertorch/oss/ops/csrc:fresh_index_post_processing_gpu"
# @oss-disable[end= ]: )

HAS_CUDA = torch.cuda.is_available()


class FreshIndexPostProcessingTest(unittest.TestCase):
    def test_registered(self) -> None:
        self.assertTrue(
            hasattr(torch.ops.st, "take_top_k_and_gather_from_main_and_fresh")
        )

    def _build_inputs(
        self, device: torch.device, index_dtype: torch.dtype
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        # All merged scores per row are distinct so the top-k selection is
        # unambiguous across both devices.
        main_scores = torch.tensor(
            [
                [0.90, 0.10, 0.70, 0.80, 0.40],
                [0.15, 0.28, 0.85, 0.05, 0.38],
            ],
            dtype=torch.float16,
            device=device,
        )
        fresh_scores = torch.tensor(
            [
                [0.95, 0.20, 0.30, 0.60],
                [0.62, 0.99, 0.48, 0.31],
            ],
            dtype=torch.float16,
            device=device,
        )
        main_indices = torch.tensor(
            [
                [2, 5, 4, 3, 0],
                [6, 2, 3, 1, 0],
            ],
            dtype=index_dtype,
            device=device,
        )
        fresh_indices = torch.tensor(
            [
                [1, 0, 2, 3],
                [4, 1, 3, 0],
            ],
            dtype=index_dtype,
            device=device,
        )
        main_item_ids = torch.tensor(
            [10, 20, 30, 40, 50, 60, 70], dtype=torch.int64, device=device
        )
        fresh_item_ids = torch.tensor(
            [100, 200, 300, 400, 500], dtype=torch.int64, device=device
        )
        vecs = [
            [float(i), float(i) + 0.5, float(i) - 0.5, float(i) * 2.0] for i in range(7)
        ]
        main_embeddings = torch.tensor(vecs, dtype=torch.bfloat16, device=device)
        fresh_embeddings = torch.tensor(vecs[:5], dtype=torch.bfloat16, device=device)
        return (
            main_scores,
            fresh_scores,
            main_indices,
            fresh_indices,
            main_item_ids,
            fresh_item_ids,
            main_embeddings,
            fresh_embeddings,
        )

    def _gather_reference(
        self,
        top_indices_indices: torch.Tensor,
        main_indices: torch.Tensor,
        fresh_indices: torch.Tensor,
        main_data: torch.Tensor,
        fresh_data: torch.Tensor,
        fresh_vs_full_div_index: int,
    ) -> torch.Tensor:
        gathered = []
        for row in range(top_indices_indices.size(0)):
            for col in range(top_indices_indices.size(1)):
                top_index = int(top_indices_indices[row, col].item())
                if top_index < fresh_vs_full_div_index:
                    src_index = int(fresh_indices[row, top_index].item())
                    if src_index < 0 or src_index >= fresh_data.size(0):
                        src_index = 0
                    gathered.append(fresh_data[src_index])
                else:
                    src_index = int(
                        main_indices[row, top_index - fresh_vs_full_div_index].item()
                    )
                    if src_index < 0 or src_index >= main_data.size(0):
                        src_index = 0
                    gathered.append(main_data[src_index])

        if main_data.dim() == 2:
            return torch.stack(gathered).reshape(-1, main_data.size(1))
        return torch.stack(gathered).reshape(-1)

    def _reference_top_k_and_gather(
        self,
        main_scores: torch.Tensor,
        fresh_scores: torch.Tensor,
        main_indices: torch.Tensor,
        fresh_indices: torch.Tensor,
        k: int,
        keys: list[str],
        list_main_data: list[torch.Tensor],
        list_fresh_data: list[torch.Tensor],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
    ]:
        fresh_vs_full_div_index = fresh_scores.size(1)
        merged_scores = torch.cat([fresh_scores, main_scores], dim=1)
        k_clamped = min(k, merged_scores.size(1))
        ref_top_scores, ref_top_indices_indices = merged_scores.topk(
            k_clamped, largest=True, sorted=True
        )
        ref_is_from_fresh = ref_top_indices_indices < fresh_vs_full_div_index
        ref_gathered = {}
        for key, main_data, fresh_data in zip(
            keys, list_main_data, list_fresh_data, strict=True
        ):
            ref_gathered[key] = self._gather_reference(
                ref_top_indices_indices,
                main_indices,
                fresh_indices,
                main_data,
                fresh_data,
                fresh_vs_full_div_index,
            )
        return (
            ref_top_scores,
            ref_top_indices_indices,
            ref_is_from_fresh,
            ref_gathered,
        )

    def _check_take_top_k_and_gather(self, device: torch.device) -> None:
        keys = ["item_ids", "embeddings"]
        for kernel_version in [1, 2]:
            for index_dtype in [torch.int32, torch.int64]:
                for k in [3, 7, 20]:
                    (
                        main_scores,
                        fresh_scores,
                        main_indices,
                        fresh_indices,
                        main_item_ids,
                        fresh_item_ids,
                        main_embeddings,
                        fresh_embeddings,
                    ) = self._build_inputs(device, index_dtype)
                    list_main_data = [main_item_ids, main_embeddings]
                    list_fresh_data = [fresh_item_ids, fresh_embeddings]

                    (
                        top_scores,
                        top_indices_indices,
                        is_from_fresh,
                        gathered,
                    ) = torch.ops.st.take_top_k_and_gather_from_main_and_fresh(
                        main_scores=main_scores,
                        fresh_scores=fresh_scores,
                        main_indices=main_indices,
                        fresh_indices=fresh_indices,
                        k=k,
                        keys=keys,
                        list_main_data=list_main_data,
                        list_fresh_data=list_fresh_data,
                        kernel_version=kernel_version,
                    )

                    (
                        ref_top_scores,
                        ref_top_indices_indices,
                        ref_is_from_fresh,
                        ref_gathered,
                    ) = self._reference_top_k_and_gather(
                        main_scores,
                        fresh_scores,
                        main_indices,
                        fresh_indices,
                        k,
                        keys,
                        list_main_data,
                        list_fresh_data,
                    )

                    msg = (
                        f"kernel_version={kernel_version}, index_dtype={index_dtype}, "
                        f"k={k}, device={device}"
                    )
                    self.assertTrue(torch.equal(top_scores, ref_top_scores), msg)
                    self.assertTrue(
                        torch.equal(top_indices_indices, ref_top_indices_indices), msg
                    )
                    self.assertTrue(torch.equal(is_from_fresh, ref_is_from_fresh), msg)
                    self.assertCountEqual(list(gathered.keys()), keys)
                    for key in keys:
                        self.assertTrue(
                            torch.equal(gathered[key], ref_gathered[key]),
                            f"gather mismatch for key={key}, {msg}",
                        )

    @unittest.skipIf(not HAS_CUDA, "CUDA not available")
    def test_take_top_k_and_gather_from_main_and_fresh_gpu(self) -> None:
        self._check_take_top_k_and_gather(torch.device("cuda"))

    def test_take_top_k_and_gather_from_main_and_fresh_cpu(self) -> None:
        self._check_take_top_k_and_gather(torch.device("cpu"))


NUM_MAIN = 7
NUM_FRESH = 5
NEG_INF: float = float("-inf")

Outputs = tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]


class UnifiedIndexPostProcessingTest(unittest.TestCase):
    def _devices(self) -> list[torch.device]:
        devices = [torch.device("cpu")]
        if HAS_CUDA:
            devices.append(torch.device("cuda"))
        return devices

    def _unified_tables(self, device: torch.device) -> list[torch.Tensor]:
        num_rows = NUM_MAIN + NUM_FRESH
        item_ids = torch.arange(1, num_rows + 1, dtype=torch.int64, device=device) * 10
        embeddings = (
            torch.arange(num_rows * 4, dtype=torch.float32, device=device)
            .reshape(num_rows, 4)
            .to(torch.bfloat16)
        )
        return [item_ids, embeddings]

    def _unified_scores_and_indices(
        self, device: torch.device, index_dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Rows >= NUM_MAIN are fresh; -1 pads an empty slot with a -inf score.
        scores = torch.tensor(
            [
                [0.90, 0.10, 0.70, 0.95, 0.40, NEG_INF],
                [0.15, 0.85, 0.62, 0.99, 0.48, 0.05],
            ],
            dtype=torch.float32,
            device=device,
        )
        indices = torch.tensor(
            [
                [2, 5, 8, 10, 0, -1],
                [6, 3, 7, 11, 1, 9],
            ],
            dtype=index_dtype,
            device=device,
        )
        return scores, indices

    def _main_size(self, value: int, device: torch.device) -> torch.Tensor:
        return torch.tensor([value], dtype=torch.int64, device=device)

    def _reference(
        self,
        scores: torch.Tensor,
        indices: torch.Tensor,
        main_size: torch.Tensor,
        k: int,
        keys: list[str],
        list_data: list[torch.Tensor],
    ) -> Outputs:
        k_clamped = min(k, scores.size(1))
        top_scores, top_indices = scores.topk(
            k_clamped, dim=1, largest=True, sorted=True
        )
        rows = indices.gather(1, top_indices).long()
        is_from_fresh = rows >= main_size
        gathered = {}
        for key, data in zip(keys, list_data, strict=True):
            in_range = (rows >= 0) & (rows < data.size(0))
            gathered[key] = data[torch.where(in_range, rows, 0).reshape(-1)]
        return top_scores, top_indices, is_from_fresh, gathered

    def _assert_outputs_equal(
        self, actual: Outputs, expected: Outputs, msg: str
    ) -> None:
        for name, a, e in zip(
            ["top_scores", "top_indices", "is_from_fresh"],
            actual[:3],
            expected[:3],
            strict=True,
        ):
            self.assertTrue(torch.equal(a, e.to(a.device)), f"{name}, {msg}")
        self.assertCountEqual(list(actual[3].keys()), list(expected[3].keys()), msg)
        for key, value in expected[3].items():
            self.assertTrue(
                torch.equal(actual[3][key], value.to(actual[3][key].device)),
                f"key={key}, {msg}",
            )

    def _run(
        self,
        scores: torch.Tensor,
        indices: torch.Tensor,
        main_size: torch.Tensor,
        k: int,
        keys: list[str],
        list_data: list[torch.Tensor],
        kernel_version: int = 2,
    ) -> Outputs:
        return torch.ops.st.take_top_k_and_gather_from_unified_index(
            scores=scores,
            indices=indices,
            main_size=main_size,
            k=k,
            keys=keys,
            list_data=list_data,
            kernel_version=kernel_version,
        )

    def test_registered(self) -> None:
        self.assertTrue(
            hasattr(torch.ops.st, "take_top_k_and_gather_from_unified_index")
        )

    def test_matches_reference(self) -> None:
        keys = ["item_ids", "embeddings"]
        for device in self._devices():
            list_data = self._unified_tables(device)
            main_size = self._main_size(NUM_MAIN, device)
            for kernel_version in [1, 2]:
                for index_dtype in [torch.int32, torch.int64]:
                    scores, indices = self._unified_scores_and_indices(
                        device, index_dtype
                    )
                    for k in [3, 6, 20]:
                        self._assert_outputs_equal(
                            self._run(
                                scores,
                                indices,
                                main_size,
                                k,
                                keys,
                                list_data,
                                kernel_version,
                            ),
                            self._reference(
                                scores, indices, main_size, k, keys, list_data
                            ),
                            f"device={device}, kernel_version={kernel_version}, "
                            f"index_dtype={index_dtype}, k={k}",
                        )

    def test_parity_with_main_and_fresh_op(self) -> None:
        # The unified index is the split index with fresh rows shifted by the
        # main table size and every per-item table concatenated.
        keys = ["item_ids", "embeddings"]
        split_inputs = FreshIndexPostProcessingTest()
        for device in self._devices():
            for kernel_version in [1, 2]:
                for index_dtype in [torch.int32, torch.int64]:
                    (
                        main_scores,
                        fresh_scores,
                        main_indices,
                        fresh_indices,
                        main_item_ids,
                        fresh_item_ids,
                        main_embeddings,
                        fresh_embeddings,
                    ) = split_inputs._build_inputs(device, index_dtype)
                    num_main = main_item_ids.size(0)
                    list_main_data = [main_item_ids, main_embeddings]
                    list_fresh_data = [fresh_item_ids, fresh_embeddings]
                    unified_data = [
                        torch.cat([m, f])
                        for m, f in zip(list_main_data, list_fresh_data, strict=True)
                    ]
                    scores = torch.cat([main_scores, fresh_scores], dim=1)
                    indices = torch.cat([main_indices, fresh_indices + num_main], dim=1)
                    for k in [3, 9, 20]:
                        msg = (
                            f"device={device}, kernel_version={kernel_version}, "
                            f"index_dtype={index_dtype}, k={k}"
                        )
                        (
                            split_scores,
                            _,
                            split_is_from_fresh,
                            split_gathered,
                        ) = torch.ops.st.take_top_k_and_gather_from_main_and_fresh(
                            main_scores=main_scores,
                            fresh_scores=fresh_scores,
                            main_indices=main_indices,
                            fresh_indices=fresh_indices,
                            k=k,
                            keys=keys,
                            list_main_data=list_main_data,
                            list_fresh_data=list_fresh_data,
                            kernel_version=kernel_version,
                        )
                        top_scores, _, is_from_fresh, gathered = self._run(
                            scores,
                            indices,
                            self._main_size(num_main, device),
                            k,
                            keys,
                            unified_data,
                            kernel_version,
                        )
                        self.assertTrue(torch.equal(top_scores, split_scores), msg)
                        self.assertTrue(
                            torch.equal(is_from_fresh, split_is_from_fresh), msg
                        )
                        for key in keys:
                            self.assertTrue(
                                torch.equal(gathered[key], split_gathered[key]),
                                f"key={key}, {msg}",
                            )

    def test_sentinel_and_out_of_range_rows(self) -> None:
        num_rows = NUM_MAIN + NUM_FRESH
        for device in self._devices():
            item_ids = torch.arange(100, 100 + num_rows, device=device)
            scores = torch.tensor(
                [[0.9, 0.8, 0.7, NEG_INF]], dtype=torch.float32, device=device
            )
            indices = torch.tensor([[NUM_MAIN, num_rows, 3, -1]], device=device)
            top_scores, top_indices, is_from_fresh, gathered = self._run(
                scores,
                indices,
                self._main_size(NUM_MAIN, device),
                4,
                ["item_ids"],
                [item_ids],
            )
            msg = f"device={device}"
            self.assertTrue(torch.equal(top_scores, scores), msg)
            self.assertEqual(top_indices.tolist(), [[0, 1, 2, 3]], msg)
            self.assertEqual(is_from_fresh.dtype, torch.bool, msg)
            self.assertEqual(is_from_fresh.tolist(), [[True, True, False, False]], msg)
            # Rows outside `[0, N + C)` read row 0, matching the split op.
            self.assertEqual(
                gathered["item_ids"].tolist(), [100 + NUM_MAIN, 100, 103, 100], msg
            )

    def test_main_size_boundary(self) -> None:
        keys = ["item_ids"]
        k = 6
        cases = {
            "all_fresh": (0, [[True] * 5 + [False], [True] * 6]),
            "no_fresh_hits": (NUM_MAIN + NUM_FRESH, [[False] * 6, [False] * 6]),
        }
        for device in self._devices():
            list_data = self._unified_tables(device)[:1]
            scores, indices = self._unified_scores_and_indices(device, torch.int64)
            for name, (boundary, expected_fresh) in cases.items():
                main_size = self._main_size(boundary, device)
                _, _, is_from_fresh, gathered = self._run(
                    scores, indices, main_size, k, keys, list_data
                )
                ref = self._reference(scores, indices, main_size, k, keys, list_data)
                msg = f"case={name}, device={device}"
                self.assertEqual(is_from_fresh.tolist(), expected_fresh, msg)
                self.assertTrue(
                    torch.equal(gathered["item_ids"], ref[3]["item_ids"]), msg
                )

    def test_mixed_dtypes_and_non_contiguous_data(self) -> None:
        num_rows = NUM_MAIN + NUM_FRESH
        keys = ["i32", "f16", "f32_strided", "bf16_2d", "i64_2d"]
        for device in self._devices():
            list_data = [
                torch.arange(num_rows, dtype=torch.int32, device=device),
                torch.arange(num_rows, dtype=torch.float16, device=device),
                torch.randn(num_rows, 8, device=device)[:, 2:5],
                torch.randn(num_rows, 3, device=device).to(torch.bfloat16),
                torch.randint(0, 1000, (num_rows, 2), dtype=torch.int64, device=device),
            ]
            scores, indices = self._unified_scores_and_indices(device, torch.int32)
            main_size = self._main_size(NUM_MAIN, device)
            for kernel_version in [1, 2]:
                self._assert_outputs_equal(
                    self._run(
                        scores, indices, main_size, 4, keys, list_data, kernel_version
                    ),
                    self._reference(scores, indices, main_size, 4, keys, list_data),
                    f"device={device}, kernel_version={kernel_version}",
                )

    def test_empty_keys_and_zero_k(self) -> None:
        for device in self._devices():
            scores, indices = self._unified_scores_and_indices(device, torch.int64)
            main_size = self._main_size(NUM_MAIN, device)
            top_scores, _, is_from_fresh, gathered = self._run(
                scores, indices, main_size, 3, [], []
            )
            self.assertEqual(dict(gathered), {})
            self.assertEqual(tuple(top_scores.shape), (2, 3))
            self.assertEqual(tuple(is_from_fresh.shape), (2, 3))

            _, _, is_from_fresh, gathered = self._run(
                scores,
                indices,
                main_size,
                0,
                ["item_ids", "embeddings"],
                self._unified_tables(device),
            )
            self.assertEqual(tuple(is_from_fresh.shape), (2, 0))
            self.assertEqual(tuple(gathered["item_ids"].shape), (0,))
            self.assertEqual(tuple(gathered["embeddings"].shape), (0, 4))

    def test_invalid_inputs(self) -> None:
        for device in self._devices():
            scores, indices = self._unified_scores_and_indices(device, torch.int64)
            list_data = self._unified_tables(device)
            main_size = self._main_size(NUM_MAIN, device)
            cases = {
                "keys_data_mismatch": (scores, indices, main_size, ["a"], list_data),
                "main_size_two_elements": (
                    scores,
                    indices,
                    torch.tensor([NUM_MAIN, 0], device=device),
                    [],
                    [],
                ),
                "main_size_int32": (
                    scores,
                    indices,
                    main_size.to(torch.int32),
                    [],
                    [],
                ),
                "indices_shape_mismatch": (scores, indices[:, :3], main_size, [], []),
                "scores_1d": (scores[0], indices[0], main_size, [], []),
                "empty_data": (
                    scores,
                    indices,
                    main_size,
                    ["empty"],
                    [list_data[0][:0]],
                ),
                "data_3d": (
                    scores,
                    indices,
                    main_size,
                    ["3d"],
                    [list_data[1].reshape(-1, 2, 2)],
                ),
            }
            for name, (s, i, m, keys, data) in cases.items():
                with self.assertRaises(RuntimeError, msg=f"{name}, device={device}"):
                    self._run(s, i, m, 3, keys, data)

    @unittest.skipIf(not HAS_CUDA, "CUDA not available")
    def test_gpu_matches_cpu(self) -> None:
        keys = ["item_ids", "embeddings"]
        cpu = torch.device("cpu")
        gpu = torch.device("cuda")
        scores, indices = self._unified_scores_and_indices(cpu, torch.int64)
        for kernel_version in [1, 2]:
            self._assert_outputs_equal(
                self._run(
                    scores.to(gpu),
                    indices.to(gpu),
                    self._main_size(NUM_MAIN, gpu),
                    4,
                    keys,
                    self._unified_tables(gpu),
                    kernel_version,
                ),
                self._run(
                    scores,
                    indices,
                    self._main_size(NUM_MAIN, cpu),
                    4,
                    keys,
                    self._unified_tables(cpu),
                    kernel_version,
                ),
                f"kernel_version={kernel_version}",
            )

    @unittest.skipIf(not HAS_CUDA, "CUDA not available")
    def test_gpu_no_host_sync(self) -> None:
        device = torch.device("cuda")
        scores, indices = self._unified_scores_and_indices(device, torch.int64)
        list_data = self._unified_tables(device)
        main_size = self._main_size(NUM_MAIN, device)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            self._run(
                scores, indices, main_size, 4, ["item_ids", "embeddings"], list_data
            )
        finally:
            torch.cuda.set_sync_debug_mode("default")
