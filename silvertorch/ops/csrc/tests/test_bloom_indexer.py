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

"""Tests for bloom_index_build op -- CPU and GPU cross-validated."""

import unittest
from typing import Any

import silvertorch.ops._load_ops  # noqa: F401
import torch

# @oss-disable[end= ]: torch.ops.load_library("//silvertorch/oss/ops/csrc:bloom_indexer")
# @oss-disable[end= ]: torch.ops.load_library("//silvertorch/oss/ops/csrc:bloom_indexer_gpu")

HAS_CUDA = torch.cuda.is_available()
COL_BUNDLE_SIZE = 32


def _make_simple_features(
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


class TestBloomIndexer(unittest.TestCase):
    """Each test builds on CPU and verifies, then on GPU and verifies,
    then asserts CPU == GPU."""

    def _build_on_device(
        self,
        device: str,
        feature_ids: torch.Tensor,
        feature_offsets: torch.Tensor,
        feature_values: torch.Tensor,
        b_multiplier: float,
        k: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ops.st.bloom_index_build(
            feature_ids.to(device),
            feature_offsets.to(device),
            feature_values.to(device),
            b_multiplier,
            k,
        )

    def _verify_basic_properties(
        self,
        bloom_index: torch.Tensor,
        bundle_b_offsets: torch.Tensor,
        device: str,
    ) -> None:
        self.assertEqual(bloom_index.dtype, torch.long)
        self.assertEqual(bloom_index.dim(), 1)
        self.assertGreater(bloom_index.numel(), 0)
        self.assertEqual(bundle_b_offsets.dtype, torch.long)
        self.assertEqual(bundle_b_offsets.dim(), 1)
        self.assertEqual(bundle_b_offsets[0].item(), 0, f"[{device}]")
        self.assertGreater(bundle_b_offsets[-1].item(), 0, f"[{device}]")

    def _run_and_compare(
        self,
        feature_ids: torch.Tensor,
        feature_offsets: torch.Tensor,
        feature_values: torch.Tensor,
        b_multiplier: float = 2.0,
        k: int = 7,
    ) -> None:
        bloom_cpu, offsets_cpu = self._build_on_device(
            "cpu", feature_ids, feature_offsets, feature_values, b_multiplier, k
        )
        self._verify_basic_properties(bloom_cpu, offsets_cpu, "cpu")

        if HAS_CUDA:
            bloom_gpu, offsets_gpu = self._build_on_device(
                "cuda",
                feature_ids,
                feature_offsets,
                feature_values,
                b_multiplier,
                k,
            )
            self._verify_basic_properties(bloom_gpu, offsets_gpu, "cuda")
            torch.testing.assert_close(
                bloom_cpu, bloom_gpu.cpu(), msg=lambda m: f"bloom_index mismatch: {m}"
            )
            torch.testing.assert_close(
                offsets_cpu,
                offsets_gpu.cpu(),
                msg=lambda m: f"bundle_b_offsets mismatch: {m}",
            )

    def test_build_basic(self) -> None:
        feature_ids, feature_offsets, feature_values = _make_simple_features(10, 3)
        self._run_and_compare(feature_ids, feature_offsets, feature_values)

    def test_build_single_doc(self) -> None:
        feature_ids = torch.tensor([0], dtype=torch.int32)
        feature_offsets = torch.tensor([0, 1], dtype=torch.long)
        feature_values = torch.tensor([42], dtype=torch.long)
        self._run_and_compare(feature_ids, feature_offsets, feature_values, k=3)

    def test_build_many_docs(self) -> None:
        """Enough documents to span multiple column bundles."""
        num_docs = COL_BUNDLE_SIZE * 64 * 2 + 10
        feature_ids = torch.tensor([0], dtype=torch.int32)
        feature_offsets = torch.zeros(num_docs + 1, dtype=torch.long)
        for i in range(num_docs):
            feature_offsets[i + 1] = i + 1
        feature_values = torch.arange(num_docs, dtype=torch.long)

        bloom_cpu, offsets_cpu = self._build_on_device(
            "cpu", feature_ids, feature_offsets, feature_values, 2.0, 3
        )
        self.assertGreater(offsets_cpu.numel(), 2, "[cpu] should have multiple bundles")

        if HAS_CUDA:
            bloom_gpu, offsets_gpu = self._build_on_device(
                "cuda", feature_ids, feature_offsets, feature_values, 2.0, 3
            )
            self.assertGreater(
                offsets_gpu.numel(), 2, "[cuda] should have multiple bundles"
            )
            torch.testing.assert_close(bloom_cpu, bloom_gpu.cpu())
            torch.testing.assert_close(offsets_cpu, offsets_gpu.cpu())

    def test_build_different_k(self) -> None:
        feature_ids, feature_offsets, feature_values = _make_simple_features(5, 2)
        for k in [1, 3, 7, 10]:
            self._run_and_compare(feature_ids, feature_offsets, feature_values, k=k)


# ---------------------------------------------------------------------------
# Fresh region: unified [N + C] doc space with an in-place updated tail.
# ---------------------------------------------------------------------------

DOCS_PER_COLUMN = 64
DOCS_PER_BUNDLE = DOCS_PER_COLUMN * COL_BUNDLE_SIZE
_U64 = (1 << 64) - 1

# A doc is a list (one entry per feature id) of value lists.
Doc = list[list[int]]


def _rotl64(x: int, r: int) -> int:
    return ((x << r) | (x >> (64 - r))) & _U64


def _fmix64(h: int) -> int:
    h ^= h >> 33
    h = (h * 0xFF51AFD7ED558CCD) & _U64
    h ^= h >> 33
    h = (h * 0xC4CEB9FE1A85EC53) & _U64
    h ^= h >> 33
    return h


def _murmur_hash3_2x64(x: int, y: int, seed: int) -> int:
    c1 = 0x87C37B91114253D5
    c2 = 0x4CF5AD432745937F
    h1 = h2 = seed
    k1 = _rotl64((x & _U64) * c1 & _U64, 31) * c2 & _U64
    h1 ^= k1
    h1 = (_rotl64(h1, 27) + h2) & _U64
    h1 = (h1 * 5 + 0x52DCE729) & _U64
    k2 = _rotl64((y & _U64) * c2 & _U64, 33) * c1 & _U64
    h2 ^= k2
    h2 = (_rotl64(h2, 31) + h1) & _U64
    h2 = (h2 * 5 + 0x38495AB5) & _U64
    h1 ^= 16
    h2 ^= 16
    h1 = (h1 + h2) & _U64
    h2 = (h2 + h1) & _U64
    h1 = _fmix64(h1)
    h2 = _fmix64(h2)
    h1 = (h1 + h2) & _U64
    h2 = (h2 + h1) & _U64
    return h1 ^ h2


def _bit_positions(feature_id: int, value: int, b: int, k: int) -> list[int]:
    positions: list[int] = []
    seed = 0
    while len(positions) < k:
        p = _murmur_hash3_2x64(feature_id, value, seed) % b
        seed += 1
        if p not in positions:
            positions.append(p)
    return positions


def _to_int64(words: list[int]) -> torch.Tensor:
    return torch.tensor(
        [w - (1 << 64) if w >> 63 else w for w in words], dtype=torch.long
    )


def _reference_index(
    rows: dict[int, Doc],
    feature_ids: list[int],
    b_offsets: list[int],
    k: int,
) -> torch.Tensor:
    """Bloom index with the given bundle layout and docs placed at `rows`."""
    words = [0] * (b_offsets[-1] * COL_BUNDLE_SIZE)
    for row, doc in rows.items():
        bundle = row // DOCS_PER_BUNDLE
        b = b_offsets[bundle + 1] - b_offsets[bundle]
        base = (
            b_offsets[bundle] * COL_BUNDLE_SIZE
            + (row // DOCS_PER_COLUMN) % COL_BUNDLE_SIZE
        )
        bit = 1 << (63 - row % DOCS_PER_COLUMN)
        for feature_id, values in zip(feature_ids, doc):
            for value in values:
                for p in _bit_positions(feature_id, value, b, k):
                    words[base + p * COL_BUNDLE_SIZE] |= bit
    return _to_int64(words)


def _doc_range_word_masks(b_offsets: list[int], start: int, end: int) -> torch.Tensor:
    """Per bloom word, the bits that belong to docs [start, end)."""
    masks = [0] * (b_offsets[-1] * COL_BUNDLE_SIZE)
    for bundle in range(len(b_offsets) - 1):
        for col_in_bundle in range(COL_BUNDLE_SIZE):
            column_start = (bundle * COL_BUNDLE_SIZE + col_in_bundle) * DOCS_PER_COLUMN
            mask = 0
            for i in range(DOCS_PER_COLUMN):
                if start <= column_start + i < end:
                    mask |= 1 << (63 - i)
            for p in range(b_offsets[bundle], b_offsets[bundle + 1]):
                masks[p * COL_BUNDLE_SIZE + col_in_bundle] = mask
    return _to_int64(masks)


def _random_docs(num_docs: int, num_features: int, seed: int) -> list[Doc]:
    gen = torch.Generator().manual_seed(seed)
    counts = torch.randint(0, 3, (num_docs, num_features), generator=gen).tolist()
    values = torch.randint(
        -(10**12), 10**12, (num_docs, num_features, 2), generator=gen
    ).tolist()
    return [
        [values[d][f][: counts[d][f]] for f in range(num_features)]
        for d in range(num_docs)
    ]


def _encode(docs: list[Doc], num_features: int) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = [0]
    values: list[int] = []
    for doc in docs:
        for f in range(num_features):
            values.extend(doc[f])
            offsets.append(len(values))
    return (
        torch.tensor(offsets, dtype=torch.long),
        torch.tensor(values, dtype=torch.long),
    )


class TestBloomIndexFreshRegion(unittest.TestCase):
    """bloom_index_build(fresh_capacity=C) + bloom_index_fresh_region_update.

    Results are checked against an independent Python model of the bloom
    layout, on CPU and (when available) CUDA.
    """

    NUM_FEATURES = 3
    K = 7
    B_MULTIPLIER = 2.0

    def setUp(self) -> None:
        self.feature_ids = torch.arange(10, 10 + self.NUM_FEATURES, dtype=torch.int32)
        self.devices = ["cpu"] + (["cuda"] if HAS_CUDA else [])

    def _build(
        self,
        docs: list[Doc],
        capacity: int,
        device: str,
        fresh_max_feature_count: int = -1,
        fast_build: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        offsets, values = _encode(docs, self.NUM_FEATURES)
        return torch.ops.st.bloom_index_build(
            self.feature_ids.to(device),
            offsets.to(device),
            values.to(device),
            self.B_MULTIPLIER,
            self.K,
            fast_build,
            capacity,
            fresh_max_feature_count,
        )

    def _update(
        self,
        bloom_index: torch.Tensor,
        b_offsets: torch.Tensor,
        docs: list[Doc],
        region_start: int,
        capacity: int,
        dest_rows: list[int] | None = None,
        k: int | None = None,
    ) -> None:
        device = bloom_index.device
        offsets, values = _encode(docs, self.NUM_FEATURES)
        torch.ops.st.bloom_index_fresh_region_update(
            bloom_index,
            b_offsets,
            self.feature_ids.to(device),
            offsets.to(device),
            values.to(device),
            region_start,
            capacity,
            self.K if k is None else k,
            None
            if dest_rows is None
            else torch.tensor(dest_rows, dtype=torch.long, device=device),
        )

    def _reference(self, rows: dict[int, Doc], b_offsets: torch.Tensor) -> torch.Tensor:
        return _reference_index(
            rows, self.feature_ids.tolist(), b_offsets.cpu().tolist(), self.K
        )

    def test_build_with_fresh_capacity_layout(self) -> None:
        for main_count, capacity in [(2100, 2200), (DOCS_PER_BUNDLE, 64), (70, 3000)]:
            main_docs = _random_docs(main_count, self.NUM_FEATURES, seed=main_count)
            main_max = max(sum(len(v) for v in doc) for doc in main_docs)
            fresh_b = int(main_max * self.K * self.B_MULTIPLIER)
            for device in self.devices:
                with self.subTest(main_count=main_count, device=device):
                    bloom_index, b_offsets = self._build(main_docs, capacity, device)
                    b_list = b_offsets.cpu().tolist()
                    self.assertEqual(
                        len(b_list) - 1,
                        -(-(main_count + capacity) // DOCS_PER_BUNDLE),
                    )
                    for bundle in range(main_count // DOCS_PER_BUNDLE, len(b_list) - 1):
                        self.assertGreaterEqual(
                            b_list[bundle + 1] - b_list[bundle], fresh_b
                        )
                    torch.testing.assert_close(
                        bloom_index.cpu(),
                        self._reference(dict(enumerate(main_docs)), b_offsets),
                    )

    def test_fast_build_with_fresh_capacity(self) -> None:
        main_docs = _random_docs(2100, self.NUM_FEATURES, seed=14)
        for device in self.devices:
            for capacity in [0, 2200]:
                with self.subTest(device=device, capacity=capacity):
                    bloom_index, b_offsets = self._build(
                        main_docs, capacity, device, fast_build=True
                    )
                    torch.testing.assert_close(
                        bloom_index.cpu(),
                        self._reference(dict(enumerate(main_docs)), b_offsets),
                    )

    def test_build_explicit_fresh_max_feature_count(self) -> None:
        main_docs = _random_docs(100, self.NUM_FEATURES, seed=1)
        for device in self.devices:
            _, b_offsets = self._build(
                main_docs, 3 * DOCS_PER_BUNDLE, device, fresh_max_feature_count=11
            )
            b_list = b_offsets.cpu().tolist()
            # Bundles 1.. hold no main doc, so their b is exactly the fresh b.
            for bundle in range(1, len(b_list) - 1):
                self.assertEqual(
                    b_list[bundle + 1] - b_list[bundle],
                    int(11 * self.K * self.B_MULTIPLIER),
                )

    def test_build_without_capacity_unchanged(self) -> None:
        main_docs = _random_docs(300, self.NUM_FEATURES, seed=2)
        offsets, values = _encode(main_docs, self.NUM_FEATURES)
        for device in self.devices:
            default = torch.ops.st.bloom_index_build(
                self.feature_ids.to(device),
                offsets.to(device),
                values.to(device),
                self.B_MULTIPLIER,
                self.K,
            )
            explicit = self._build(main_docs, 0, device)
            for a, b in zip(default, explicit):
                torch.testing.assert_close(a, b)
            torch.testing.assert_close(
                default[0].cpu(),
                self._reference(dict(enumerate(main_docs)), default[1]),
            )

    def test_repeated_updates_match_reference(self) -> None:
        """Grow, shrink, empty and fill the region; main bits never change."""
        capacity = 2200
        for main_count in [2100, 2 * DOCS_PER_COLUMN, 1]:
            main_docs = _random_docs(main_count, self.NUM_FEATURES, seed=main_count)
            for device in self.devices:
                bloom_index, b_offsets = self._build(main_docs, capacity, device)
                main_mask = _doc_range_word_masks(
                    b_offsets.cpu().tolist(), 0, main_count
                )
                main_bits = bloom_index.cpu() & main_mask
                for step, fresh_count in enumerate([300, 1, capacity, 0, 1500]):
                    with self.subTest(main_count=main_count, device=device, step=step):
                        fresh_docs = _random_docs(
                            fresh_count, self.NUM_FEATURES, seed=100 + step
                        )
                        self._update(
                            bloom_index, b_offsets, fresh_docs, main_count, capacity
                        )
                        rows = dict(enumerate(main_docs))
                        rows.update(
                            {main_count + i: doc for i, doc in enumerate(fresh_docs)}
                        )
                        torch.testing.assert_close(
                            bloom_index.cpu(), self._reference(rows, b_offsets)
                        )
                        torch.testing.assert_close(
                            bloom_index.cpu() & main_mask, main_bits
                        )

    def test_update_with_dest_rows(self) -> None:
        main_count, capacity = 2100, 2200
        main_docs = _random_docs(main_count, self.NUM_FEATURES, seed=3)
        fresh_docs = _random_docs(500, self.NUM_FEATURES, seed=4)
        perm = torch.randperm(
            len(fresh_docs), generator=torch.Generator().manual_seed(5)
        )
        dest_rows = (perm + main_count).tolist()
        results = []
        for device in self.devices:
            bloom_index, b_offsets = self._build(main_docs, capacity, device)
            self._update(
                bloom_index,
                b_offsets,
                _random_docs(capacity, self.NUM_FEATURES, seed=6),
                main_count,
                capacity,
            )
            self._update(
                bloom_index, b_offsets, fresh_docs, main_count, capacity, dest_rows
            )
            rows = dict(enumerate(main_docs))
            rows.update(dict(zip(dest_rows, fresh_docs)))
            torch.testing.assert_close(
                bloom_index.cpu(), self._reference(rows, b_offsets)
            )
            results.append(bloom_index.cpu())
        for other in results[1:]:
            torch.testing.assert_close(results[0], other)

    def test_full_region_matches_build_over_concatenated_docs(self) -> None:
        """With one value per feature everywhere and a full region, the layout
        equals a plain build over all N + C docs, so the indices are equal."""
        main_count, capacity = 2100, 2100
        gen = torch.Generator().manual_seed(7)
        all_values = torch.randint(
            0, 10**9, (main_count + capacity, self.NUM_FEATURES), generator=gen
        )
        docs = [[[v] for v in row] for row in all_values.tolist()]
        for device in self.devices:
            bloom_index, b_offsets = self._build(docs[:main_count], capacity, device)
            self._update(
                bloom_index, b_offsets, docs[main_count:], main_count, capacity
            )
            expected_index, expected_b_offsets = self._build(docs, 0, device)
            torch.testing.assert_close(b_offsets, expected_b_offsets)
            torch.testing.assert_close(bloom_index, expected_index)

    def test_invalid_arguments_leave_index_unchanged(self) -> None:
        main_count, capacity = 100, 200
        main_docs = _random_docs(main_count, self.NUM_FEATURES, seed=8)
        two_docs = _random_docs(2, self.NUM_FEATURES, seed=9)
        cases: dict[str, dict[str, Any]] = {
            "exceeds region_capacity": {
                "docs": _random_docs(3, self.NUM_FEATURES, seed=10),
                "capacity": 2,
            },
            "docs addressable": {"docs": two_docs, "capacity": 10**6},
            "region_start must be": {"docs": two_docs, "region_start": -1},
            "k must be": {"docs": two_docs, "k": 0},
            "dest_rows must lie": {
                "docs": two_docs,
                "dest_rows": [main_count, main_count + 2],
            },
            "duplicates": {"docs": two_docs, "dest_rows": [main_count, main_count]},
            "dest_rows size": {"docs": two_docs, "dest_rows": [main_count]},
        }
        for device in self.devices:
            bloom_index, b_offsets = self._build(main_docs, capacity, device)
            before = bloom_index.clone()
            for message, case in cases.items():
                with self.subTest(device=device, case=message):
                    with self.assertRaisesRegex(RuntimeError, message):
                        self._update(
                            bloom_index,
                            b_offsets,
                            case["docs"],
                            case.get("region_start", main_count),
                            case.get("capacity", capacity),
                            case.get("dest_rows"),
                            case.get("k"),
                        )
                    torch.testing.assert_close(bloom_index, before)
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                self._update(
                    bloom_index[:-1].clone(), b_offsets, two_docs, main_count, capacity
                )

    def test_update_rejects_region_without_capacity(self) -> None:
        # Docs of the second bundle are empty, so that bundle has b = 0.
        empty_doc: Doc = [[] for _ in range(self.NUM_FEATURES)]
        main_docs = (
            _random_docs(DOCS_PER_BUNDLE, self.NUM_FEATURES, seed=11)
            + [empty_doc] * DOCS_PER_BUNDLE
        )
        for device in self.devices:
            bloom_index, b_offsets = self._build(main_docs, 0, device)
            with self.assertRaisesRegex(
                RuntimeError, "build the index with fresh_capacity"
            ):
                self._update(
                    bloom_index,
                    b_offsets,
                    _random_docs(1, self.NUM_FEATURES, seed=12),
                    DOCS_PER_BUNDLE,
                    DOCS_PER_BUNDLE,
                )

    def test_build_rejects_invalid_fresh_args(self) -> None:
        main_docs = _random_docs(10, self.NUM_FEATURES, seed=13)
        for device in self.devices:
            with self.assertRaisesRegex(RuntimeError, "fresh_capacity must be"):
                self._build(main_docs, -1, device)
            with self.assertRaisesRegex(RuntimeError, "fresh_max_feature_count"):
                self._build(main_docs, 10, device, fresh_max_feature_count=0)
