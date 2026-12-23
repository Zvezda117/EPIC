"""Budget, matching, and physical re-scoring checks for the 910C study."""
# ruff: noqa: E402

import csv
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

EX = Path(__file__).resolve().parents[1] / "experiments"
sys.path.insert(0, str(EX))
from ascend_candidates.sparse import anchors, corrected
from ascend_candidates.metrics import (
    raw_tier,
    transition_counts,
    near,
    select,
    score_one,
    compare,
    trigger,
)


def line(angles):
    return np.column_stack((np.sin(np.deg2rad(angles)), np.zeros(len(angles))))


class SelectionTests(unittest.TestCase):
    def test_source_movements_are_paired_and_exclude_baseline_coincidences(self):
        peaks = line(np.arange(-50, 50, 10))[None]
        truth = line([-70, -10, 0, 40])[None]
        before = raw_tier(peaks, truth)
        after = raw_tier(peaks[:, ::-1], truth)
        np.testing.assert_array_equal(before, [[0, 2, 1, 1]])
        np.testing.assert_array_equal(after, [[0, 1, 2, 2]])
        table = transition_counts(before, after, np.array([[True, True, False, True]]))
        np.testing.assert_array_equal(table, [[1, 0, 0], [0, 0, 1], [0, 1, 0]])

    def test_review_is_restricted_to_original_pool(self):
        scores = np.zeros((10, 3))
        scores[:, 1] = np.arange(10)
        np.testing.assert_array_equal(select(scores, "center", 1), [1])
        np.testing.assert_array_equal(select(scores, "center", 5), [9, 8, 7, 6, 5])
        np.testing.assert_array_equal(select(scores, "ring", 5), np.arange(5))
        with self.assertRaises(ValueError):
            select(scores, "raw", 4)

    def test_sparse_ring_constant_residual(self):
        y, x = np.mgrid[0:6, 0:6]
        ix = (256 * y + x).ravel()
        v = np.column_stack([x.ravel(), y.ravel(), np.ones(len(ix))])
        n, w, total = anchors(v, ix, 2)
        self.assertEqual(total, 9)
        np.testing.assert_allclose(w.sum(1), 1)
        field = np.arange(len(ix)) * 0.27
        ids, j = np.unique(n.ravel(), return_inverse=True)
        expected = (8.0 - np.median(field)) / (
            1.4826 * np.median(abs(field - np.median(field)))
        )
        score = corrected(
            field, 10.5, field[ids] + 2.5, ids, np.arange(len(ix)), j.reshape(-1, 4), w
        )
        self.assertAlmostEqual(score, expected)
        with self.assertRaises(ValueError):
            anchors(v, ix, 20)

    def test_spherical_matching_and_one_to_one(self):
        np.testing.assert_array_equal(
            near(line([49, 5]), line([50.6, 4])), [[False, False], [False, True]]
        )
        with self.assertRaises(ValueError):
            near(line([-1, 1]), line([0]))
        with self.assertRaises(ValueError):
            near(line([0]), line([-1, 1]))

    def test_oracle_is_capped_and_excludes_coincidences(self):
        peaks = np.tile(line(np.arange(-40, 40, 8)), (2, 1, 1))
        ids = np.tile(np.arange(10), (2, 1))
        scores = np.zeros((2, 10, 3))
        scores[:, 1, 1] = 10
        truth = peaks[1:, :5]
        for review, hit in [("raw", 0), ("center", 1)]:
            summary, found, ranks = score_one(
                peaks,
                ids,
                scores,
                truth,
                np.array([[False, True, True, True, True]]),
                np.array([[1]]),
                review,
                1,
            )
            self.assertEqual(summary["hits"], hit)
            self.assertEqual(summary["all_hits"], 1)
            self.assertEqual(summary["unmatched"], 0)
            self.assertEqual(summary["ceiling"], 1)
            self.assertEqual(summary["lost_in_sort"], 1 - hit)
            self.assertEqual(summary["exact_overlap"], hit)
            self.assertEqual(summary["exact_in_pool"], 1)
            self.assertEqual(found.sum(), hit)
            self.assertEqual(ranks.sum(), 1)
        summary, _, _ = score_one(
            peaks, ids, scores, truth, np.ones((1, 5), bool), np.array([[1]]), "raw", 1
        )
        self.assertEqual(summary["within_pool"], 2)
        self.assertEqual(summary["ceiling"], 1)

    def test_boundary_only_uses_unrefined_scores(self):
        z = np.zeros((3, 10, 3))
        z[:, :, 0] = np.arange(10, 0, -1)
        z[0, 1, 0] = 9.9
        z[1, 5, 0] = 5.9
        z[:, :, 1:] = np.nan
        np.testing.assert_array_equal(trigger(z, 1, 0.02), [True, False, False])
        np.testing.assert_array_equal(trigger(z, 5, 0.02), [False, True, False])
        np.testing.assert_array_equal(trigger(z, 1, "always"), [True] * 3)
        np.testing.assert_array_equal(trigger(z, 1, "never"), [False] * 3)

    def test_paired_scene_bootstrap(self):
        a = np.array([[1, 1], [0, 0]], bool)
        b = np.array([[0, 1], [1, 0]], bool)
        eligible = np.array([[1, 1], [1, 0]], bool)
        report = compare(a, b, eligible, np.array([[0, 0], [1, 1]]))
        self.assertEqual(report["gain"], 1)
        self.assertEqual(report["loss"], 1)
        self.assertEqual(report["delta"], 0)
        self.assertAlmostEqual(report["lo"], -0.9625)
        self.assertAlmostEqual(report["hi"], 0.4625)


@unittest.skipUnless(importlib.util.find_spec("astropy"), "requires Astropy")
class PhysicalTests(unittest.TestCase):
    def test_solar_projection_and_explicit_ordered_pairs(self):
        sys.path.insert(0, str(EX / "ascend_candidates"))
        try:
            from scenes import exact_field, residual
            from search import selected
        finally:
            sys.path.remove(str(EX / "ascend_candidates"))
        rng = np.random.default_rng(3009)
        xyz = rng.normal(size=(11, 3))
        lm = line([-40, -12, 1, 30])
        sun = line([9])[0]
        active = np.ones(11, bool)
        active[:2] = False
        phasor = exact_field(xyz, sun[None])[0].conj() * active
        solar = np.outer(phasor, phasor.conj())
        np.testing.assert_allclose(
            residual(solar[None], xyz, sun, active), 0, atol=1e-12
        )
        x = (rng.normal(size=(13, 11)) + 1j * rng.normal(size=(13, 11))) * active
        cov = x.T @ x.conj() / len(x)
        c = np.triu(cov, 1) * 2
        actual = selected(xyz[None], c[None], lm)
        expected = (
            np.mean(abs(x @ exact_field(xyz, lm).T) ** 2, axis=0) - np.trace(cov).real
        )
        np.testing.assert_allclose(actual, expected, atol=1e-12)


RESULTS = EX / "ascend_candidates/results"


@unittest.skipUnless((RESULTS / "summary.csv").is_file(), "restore candidate summary")
class EvidenceTests(unittest.TestCase):
    @staticmethod
    def rows(filename):
        with (RESULTS / filename).open() as f:
            return list(csv.DictReader(f))

    def test_complete_and_bounded(self):
        summary = self.rows("summary.csv")
        self.assertEqual(len(summary), 9 * 8 * 2)
        groups = set()
        for row in summary:
            groups.add(
                (row["background"], row["mode"], row["method"], row["review"], row["k"])
            )
            self.assertEqual(
                int(row["all_hits"]) + int(row["unmatched"]), int(row["slots"])
            )
            self.assertEqual(
                int(row["ceiling"]), int(row["hits"]) + int(row["lost_in_sort"])
            )
            self.assertLessEqual(int(row["ceiling"]), int(row["slots"]))
            self.assertLessEqual(int(row["ceiling"]), int(row["within_pool"]))
            self.assertLessEqual(int(row["exact_set"]), int(row["exact_set_in_pool"]))
            self.assertLessEqual(int(row["recurrent"]), int(row["unmatched"]))
            if row["method"] == "exact":
                self.assertEqual(int(row["exact_set"]), 64)
        self.assertEqual(len(groups), len(summary))

    @unittest.skipUnless((RESULTS / "trigger.csv").is_file(), "restore trigger table")
    def test_gate_extremes(self):
        summary = {
            (r["background"], r["mode"], r["method"], r["k"], r["review"]): r
            for r in self.rows("summary.csv")
        }
        gates = self.rows("trigger.csv")
        self.assertEqual(len(gates), 9 * 2 * 2 * 6)
        for r in gates:
            if r["threshold"] in ("never", "always"):
                review = "raw" if r["threshold"] == "never" else "center"
                self.assertEqual(int(r["calls"]), 0 if review == "raw" else 64)
                key = (r["background"], r["mode"], r["method"], r["k"], review)
                self.assertEqual(r["hits"], summary[key]["hits"])
                self.assertEqual(r["exact_set"], summary[key]["exact_set"])


if __name__ == "__main__":
    unittest.main()
