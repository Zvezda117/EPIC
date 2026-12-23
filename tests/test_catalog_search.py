"""CPU checks for simultaneous signal injection, spherical peak ranking and scoring."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/catalog_search")
)
import peak_search as search


class FieldTests(unittest.TestCase):
    def test_multi_injection_keeps_source_cross_terms_and_reestimates_sun(self):
        rng = np.random.default_rng(2)
        t = 31
        x = rng.normal(size=(t, 11)) + 1j * rng.normal(size=(t, 11))
        x[:, 0] = 0
        active = np.any(x != 0, axis=0)
        # Two distinct source directions, different powers, three scenes.
        b = np.exp(1j * rng.normal(size=(3, 2, 11))) * active
        b[:, 1] *= 1.8
        a = np.exp(1j * rng.normal(size=(20, 11)))
        sun = a[-1]
        x += sun.conj() * active
        tags = np.array([0, 0, 1, 1, 2, 2, 3, 3, 0, 1, 2])
        c, u, q = search.moments(x, b.shape[:2], np.random.default_rng(9))
        s = np.random.default_rng(9).standard_normal((t, 3, 2, 2))
        s = (s[..., 0] + 1j * s[..., 1]) / np.sqrt(2)
        n = active.sum()
        for subtract in [False, True]:
            maps = search.project(c, u, q, b, a, tags, subtract)
            for j in range(4):
                y = x if not j else x + s[:, j - 1] @ b[j - 1]
                psf = sun.conj() * active
                alpha = max(
                    0.0,
                    np.mean(abs(y @ sun) ** 2 - (abs(y) ** 2).sum(1)) / (n * (n - 1)),
                )
                cm = y.T @ y.conj() / t - subtract * alpha * np.outer(psf, psf.conj())
                for k, keep in enumerate(
                    [~np.eye(11, dtype=bool), tags[:, None] != tags[None, :]]
                ):
                    keep = keep & active[:, None] & active[None, :]
                    ref = ((a @ (cm * keep)) * a.conj()).sum(1).real * (
                        n * (n - 1) / keep.sum()
                    )
                    np.testing.assert_allclose(
                        maps[k, j],
                        ref[:-1] if subtract else ref,
                        rtol=1e-12,
                        atol=1e-12,
                    )

    def test_offgrid_sources_keep_spherical_gaps_and_clear_masks(self):
        avoid = np.array([[0.2, 0.2], [-0.3, 0.15]])
        src, p = search.draw(avoid, 64, np.random.default_rng(33))
        self.assertEqual(src.shape, (64, 5, 2))
        self.assertTrue(np.all(np.sort(p, axis=1) == [1, 2, 3, 4, 6]))
        self.assertTrue(np.all(search.separation(src, [0, 0]) <= 53.5))
        self.assertTrue(np.all(search.separation(src[:, :, None, :], avoid) >= 11.5))
        d = search.separation(src[:, :, None, :], src[:, None, :, :])
        self.assertTrue(np.all(d + 10 * np.eye(5) >= 6))

    def test_annulus_is_angular_and_only_uses_unmasked_neighbors(self):
        grid = search.Field(np.array([[0.2, -0.1]]))
        j = 1234
        d = search.separation(grid.lm, grid.lm[j])
        keep = (d >= 4) & (d <= 8)
        values = np.random.default_rng(43).normal(size=len(d))
        median = np.median(values[keep])
        m, s = grid.background(values, [j])
        self.assertAlmostEqual(m[0], median)
        self.assertAlmostEqual(s[0], 1.4826 * np.median(abs(values[keep] - median)))
        self.assertTrue(np.all(search.separation(grid.lm, [0.2, -0.1]) >= 10))

    def test_peak_extraction_rejects_mask_edges_and_suppresses_close_peaks(self):
        grid = search.Field(np.array([[0.3, 0.2]]))
        y = np.random.default_rng(107).normal(size=len(grid.lm))
        targets = np.array([[0.0, 0.0], [0.03, 0.0], [-0.25, 0.12], [0.0, -0.38]])
        idx = np.argmax(search.vectors(targets) @ grid.vec.T, axis=1)
        y[idx] = [20, 18, 14, 16]
        border = np.flatnonzero(~grid.interior)[0]
        y[border] = 99
        top = grid.rank(y)["height"]
        np.testing.assert_array_equal(top["ix"][:3], idx[[0, 3, 2]])
        pts = grid.lm[top["ix"]]
        self.assertTrue(
            np.all(search.separation(pts[:, None, :], pts) + 4 * np.eye(len(pts)) >= 3)
        )

    def test_changing_background_reorders_the_same_local_maxima(self):
        grid = search.Field(np.array([[0.3, 0.2]]))
        y = np.random.default_rng(71).normal(size=len(grid.lm))
        high = np.linalg.norm(grid.lm - [-0.3, 0.1], axis=1) < 0.25
        y[high] += 10
        idx = np.argmax(
            search.vectors([[-0.3, 0.1], [0.4, -0.15]]) @ grid.vec.T, axis=1
        )
        y[idx] = [19, 14]
        ranks = grid.rank(y)
        self.assertEqual(ranks["height"]["ix"][0], idx[0])
        self.assertEqual(ranks["contrast"]["ix"][0], idx[1])


class CatalogTests(unittest.TestCase):
    def test_one_to_one_matches_and_misses(self):
        from catalog_study import nearest

        source = np.array([[0.2, 0.3], [-0.4, 0.0], [0.4, 0.1]])
        pos = np.array([[0.401, 0.1], [0.205, 0.31], [0.6, 0.2]])
        ids, dist = nearest(pos, source)
        np.testing.assert_array_equal(ids, [2, 0, -1])
        self.assertGreater(dist[-1], 1.5)
        with self.assertRaises(ValueError):
            nearest(np.vstack([pos, pos[0]]), source)

    def test_budget_removes_preexisting_from_recall_and_splits_spare_slots(self):
        from catalog_study import summarize

        nscene = 3
        levels = np.tile(search.LEVELS, (nscene, 1))
        old = np.zeros_like(levels, bool)
        old[:, 0] = True
        rank = {}
        repeated = {}
        for w in search.WEIGHTS:
            for score in search.SCORES:
                rank[w, score] = np.tile([1, 0, 2, 6, 4], (nscene, 1))
                repeated[w, score] = np.tile(
                    [1, 0, 4, 0, 5, 0, 3, 0, 0, 0], (nscene, 1)
                )
        rank["quadrant", "local"] = np.tile([1, 3, 2, 0, 4], (nscene, 1))
        summary, by_level, paired = summarize(
            "demo", levels, old, rank, repeated, np.random.default_rng(2)
        )

        def pick(r):
            return r["weight"] == "quadrant" and r["score"] == "local" and r["k"] == 5

        row = next(r for r in summary if pick(r))
        self.assertEqual(
            (row["eligible"], row["recovered"], row["coincident"]), (12, 9, 3)
        )
        self.assertEqual(
            (row["candidates"], row["recurrent"], row["other"]), (15, 3, 0)
        )
        self.assertAlmostEqual(row["new_fraction"], 0.6)
        self.assertAlmostEqual(row["rate"], 0.75)
        hit = next(r for r in by_level if pick(r) and r["level"] == 2)
        self.assertEqual((hit["eligible"], hit["recovered"]), (3, 3))
        diff = next(r for r in paired if pick(r) and r["reference"] == "full-height")
        self.assertEqual((diff["gain"], diff["loss"]), (3, 0))
        self.assertAlmostEqual(diff["delta"], 0.25)
        self.assertAlmostEqual(diff["lo"], 0.25)

    def test_simulated_frame_is_consistent_with_example_and_candidate_table(self):
        from catalog_study import process

        rng = np.random.default_rng(890)
        xyz = rng.normal(size=(14, 3)) * 5
        v = rng.normal(size=(64, 14, 2)) + 1j * rng.normal(size=(64, 14, 2))
        v[:, 0, 0] = 0
        avoid = np.array([[0.1, 0.1]])
        a = search.vectors(avoid)[0] - [0.0, 0.0, 1.0]
        v[:, 1:] += np.exp(-2j * np.pi * (xyz[1:] @ a))[:, None]
        tables, meta, example = process("AAVS2", 1, avoid, [(xyz, v)], 3)
        self.assertEqual(len(tables["truth"]), 3 * 5 * 6)
        self.assertEqual(len(tables["peaks"]), 4 * 6 * 10)
        self.assertEqual(len(tables["summary"]), 18)
        self.assertEqual(example["image"].shape, (2, len(example["lm"])))
        self.assertGreater(meta["scale"], 0)
        self.assertTrue(np.isfinite(example["image"]).all())
        for k, w in enumerate(search.WEIGHTS):
            rows = [
                r
                for r in tables["peaks"]
                if r["weight"] == w
                and r["scene"] == example["scene"]
                and r["score"] == "height"
            ]
            np.testing.assert_array_equal(
                example["peak_ix"][k, 0], [r["ix"] for r in rows]
            )
            np.testing.assert_allclose(
                example["image"][k, example["peak_ix"][k, 0]],
                [r["height"] for r in rows],
            )


if __name__ == "__main__":
    unittest.main()
