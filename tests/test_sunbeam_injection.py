"""CPU checks for the four real-voltage injection branches."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sunbeam"))
import injection as inj


class InjectionTests(unittest.TestCase):
    def test_chunked_cross_moments_keep_waveform_power_and_phase(self):
        rng = np.random.default_rng(193)
        x = rng.normal(size=(4111, 8)) + 1j * rng.normal(size=(4111, 8))
        c, u, q = inj.moments(x, 5, np.random.default_rng(121))
        re, im = np.random.default_rng(121).normal(size=(4111, 5, 2)).transpose(2, 0, 1)
        waves = (re + 1j * im) / np.sqrt(2)
        np.testing.assert_allclose(c, x.T @ x.conj() / len(x), atol=1e-12)
        np.testing.assert_allclose(u, x.T @ waves.conj() / len(x), atol=1e-12)
        np.testing.assert_allclose(q, np.mean(abs(waves) ** 2, axis=0), atol=1e-12)

    def test_every_plane_matches_direct_voltage_injection_with_missing_feeds(self):
        rng = np.random.default_rng(123)
        x = rng.normal(size=(37, 9)) + 1j * rng.normal(size=(37, 9))
        valid = np.array([True, False, True, True, True, True, False, True, True])
        x[:, ~valid] = 0
        n = valid.sum()
        sun = np.exp(1j * rng.normal(size=9))
        signal = valid * sun.conj()
        x += 1.3 * signal
        field = np.exp(1j * rng.normal(size=(13, 9)))
        b = np.exp(1j * rng.normal(size=(9, 4))) * valid[:, None]
        b[:, 0] = signal
        c, u, q = inj.moments(x, 4, np.random.default_rng(322))
        g = np.random.default_rng(322).normal(size=(37, 4, 2))
        s = (g[..., 0] + 1j * g[..., 1]) / np.sqrt(2)
        powers = np.array([0.0, 0.16, 1.73])

        def dirty(v):
            autos = np.sum(abs(v) ** 2, axis=1)
            return np.mean(abs(v @ field.T) ** 2 - autos[:, None], axis=0)

        tags = np.array([0, 0, 0, 1, 1, 2, 2, 3, 3])
        cross = (tags[:, None] != tags[None, :]) & valid[:, None] & valid[None, :]

        def directly_weighted(y):
            matrix = (y.T @ y.conj() / len(y)) * cross
            return ((field @ matrix) * field.conj()).sum(1).real

        series = list(inj.planes(c, u, q, b, sun, field, powers, tags))
        self.assertEqual(len(series), len(powers))
        for power, shots in zip(powers, series):
            for j in range(4):
                y = x + np.sqrt(power) * s[:, j, None] * b[:, j]
                z = y @ sun
                alpha = np.mean(abs(z) ** 2 - np.sum(abs(y) ** 2, axis=1)) / (
                    n * (n - 1)
                )
                truth = {
                    "raw": dirty(y),
                    "subtract": dirty(y) - max(0, alpha) * dirty(signal[None]),
                    "null": dirty(y - z[:, None] * signal / n),
                    "quadrant": (
                        directly_weighted(y)
                        - max(0, alpha) * directly_weighted(signal[None])
                    )
                    * (n * (n - 1) / cross.sum()),
                }
                for key, ref in truth.items():
                    np.testing.assert_allclose(
                        shots[key][:, j], ref, rtol=1e-12, atol=1e-12
                    )

    def test_negative_cross_power_cannot_add_a_solar_template(self):
        x = np.eye(3, dtype=complex) - np.ones((3, 3)) / 3
        c, u, q = inj.moments(x, 2, np.random.default_rng(1))
        b = np.ones((3, 2), complex)
        out = next(
            inj.planes(c, u, q, b, np.ones(3), np.ones((1, 3)), [0.0], np.arange(3))
        )
        np.testing.assert_allclose(out["subtract"], out["raw"])

    def test_quadrants_use_all_stands_for_centering(self):
        xyz = np.array(
            [[2.0, 6.0, 0.0], [3.0, 5.0, 0.0], [0.0, 4.0, 0.0], [1.0, 3.0, 0.0]]
        )
        ids = inj.quadrants(xyz)
        np.testing.assert_array_equal(
            ids[:, None] == ids[None, :],
            [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]],
        )

    def test_positions_are_continuous_and_inside_the_sky_mask(self):
        t = 1574481585.1157792
        sun = inj.targets(t)[0]
        lm = inj.sources(t, sun, 256, np.random.default_rng(2026))
        b = np.abs(inj.positions(lm, t).galactic.b.deg)
        self.assertEqual(len(np.unique(lm, axis=0)), 256)
        self.assertTrue(np.all(inj.separation(lm, sun) >= 10))
        self.assertTrue(np.all(b >= 12))
        self.assertTrue(np.all(inj.separation(lm, [0, 0]) <= 55))
        self.assertFalse(
            np.any(
                np.isclose(
                    lm * 256 * inj.SPACING,
                    np.round(lm * 256 * inj.SPACING),
                    rtol=0,
                    atol=1e-10,
                )
            )
        )

    def test_recovery_excludes_union_of_zero_power_hits_and_records_switches(self):
        trials = []
        for method, hit in {
            "raw": (1, 0, 1, 0, 0),
            "subtract": (0, 1, 0, 1, 1),
            "null": (1, 0, 1, 1, 0),
        }.items():
            for j in range(5):
                base = int(
                    (method == "raw" and j == 0) or (method == "null" and j == 1)
                )
                for frac, h in [(0.0, base), (0.01, hit[j])]:
                    trials.append(
                        dict(
                            station="test",
                            method=method,
                            trial=j,
                            fraction=frac,
                            hit=h,
                            offset=1 if h else 20,
                            transfer=1.0 if frac else None,
                        )
                    )
        report = inj.summarize(trials, np.random.default_rng(9))
        row = next(
            r for r in report if r["method"] == "subtract" and r["fraction"] == 0.01
        )
        self.assertEqual((row["n"], row["eligible"], row["recovered"]), (5, 3, 2))
        self.assertEqual((row["gain"], row["loss"]), (2, 1))
        self.assertAlmostEqual(row["delta"], 1 / 3)
        self.assertAlmostEqual(row["rate"], 2 / 3)
        self.assertTrue(all(r["eligible"] == int(r["trial"] >= 2) for r in trials))

    def test_peak_search_does_not_see_true_direction_diagnostics(self):
        lm = np.array([[0.4, 0], [0.6, 0]])
        src = np.array([[0.399, 0.002], [0.6, -0.001]])
        images = np.array([[1.0, 6.0], [8.0, 2.0], [1000.0, 1000.0], [1000.0, 1000.0]])
        peaks, errors, scores, forced = inj.measure(images, lm, src)
        np.testing.assert_array_equal(peaks, lm[[1, 0]])
        np.testing.assert_array_equal(scores, [8.0, 6.0])
        np.testing.assert_array_equal(forced, [1000.0, 1000.0])
        self.assertTrue(np.all(errors > 10))

    def test_pipeline_baseline_and_power_scaling_from_calibrated_inputs(self):
        t = 1574481585.1157792
        rng = np.random.default_rng(15)
        xyz = rng.uniform(-7.0, 7.0, (16, 3))
        sun = inj.exact_field(xyz, inj.targets(t)[0][None])[0]
        v = rng.normal(size=(50, 16, 2)) + 1j * rng.normal(size=(50, 16, 2))
        v += sun.conj()[None, :, None] * np.array([2.0, 1.5])
        v[:, :3, 0] = 0
        v[:, 1:3, 1] = 0
        ref = np.array([x.T @ x.conj() / len(x) for x in v.transpose(2, 0, 1)])
        rows, summary, meta = inj.experiment("EDA2", xyz, t, v, ref, 8)
        self.assertEqual(len(rows), 8 * 10 * 4)
        self.assertEqual(len(summary), 40)
        self.assertEqual(meta["feeds"], [13, 14])
        self.assertEqual(meta["directions"], 17182)
        pairs = np.array([13 * 12, 14 * 13])
        auto = np.sum(abs(v) ** 2, axis=1)
        sun_power = np.mean(abs(np.einsum("tnp,n->tp", v, sun)) ** 2 - auto, axis=0)
        p0 = (sun_power / pairs).mean()
        self.assertAlmostEqual(meta["p0"], p0, places=11)
        base = [r for r in rows if r["fraction"] == 0 and r["method"] == "raw"]
        self.assertEqual(len(set((r["peak_l"], r["peak_m"]) for r in base)), 1)
        self.assertTrue(all(r["transfer"] is None for r in base))
        for r in rows:
            self.assertEqual(r["hit"], int(r["offset"] < 3.0))
            if r["fraction"] > 0.0:
                self.assertTrue(np.isfinite(r["transfer"]))
        # First trial rechecked via explicit synthesis in each hand, independent of moment updates.
        first = next(
            r
            for r in rows
            if r["trial"] == 0 and r["fraction"] == 0.08 and r["method"] == "raw"
        )
        steer = inj.exact_field(xyz, np.array([[first["l"], first["m"]]]))[0]
        values = []
        for pol in range(2):
            x = v[:, :, pol]
            g = np.random.default_rng([20261223, 0, pol + 1]).normal(
                size=(len(v), 8, 2)
            )
            s = (g[:, 0, 0] + 1j * g[:, 0, 1]) / np.sqrt(2)

            def response(y):
                return np.mean(abs(y @ steer) ** 2 - np.sum(abs(y) ** 2, axis=1))

            vp = x + np.sqrt(p0 * 0.08) * s[:, None] * steer.conj() * np.any(
                x != 0, axis=0
            )
            values.append(response(vp) - response(x))
        self.assertAlmostEqual(
            first["transfer"], sum(values) / (0.08 * p0 * pairs.sum()), places=10
        )


if __name__ == "__main__":
    unittest.main()
