"""Geometry optimization and signed-voltage verification without archive data."""
# ruff: noqa: E402

import csv
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

EX = Path(__file__).resolve().parents[1] / "experiments"
sys.path.insert(0, str(EX))
from ascend_rank.fit import fit, loss_and_gradient, voltage_power
from ascend_rank.rescore import revisit, top_two
from power_domain.physical_weights import constrained, eigenfields, highpass


class RankFitTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1234)
        xyz = self.rng.normal(size=(18, 3)) * [5, 5, 0.1]
        self.w = highpass(xyz, 5)
        c, self.signs = eigenfields(self.w, 6)
        self.start = constrained(c, self.signs)

    def test_directional_derivative(self):
        x = self.start[1:].T.ravel()
        metric = (self.w + np.eye(len(self.w))) ** -2

        def objective(y):
            return loss_and_gradient(y, self.w, metric)

        grad = objective(x)[1]
        for _ in range(4):
            direction = self.rng.standard_normal(x.shape)
            h = 1e-6
            slope = (
                objective(x + h * direction)[0] - objective(x - h * direction)[0]
            ) / (2 * h)
            np.testing.assert_allclose(grad @ direction, slope, rtol=5e-7)

    def test_reduction_zero_diagonal_and_nonnegative(self):
        mask = self.w > 0
        for exponent in (0, 2):
            with self.subTest(exponent=exponent):
                c, signs, steps = fit(self.w, self.start[1:], exponent, maxiter=50)
                self.assertTrue(0 < steps <= 50)
                np.testing.assert_array_equal(signs, self.signs)
                self.assertEqual(c.shape, self.start.shape)

                def error(fields):
                    z = (fields.T * signs) @ fields
                    self.assertLess(np.max(abs(z.diagonal())), 1e-13)
                    self.assertGreaterEqual(z.min(), -1e-13)
                    return np.sum(((z - self.w)[mask]) ** 2 / self.w[mask] ** exponent)

                self.assertLess(error(c), error(self.start))

    def test_signed_voltages_include_mask_and_solar_template(self):
        c, signs, _ = fit(self.w, self.start[1:])
        z = (c.T * signs) @ c
        np.fill_diagonal(z, 0)

        def complex_array(shape):
            return self.rng.normal(size=shape) + 1j * self.rng.normal(size=shape)

        v = complex_array((37, 18, 2))
        a = complex_array((19, 18))
        model = complex_array((18, 2))
        v[:, ::4, 0] = 0
        v[:, ::6, 1] = 0
        active = abs(v).sum(0) > 0
        model *= active
        expected = np.zeros((len(a), 2))
        for h in (0, 1):
            n = active[:, h].sum()
            # Direct enumeration, independent of the signed decomposition.
            for i, j in zip(*np.nonzero(z)):
                corr = (v[:, i, h] * v[:, j, h].conj()).mean()
                corr -= model[i, h] * model[j, h].conj()
                expected[:, h] += (a[:, i] * a[:, j].conj() * z[i, j] * corr).real
            expected[:, h] *= n * (n - 1) / (active[:, h] @ z @ active[:, h])
            rerank = revisit(v[:, :, h], model[:, h], a, z)
            np.testing.assert_allclose(rerank, expected[:, h], atol=1e-11)
        for dtype, tol in ((np.complex128, 1e-11), (np.complex64, 1e-4)):
            power = voltage_power(v, a, model, c, signs, dtype)
            np.testing.assert_allclose(power, expected, atol=tol, rtol=tol)

    def test_candidates_separated_without_catalog(self):
        lm = np.column_stack((np.sin(np.deg2rad([0, 1, 2, 12, 22])), np.zeros(5)))
        image = np.array([2, 4, 3.8, 1, 1.5])
        np.testing.assert_array_equal(top_two(image, lm), [1, 4])
        with self.assertRaises(ValueError):
            top_two(image[:3], lm[:3])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            fit(self.w + np.eye(len(self.w)), self.start[1:])
        with self.assertRaises(ValueError):
            fit(self.w, self.start[1:, :-1])
        with self.assertRaises(ValueError):
            fit(self.w, np.zeros_like(self.start[1:]))
        with self.assertRaises(ValueError):
            fit(self.w, self.start[1:], metric=-self.w)
        with self.assertRaises(ValueError):
            voltage_power(
                np.zeros((3, 18, 2)),
                np.ones((4, 18)),
                np.zeros((18, 2)),
                self.start,
                self.signs,
            )


class RankEvidenceTests(unittest.TestCase):
    @staticmethod
    def rows(name):
        with (EX / "ascend_rank/results" / name).open() as f:
            return list(csv.DictReader(f))

    def test_input_hashes_are_specific_to_the_observation_window(self):
        with patch.object(sys, "path", [str(EX / "ascend_rank"), *sys.path]):
            from ascend_rank import study

        manifest = EX / "ascend_power/results/RUN.sha256"
        rebuilt = {
            name: digest
            for digest, name in (
                s.split(maxsplit=1) for s in manifest.read_text().splitlines()
            )
        }
        old = EX / "epic_compute/results"
        first = json.loads((old / "metadata.json").read_text())
        tail = json.loads((old / "tail_metadata.json").read_text())
        for pilot, filename, digest in [
            (True, "aavs2-all-32.npz", first["inputs"]["aavs2"]["sha256"]),
            (False, "aavs2-tail.npz", tail["input16"]["source"]),
        ]:
            with self.subTest(pilot=pilot):
                accepted = {digest, rebuilt["inputs/" + filename]}
                self.assertEqual(study.input_hashes(pilot), accepted)
                self.assertTrue(accepted.isdisjoint(study.input_hashes(not pilot)))
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    study.load(manifest, pilot)

    def test_held_out_table_and_summary(self):
        rows = self.rows("channels.csv")
        summary = self.rows("summary.csv")
        self.assertEqual(len(rows), 32 * 13)
        self.assertEqual(len(summary), 13)
        expected = {
            (str(k), mode)
            for k in (4, 8, 16)
            for mode in ("original", "absolute", "relative", "shared")
        }
        self.assertEqual(
            {(x["fields"], x["method"]) for x in summary}, expected | {("0", "full")}
        )
        for result in summary:
            group = [
                x
                for x in rows
                if (x["fields"], x["method"]) == (result["fields"], result["method"])
            ]
            self.assertEqual([int(x["channel"]) for x in group], list(range(32)))
            for p in ("xx", "yy", "mean"):
                errors = [float(x[p + "_l2"]) for x in group]
                self.assertAlmostEqual(np.median(errors), float(result[p + "_median"]))
                self.assertEqual(
                    sum(float(x[p + "_deg"]) < 3 for x in group),
                    int(result[p + "_hits"]),
                )
            self.assertAlmostEqual(
                max(float(x["mean_l2"]) for x in group), float(result["mean_max"])
            )
            if result["method"] != "full":
                self.assertLess(
                    max(float(x["voltage_fp32_over_sun"]) for x in group), 1e-4
                )
                self.assertLess(
                    max(float(x["voltage_fp64_over_sun"]) for x in group), 1e-11
                )

    def test_candidate_selection_matches_saved_powers(self):
        diagnostic = self.rows("rescore.csv")
        self.assertEqual([int(x["ch"]) for x in diagnostic], list(range(32)))
        for row in diagnostic:
            self.assertGreaterEqual(
                float(row["approx_first_over_sun"]),
                float(row["approx_second_over_sun"]),
            )
            winner = (
                "approx_winner"
                if float(row["exact_first_over_sun"])
                >= float(row["exact_second_over_sun"])
                else "approx_second"
            )
            self.assertEqual(row[winner], row["final_winner"])
            self.assertLess(float(row["max_error_over_sun"]), 1e-11)


if __name__ == "__main__":
    unittest.main()
