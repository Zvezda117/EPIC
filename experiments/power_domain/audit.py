"""Summarize and check the recorded tables without CUDA or the voltage archives."""

import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def read(key):
    with (HERE / "results" / f"{key}.csv").open() as f:
        return list(csv.DictReader(f))


def check():
    d = read("reweight")
    h = read("height")

    def key(t):
        return t["station"], t["ch"], t["sigma"], t["hand"]

    baseline = {key(t): t for t in d if t["mode"] == "comp"}
    assert len(h) == len(baseline) == 210 and len(d) == 630
    for a in h:
        old = baseline[key(a)]
        np.testing.assert_allclose(
            [float(a[k]) for k in ["before", "search0", "exact0"]],
            [float(old[k]) for k in ["all", "search", "end_to_end"]],
            rtol=5e-5,
        )
        assert float(a["after"]) < float(a["before"])
        assert a["same_peak"] == old["identical"] == "1"
    for source in ["", "fine/"]:
        t = read(source + "transfer")
        lookup = read(source + "transfer_summary")
        assert len(lookup) == 21
        for r in lookup:
            group = [
                x for x in t if x["station"] == r["station"] and x["mode"] == r["mode"]
            ]
            assert len(group) == (82 if source else 13)
            assert group[0]["hits"] == "0"
            v = np.array([int(x["hits"]) / int(x["valid"]) for x in group[1:]])
            np.testing.assert_allclose(v, [float(x["rate"]) for x in group[1:]])
            np.testing.assert_allclose(v.mean(), float(r["mean"]))
            assert float(r["audit_error"]) < 2e-6
        print(
            source + "transfer MAE (pp)",
            100 * np.mean([float(r["mae"]) for r in lookup]),
        )
    r = read("replay")
    diff = []
    for s in read("replay_summary"):
        trials = [x for x in r if x["level"] == s["level"] and x["mode"] == s["mode"]]
        assert len(trials) == int(s["n"]) == 256
        for k in ["ref", "lag"]:
            assert sum(int(x[k + "_hit"]) for x in trials) == int(s[k])
        misses = [x for x in trials if x["lag_hit"] != x["ref_hit"]]
        assert len(misses) == int(s["different"])
        diff.extend(misses)
    assert len(diff) == 1 and diff[0]["trial"] == "178"
    new = read("height_trials")
    assert len(new) == 512
    expected = [
        sum(a[k + "_hit"] != a["ref_hit"] for a in new) for k in ["lag", "height"]
    ]
    assert expected == [1, 0]
    for name, repeat, jobs in [
        ("fx_trial", "fx_times", True),
        ("height_cost", "height_samples", False),
    ]:
        groups = {}

        def timing_key(a):
            return a["station"], a["size"], a["n"], a.get("job", "")

        for s in read(repeat):
            k = timing_key(s) + (s["method"],)
            groups.setdefault(k, {})[int(s["repeat"])] = float(s["ms"])
        for a in read(name):
            for method in (["dft", "lag", "fx"] if jobs else [a["method"]]):
                cell = a[method + "_ms"] if jobs else a["ms"]
                if not cell:
                    continue
                values = groups.pop(timing_key(a) + (method,))
                assert set(values) == set(range(9))
                np.testing.assert_allclose(
                    np.median(list(values.values())), float(cell)
                )
        assert not groups
    print(
        "Verified 210 image comparisons, 42 injection curves, 512 fresh trials and paired GPU times."
    )


if __name__ == "__main__":
    check()
