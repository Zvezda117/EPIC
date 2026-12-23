"""Blind sky peaks in continuum channels from the LWA1 TBN recording."""

import argparse
from pathlib import Path
import json
import numpy as np
from north import (
    RADIUS,
    SPACING,
    NAMES,
    TIMES,
    BANDS,
    directions,
    channels,
    targets,
    coords,
    zenith,
    raw_covariance,
    project,
    exact_field,
    CAP,
    padded,
    transferred,
    ranked,
    separation,
    angles,
    mcs,
    save_csv,
)
from field_imager import configure
from bounded_cuda import CudaImager


def rel(x, y):
    return np.linalg.norm(x - y) / np.linalg.norm(y)


def metrics(sec, band, method, img, ref, model):
    row = dict(second=sec, channel=band, method=method)
    for k, plane in enumerate(["xx", "yy", "real_xy", "imag_xy"]):
        row[plane] = rel(img[:, k], ref[:, k])
    row["mean"] = rel(img[:, :2].mean(1), ref[:, :2].mean(1))
    row["implementation_max"] = max(rel(y, z) for y, z in zip(img.T, model.T))
    return row


def process(root, out, device):
    m = configure(device)
    print(m, flush=True)
    errs, peaks, allmaps = [], [], {}
    lm, idx = directions(256, SPACING, RADIUS)
    for t in TIMES:
        meta, raw = channels(root / f"lwa_{t}.tbn", t)
        utc = meta["utc"]
        sky = targets(utc)
        print(t, meta["valid"].sum(0), flush=True)
        imgs = {}
        for ch, s in zip(BANDS, raw):
            xyz = coords(meta["enu"], meta["hz"][ch])
            v = zenith(s, xyz)
            cv = raw_covariance(v)
            ref = project(exact_field(xyz, lm), cv)
            imgs.setdefault("exact", []).append(ref)
            for tag, opt in [
                ("bounded21", dict(budget=CAP)),
                ("bounded6", {}),
                ("kb_ls", dict(kind="kb_ls")),
            ]:
                ap = padded(transferred(xyz, RADIUS, **opt), 256)
                cuda = CudaImager(ap, device)
                np.testing.assert_allclose(lm, cuda.lm, atol=1e-14)
                img = cuda.image(v)
                model = project(ap.response(lm), cv)
                errs.append(metrics(t, ch, tag, img, ref, model))
                imgs.setdefault(tag, []).append(img)
                del cuda
        for tag, im in imgs.items():
            pair = np.array(im)[:, :, :2].mean(2)
            p = pair.mean(0)
            allmaps[f"{tag}_{t}"] = pair
            order = ranked(lm, p, 3)
            # Match only the two peaks already selected and report their actual ranks.
            dist = separation(lm[order[:2], None, :], sky[None, :, :])
            ranks = [0, 1] if dist.trace() <= dist[::-1].trace() else [1, 0]
            for j, k in enumerate(ranks):
                pos = lm[order[k]]
                az, za = angles(pos)
                peaks.append(
                    dict(
                        second=t,
                        unix=utc,
                        method=tag,
                        source=NAMES[j],
                        rank=k + 1,
                        l=pos[0],
                        m=pos[1],
                        az=az,
                        za=za,
                        power=p[order[k]],
                        third_power=p[order[2]],
                        predicted_l=sky[j, 0],
                        predicted_m=sky[j, 1],
                        error=dist[k, j],
                        mcs_error=separation(pos, mcs(sky[j])),
                    )
                )
                if tag == "bounded21":
                    print(peaks[-1], flush=True)
    save_csv(out / "errors.csv", errs)
    save_csv(out / "drift.csv", peaks)
    np.savez_compressed(out / "drift.npz", lm=lm, idx=idx, **allmaps)
    (out / "gpu.json").write_text(json.dumps(m, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    process(args.raw, args.out, args.device)
