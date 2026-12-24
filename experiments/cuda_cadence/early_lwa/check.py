"""LWA1 LH011 2014-04-14 11:02:11 UTC. Raw TBN, direct CPU beams and line maps."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EARLY = np.array([0.03125, -0.40625])
LATE = np.array([0.15625, -0.31250])
FS = 100000
LINE = 15734.264
FIELD = 59.94
TRIGGER = (15552, 17600)
COMB = (16000, 66000)
BOTH = (85000, 99000)
C = 299792458.0


def read_raw(root, decoder):
    sys.path.insert(0, str(decoder))
    from decode_lwa import index, station, EPOCH, RATE, TICKS, CLOCK

    p, rows, first = index(root / "lwa_continuous.tbn")
    center = int(p["word"][0]) * CLOCK / 2**32
    path = root / "SSMIF_131031.txt"
    st = station(path, np.array([center]))
    a, rem = divmod((EPOCH + 131) * CLOCK - first, TICKS)
    b = a + FS
    if rem or RATE != FS or a < 0 or b > len(rows) * 512:
        raise ValueError("need the full second at 11:02:11 UTC")
    iq = p["iq"][rows[a // 512 : (b + 511) // 512][:, st["digitizer"] - 1]]
    x = iq[..., 0].astype("c8")
    x.imag = iq[..., 1]
    x = x.transpose(0, 3, 1, 2).reshape(-1, *st["digitizer"].shape)
    return x[a % 512 : a % 512 + FS], center, st, lambda hz: station(path, hz)


def vec(lm):
    return np.concatenate([lm, np.sqrt(1 - (lm**2).sum(-1, keepdims=True))], axis=-1)


def angle(a, b):
    return np.rad2deg(np.arccos(np.clip(vec(a) @ vec(b), -1, 1)))


def cable(st, hz):
    return np.exp(2j * np.pi * hz[:, None, None] * st["delay"]) * st["valid"]


def beam(raw, st, center, lm):
    geo = st["enu"] @ vec(lm) / C
    w = cable(st, np.array([center]))[0] * np.exp(-2j * np.pi * center * geo[:, None])
    return np.einsum("tnp,np->tp", raw, w)


def spectrum(y, span):
    z = y[slice(*span)]
    win = np.hanning(len(z))
    # Interpolate peak readings every 0.1 Hz. The independent Fourier spacing is FS/len(z).
    p = abs(np.fft.fft(z * win[:, None], n=10 * FS, axis=0)) ** 2
    return p.mean(1) / (win @ win)


def peak(p, center=0, radius=40000):
    i = np.arange(
        round(center * 10) - 10 * radius, round(center * 10) + 10 * radius + 1
    )
    return i[p[i].argmax()] / 10


def line_table(p):
    carrier = peak(p)
    rows = []
    for name, step, order in [
        ("carrier", 0, [0]),
        ("field", FIELD, [-1, 1, -2, 2, -3, 3]),
        ("line", LINE, [-1, 1, -2, 2, -3, 3]),
    ]:
        for k in order:
            df = peak(p, carrier + step * k, 12)
            base = np.median(p[round(df * 10) + np.arange(-4000, 4001)])
            rows.append(
                dict(
                    kind=name,
                    order=k,
                    df_hz=df,
                    rel_hz=df - carrier,
                    residual_hz=df - carrier - step * k,
                    local_db=10 * np.log10(p[round(df * 10)] / base),
                )
            )
    return rows


def coefficients(raw, span, freq):
    x = raw[slice(*span)]
    win = np.hanning(len(x))
    t = np.arange(len(x)) / FS
    basis = np.exp(-2j * np.pi * np.outer(freq, t)) * win / np.linalg.norm(win)
    return (basis @ x.reshape(len(t), -1)).reshape(len(freq), *x.shape[1:])


def maps(raw, center, station, groups):
    """Exact 3D plane wave at each frequency. Grid matches the 256-point LWA grid."""
    z = []
    records = []
    for span, rows in groups:
        z.append(coefficients(raw, span, [r["df_hz"] for r in rows]))
        for row in rows:
            row.update(start=11 + span[0] / FS, end=11 + span[1] / FS)
            records.append(row)
    hz = center + np.array([r["df_hz"] for r in records])
    st = station(hz)
    v = np.concatenate(z) * cable(st, hz)
    radius = np.sin(np.deg2rad(70))
    m, l = np.mgrid[-91:92, -91:92] * (radius / (256 * np.sqrt(0.125)))
    mask = l**2 + m**2 <= radius**2
    lm = np.column_stack([l[mask], m[mask]])
    power = np.empty((len(hz), len(lm)))
    for start in range(0, len(lm), 1024):
        part = slice(start, start + 1024)
        phase = (-2j * np.pi / C) * (vec(lm[part]) @ st["enu"].T)
        for i, f in enumerate(hz):
            power[i, part] = (abs(np.exp(f * phase) @ v[i]) ** 2).mean(1)
    for row, p in zip(records, power):
        pos = lm[p.argmax()]
        row.update(
            l=pos[0],
            m=pos[1],
            az_deg=np.rad2deg(np.arctan2(*pos)) % 360,
            alt_deg=np.rad2deg(np.arccos(np.linalg.norm(pos))),
            sep_early_deg=angle(pos, EARLY),
            sep_late_deg=angle(pos, LATE),
            outside_6deg_db=10 * np.log10(p.max() / p[angle(lm, pos) > 6].max()),
        )
    return records, lm, power


def leakage(y, freq):
    # One fixed raw beam. Linear DFT projection on exactly the same rectangular time blocks.
    x = np.fft.fft(y.reshape(-1, 32, 2), axis=1, norm="ortho")[:, [-1, 0, 1]]
    u = freq / (FS / 32) - np.array([-1, 0, 1])
    response = np.exp(2j * np.pi * u[:, None] * np.arange(32) / 32).mean(1)
    rel = response / response[1]
    residual = x - x[:, 1:2] * rel[None, :, None]
    p, r = [(abs(z) ** 2).mean(2) for z in (x, residual)]
    use = slice(TRIGGER[0] // 32, TRIGGER[1] // 32)
    base = slice(0, 312)
    excess = p[use].mean(0) - p[base].mean(0)
    cleaned = r[use].mean(0) - r[base].mean(0)
    stats = dict(
        trigger_df_hz=freq,
        excess_power=excess.tolist(),
        power_over_base=(p[use].mean(0) / p[base].mean(0)).tolist(),
        measured_db=(10 * np.log10(excess / excess[1])).tolist(),
        predicted_db=(10 * np.log10(abs(rel) ** 2)).tolist(),
        removed_fraction=(1 - cleaned / excess)[[0, 2]].tolist(),
    )
    return stats, p, r


def run(root, out, decoder):
    raw, center, st, station = read_raw(root, decoder)
    a, b = [beam(raw, st, center, lm) for lm in (EARLY, LATE)]
    trigger = peak(spectrum(a, TRIGGER))
    stats, p, r = leakage(a, trigger)
    comb = spectrum(a, COMB)
    lines = line_table(comb)
    simultaneous = [spectrum(y, BOTH) for y in (a, b)]
    overlap = [
        dict(kind="overlap_" + name, order=0, df_hz=peak(spec, f, 20))
        for spec, f, name in zip(
            simultaneous, [lines[0]["df_hz"], 0], ["early", "late"]
        )
    ]
    groups = [
        (TRIGGER, [dict(kind="trigger", order=0, df_hz=trigger)]),
        (COMB, lines),
        (BOTH, overlap),
    ]
    records, lm, power = maps(raw, center, station, groups)
    loc = lm[power.argmax(1)]
    stats.update(
        center_hz=center,
        directions=len(lm),
        overlap_separation_deg=angle(*loc[-2:]),
        overlap_delta_hz=overlap[0]["df_hz"] - overlap[1]["df_hz"],
        max_comb_separation_deg=angle(loc[1:-2], loc[1]).max(),
    )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "lines.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(lines[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    (out / "summary.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n"
    )
    print(stats)
    return p, r, comb, lines, lm, power[-2:], overlap


def plot(out, p, r, comb, lines, lm, maps, overlap):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dark, blue, orange, green = "#152f45", "#156d95", "#c04c18", "#098576"
    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
            "font.size": 10,
            "text.color": dark,
            "axes.labelcolor": dark,
            "axes.edgecolor": "#abbbc3",
            "xtick.color": dark,
            "ytick.color": dark,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(
        1, 3, figsize=(13.8, 4.35), gridspec_kw={"width_ratios": [1.25, 1.36, 1]}
    )
    fig.subplots_adjust(left=0.064, bottom=0.18, right=0.985, top=0.76, wspace=0.31)
    fig.text(
        0.045,
        0.91,
        "LWA1   |   一次邻道触发，两组同时可见的窄带信号",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.983,
        0.917,
        "2014-04-14    /    11:02:11 UTC    /    100 kS/s",
        ha="right",
        fontsize=11,
    )
    for a, title in zip(
        ax,
        ["A    早峰方向的 32 点 FFT", "B    早峰的行频谱线", "C    同一时窗的双频定位"],
    ):
        a.set_title(title, fontsize=12, weight="bold", loc="left", pad=11)
        a.grid(alpha=0.28, linewidth=0.7)
        a.set_axisbelow(True)
    a = ax[0]
    t = (np.arange(90) + 0.5) * 0.00512
    a.axvspan(0.15552, 0.176, color=orange, alpha=0.13, lw=0)
    for i, c in [(1, dark), (2, green), (0, orange)]:
        y = p[:1440, i].reshape(-1, 16).mean(1) / p[:312, i].mean()
        a.plot(t, 10 * np.log10(y), color=c, lw=1.7, label=f"第 {i+15} 道")
    a.set(
        xlim=(0.05, 0.45),
        ylim=(-4, 26),
        xlabel="距 11:02:11 的时间 (s)",
        ylabel="相对各道早期背景 (dB)",
    )
    a.legend(frameon=False, fontsize=9, loc="upper right")
    a = ax[1]
    spec = np.fft.fftshift(comb).reshape(100, 100, 100)
    snr = 10 * np.log10(spec.max(2) / np.median(spec, axis=(1, 2))[:, None])
    a.plot(np.arange(-5000, 5000) * 0.01, snr.ravel(), color="#8da4b2", lw=0.54)
    for row in lines:
        if row["kind"] == "field":
            continue
        x = row["df_hz"] / 1000
        j = round(x * 100) + 5000
        h = snr.ravel()[j - 2 : j + 3].max()
        a.vlines(x, 1, h, color=blue, lw=1.6)
        a.scatter(x, h, c=blue, s=17, zorder=4)
        label = f"{row['order']:+d}" if row["order"] else "载波"
        a.text(x, h + 1.4, label, ha="center", fontsize=9, color=blue)
    a.set(
        xlim=(-52, 52),
        ylim=(-3, 56),
        xlabel="相对调谐中心的频率 (kHz)",
        ylabel="相对局部谱中位数 (dB)",
    )
    a = ax[2]
    for i, (v, c) in enumerate(zip(maps, [blue, orange])):
        z = 10 * np.log10(v / v.max())
        grid = np.unique(lm[:, 0])
        arr = np.full((len(grid), len(grid)), np.nan)
        arr[np.searchsorted(grid, lm[:, 1]), np.searchsorted(grid, lm[:, 0])] = z
        a.contourf(grid, grid, arr, levels=[-9, -6, -3, 1], colors=[c], alpha=0.11)
        a.contour(
            grid, grid, arr, levels=[-9, -6, -3], colors=[c], linewidths=[0.7, 1, 1.5]
        )
        x, y = lm[v.argmax()]
        a.scatter(x, y, color=c, s=34, marker="+", zorder=5)
        a.text(
            x,
            y + (0.057 if i else -0.072),
            f"+{overlap[i]['df_hz']:.1f} Hz",
            ha="center",
            color=c,
            weight="bold",
        )
    a.text(0.96, 0.03, "11.85–11.99 s", ha="right", transform=a.transAxes)
    a.set(
        xlim=(-0.056, 0.236),
        ylim=(-0.485, -0.214),
        xlabel="东方向余弦 l",
        ylabel="北方向余弦 m",
        aspect="equal",
    )
    fig.savefig(out / "early.png", dpi=170)
    fig.savefig(out / "early.pdf", dpi=170, metadata={"Creator": "EPIC research"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "raw", type=Path, help="directory with lwa_continuous.tbn and SSMIF_131031.txt"
    )
    parser.add_argument("--decoder", type=Path, default=HERE.parents[1] / "lwa_sky")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    data = run(args.raw, args.out, args.decoder)
    plot(args.out, *data)
