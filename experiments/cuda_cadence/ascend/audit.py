#!/usr/bin/python3 -I
"""CPU-only audit of EPIC 42ecc65. Run /usr/bin/python3 -BI audit.py (NumPy 1.26.4)."""

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import median
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
CANDIDATES = ["fft_dense", "fft_sparse", "project_joint", "project_3d"]
REPS = range(3)


def check(test, message):
    if not test:
        raise ValueError(str(message))


def sha(obj):
    if isinstance(obj, Path):
        with obj.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    return hashlib.sha256(obj).hexdigest()


def read(path):
    return json.loads(path.read_text())


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def metadata(root, results):
    main, tail = (read(results / f"{p}metadata.json") for p in ("", "tail_"))
    env = {
        k: main["run0"][k]
        for k in ("soc", "fft", "torch", "torch_npu", "device", "hf32")
    }
    check(env["soc"] == "Ascend910_9362" and env["hf32"] is False, env)
    sources = {}
    for meta, tag in [(main, "run"), (tail, "tail")]:
        for r in REPS:
            row = meta[f"{tag}{r}"]
            check(row == {**meta[tag + "0"], "rep": r}, (tag, r))
            check(all(row[k] == v for k, v in env.items()), row)
            for path, digest in row["sources"].items():
                check(sources.setdefault(path, digest) == digest, path)
    checked = {}
    for name, digest in sources.items():
        if name == "src/ascend/fft_plan.py" and not (root / name).exists():
            # 42ecc65 GitHub blob 9456aa22fcd8dd1a133bf0ae13ca9f32c8a9308e.
            # Pinned independently when preparing this offline review.
            check(
                digest
                == "3dfb28c62b513af356d3e9b5764a767d1e5b9b998d6277c45deb67aa78584650",
                name,
            )
            checked[name] = "previously verified GitHub digest"
            continue
        for repo in (root, root.parent.parent / "EPIC"):
            if (repo / name).is_file() and sha(repo / name) == digest:
                checked[name] = repo.name
                break
        else:
            raise ValueError(f"source absent or changed: {name}")
    return main["inputs"], tail, dict(environment=env, sources=sources, checks=checked)


def workloads(tail):
    """Generate workload keys and method insertion order without reading a summary."""
    if tail:
        sweep = [(str(ch), 512, w, 256) for ch in (0, 16, 31) for w in (1, 8, 32, 128)]
    else:
        sweep = [
            (name, t, 1, n)
            for name, length, n in (("tart", 1024, 24), ("aavs2", 4100, 256))
            for t in (64, length)
        ]
        sweep += [("aavs2", 512, 2**i, 256) for i in range(8)]
        sweep += [(f"sim{n}", 64, 1, n) for n in (256, 512, 1024, 2048)]
    for name, length, w, n in sweep:
        for mode in (["api"] if tail else ["api", "resident"]):
            keys = CANDIDATES + ["fx_gram", "fx_split"]
            if not tail:
                keys[0], keys[1] = keys[1], keys[0]
            if mode == "api":
                if w == 1:
                    keys.append("fx_old")
                if tail:
                    for chunk in (8, 32):
                        if w > chunk:
                            keys += [f"fx_gram_{chunk}", f"fx_split_{chunk}"]
                elif not name.startswith("sim") and length != 512:
                    keys += (
                        ["fft_old"]
                        + (["fft_64"] if length > 64 else [])
                        + ["fft_replan"]
                    )
            tag = f"{name}-{length}-{w}"
            yield (tag, mode), (n, length // w, w, keys)


def key(row, tail):
    return (
        (f"{row['ch']}-512-{row['images']}", "api")
        if tail
        else (row["case"], row["mode"])
    )


def score(root, results, tail):
    prefix = "tail_" if tail else ""
    p = results / (prefix + "samples.csv")
    info = read(root / "experiments/ascend_archive.json")["files"][
        p.relative_to(root).as_posix()
    ]
    check(info["size"] == p.stat().st_size and sha(p) == info["sha256"], p)
    cases = dict(workloads(tail))
    samples = defaultdict(list)
    seen = set()
    for row in table(p):
        k = key(row, tail)
        n, f, w, methods = cases[k]
        r = int(row["rep"] if tail else row["run"].removeprefix("run"))
        j, slot = int(row["round"]) + 4, int(row["slot"])
        m, ms = row["method"], float(row["ms"])
        check(not tail or int(row["frames"]) == f, row)
        check(r in REPS and 4 <= j < 16 and 0 <= slot < len(methods), row)
        check(math.isfinite(ms) and ms > 0 and (k, r, j, slot) not in seen, row)
        seen.add((k, r, j, slot))
        # Invert the reversal and left rotation in benchmark.sample.
        offset = (-slot - 1) if (j // len(methods) + r) % 2 else slot
        check(m == methods[(offset + j + r) % len(methods)], row)
        samples[k, r, m].append(ms)

    max_diff = defaultdict(float)
    counts = defaultdict(int)

    def compare(kind, value, archived, label):
        diff = abs(value - float(archived))
        check(diff < 1e-12, (kind, label, value, archived))
        max_diff[kind] = max(max_diff[kind], diff)
        counts[kind] += 1

    quantiles = {}
    per_run = {}
    for k, (_, f, w, methods) in cases.items():
        for m in methods:
            per_run[k, m] = []
            for r in REPS:
                vals = samples[k, r, m]
                check(len(vals) == 12, (k, r, m))
                per_run[k, m].append(median(vals))
                if not tail:
                    quantiles[k, f"run{r}", m] = np.quantile(vals, [0.1, 0.5, 0.9])
    if not tail:
        for row in table(results / "quantiles.csv"):
            k = key(row, tail)
            check(
                tuple(int(row[a]) for a in ("n", "frames", "images")) == cases[k][:3],
                row,
            )
            q = quantiles.pop((k, row["run"], row["method"]))
            for label, val in zip(("p10", "p50", "p90"), q):
                compare(label, float(val), row[label], row)
        check(not quantiles, "missing quantile rows")
    computed = []
    for row in table(results / (prefix + "summary.csv")):
        k = key(row, tail)
        n, f, w, methods = cases.pop(k)
        check(
            (int(row.get("n", 256)), int(row["frames"]), int(row["images"]))
            == (n, f, w),
            row,
        )
        used = {
            m
            for m in row
            if m.startswith(("fft_", "fx_", "project_"))
            and m != "fx_ms"
            and not m.endswith("_vs_fx")
            and row[m]
        }
        check(used == set(methods), k)
        proc = {m: per_run[k, m] for m in methods}
        ms = {m: median(seq) for m, seq in proc.items()}
        for m, val in ms.items():
            compare("method_ms", val, row[m], (k, m))
        fx = [m for m in methods if m.startswith("fx_")]
        best = min(fx, key=ms.get)
        check(row["best_fx"] == best, (k, best))
        compare("best_fx_ms", ms[best], row["fx_ms"], k)
        ratios = {m: ms[best] / ms[m] for m in CANDIDATES}
        for m, ratio in ratios.items():
            compare("ratio", ratio, row[m + "_vs_fx"], (k, m))
        paired = [min(proc[m][r] for m in fx) / proc["fft_dense"][r] for r in REPS]
        computed.append(
            dict(
                case=k[0],
                mode=k[1],
                frames=f,
                images=w,
                n=n,
                best_fx=best,
                medians_ms=ms,
                per_run_ms=proc,
                fx_over_method=ratios,
                per_run_best_fx_over_dense=paired,
            )
        )
    check(not cases, "missing benchmark rows")
    return dict(
        samples=len(seen),
        samples_sha256=info["sha256"],
        per_run_medians=len(samples),
        compared=dict(counts),
        max_abs_diff=dict(max_diff),
        rows=computed,
    )


def differences(local, legacy):
    """Count float components with opposite zero sign and locate unequal complex samples."""
    a, b = local.view("f4"), legacy.view("f4")
    zeros = int(np.count_nonzero((a == 0) & (b == 0) & (a.view("u4") != b.view("u4"))))
    diffs = []
    for p in np.argwhere(local != legacy):
        idx = tuple(p)
        x, y = local[idx], legacy[idx]
        diffs.append(
            dict(
                index=p.tolist(),
                local=[float(x.real), float(x.imag)],
                archive=[float(y.real), float(y.imag)],
                abs=float(abs(x - y)),
            )
        )
    return dict(signed_zero_components=zeros, unequal_complex_samples=diffs)


def raw_file(data, name, expected):
    file = data / "raw" / name
    check(sha(file) == expected, file)
    return file


def voltages(data, main, tail, root):
    # Only these two verified HDF5 files have the following known contiguous data offsets.
    raw = raw_file(
        data,
        "channel_cont_20221130_17259_0.hdf5",
        "d724d89aeb92930c74528a6619f20a5e24a7a9b170c09f073b164db94dbd8fc5",
    )
    gain = raw_file(
        data,
        "chan_204_20221130T04473900.uv_aver_phc.zip",
        "0625754148899d4bc99db8a0cdee4e85e2e19368b9762fb5463b5a8029ed1f68",
    )
    ghana = raw_file(
        data,
        "data_2026-08-30_03_46_53.443296.hdf",
        "11b65d11f790885227fa41ab0c2f85b1bbdb6d503b7f7a6bcd0cab12ee71bfa9",
    )
    iq = np.memmap(
        raw, mode="r", offset=18890328, shape=(8192, 32, 256, 2, 2), dtype="i1"
    )
    with zipfile.ZipFile(gain) as z:
        buf = z.read(gain.stem + "/gains")
    g = np.frombuffer(buf, ">c8", offset=16).reshape(256, 2).astype("c16")
    med = np.median(abs(g), axis=0)
    g = np.where((abs(g) >= med / 10) & (abs(g) <= 10 * med), g, 0)
    current = read(root / "experiments/bounded_window/results/run.json")["inputs"]
    result = {}
    for name, key, first, channels, length in [
        ("aavs2-all-32", "AAVS2", 0, [16], 4100),
        ("aavs2-tail", "AAVS2-tail", 4100, [0, 16, 31], 512),
        ("tart-all-513", "Ghana-Aug", 0, [256], 1024),
    ]:
        path = data / "inputs" / (name + ".npz")
        source = sha(path)
        check(source == current[key]["input_sha256"], path)
        with np.load(path, allow_pickle=False) as z:
            hz, enu, v = z["freq_hz"], z["enu_m"], z["voltage"]
        check(list(v.shape) == current[key]["shape"] and v.dtype == "c8", name)
        if name.startswith("aavs2"):
            valid = np.any(v[:, 16] != 0, axis=0)
            check(valid.sum(0).tolist() == [239, 226], name)
            gains = valid * g
            height = np.exp(
                2j
                * np.pi
                * (hz[:, None] / 299792458.0)
                * (enu[:, 2] - enu[:, 2].mean())[None, :]
            )[:, :, None]
            old = np.empty_like(v)
            for i in range(0, len(v), 64):
                q = iq[first + i : first + min(i + 64, len(v))]
                x = np.fft.fft(q[..., 0] + 1j * q[..., 1], axis=1, norm="ortho")
                x = np.fft.fftshift(x, axes=1).astype("c8")
                old[i : i + 64] = x.conj() * gains * height
        else:
            packed = np.memmap(
                ghana, mode="r", offset=6176, shape=(24, 131072), dtype="u1"
            )
            b = 2 * np.unpackbits(packed, axis=1, bitorder="big").astype("i2") - 1
            old = np.zeros_like(v)
            old[..., 0] = np.fft.rfft(
                b.reshape(24, 1024, 1024), norm="ortho"
            ).transpose(1, 2, 0)
        # The original NPZ key order differs between the two AAVS2 windows.
        fields = (
            dict(voltage=old, freq_hz=hz, enu_m=enu)
            if key == "AAVS2"
            else dict(voltage=old, enu_m=enu, freq_hz=hz)
        )
        with io.BytesIO() as mem:
            np.savez(mem, **fields)
            legacy = sha(mem.getbuffer())
        tested = {}
        for c in channels:
            a, b = v[:length, c], old[:length, c]
            if first:
                spec = tail[f"input{c}"]
                check(c == spec["channel"] and hz[c] == spec["hz"], spec)
                check(sha(enu.tobytes()) == spec["enu"], "tail ENU")
                full, digest = spec["source"], spec["voltage"]
            else:
                spec = main[name.split("-")[0]]
                check(
                    spec["name"] == name
                    and spec["ch"] == c
                    and spec["shape"] == list(a.shape),
                    spec,
                )
                full, digest = spec["sha256"], spec["voltage_sha256"]
            check(
                legacy == full and sha(b.tobytes()) == digest,
                f"{name}, ch {c}: archive bytes differ. Use /usr/bin/python3 -BI (NumPy 1.26.4).",
            )
            check(np.array_equal(a, b), (name, c))
            tested[c] = dict(
                frames=length,
                freq_hz=float(hz[c]),
                local_sha256=sha(a.tobytes()),
                archive_sha256=digest,
                **differences(a, b),
            )
        result[name] = dict(
            local_sha256=source,
            archive_sha256=legacy,
            selected=tested,
            shape=list(v.shape),
            **differences(v, old),
        )
        del fields, a, b, v, old
    return result


def cadence(audit, delta):
    rows = []
    for window in ("main", "tail"):
        for item in audit[window]["rows"]:
            tag, length, count = item["case"].split("-")
            if length != "512" or item["mode"] != "api":
                continue
            f, w = item["frames"], int(count)
            ms, fx = item["medians_ms"], item["best_fx"]
            wait = (w - 1) * f * delta
            row = dict(
                window=window,
                ch=16 if tag == "aavs2" else int(tag),
                frames=f,
                images=w,
                exposure_ms=f * delta,
                batch_ms=f * w * delta,
                collect_after_first_ms=wait,
                best_fx=fx,
            )
            for name, m in [("fx", fx)] + [(m, m) for m in CANDIDATES]:
                row[name + "_ms"] = ms[m]
                row[name + "_first_wait_ms"] = wait + ms[m]
                row[name + "_amortized_us"] = 1000 * ms[m] / w
                if m != fx:
                    row["fx_over_" + name] = item["fx_over_method"][m]
            row["untiled_fx_over_fft_dense"] = (
                min(ms["fx_split"], ms["fx_gram"]) / ms["fft_dense"]
            )
            row.update(
                {
                    f"run{i}_best_fx_over_dense": v
                    for i, v in enumerate(item["per_run_best_fx_over_dense"])
                }
            )
            rows.append(row)
    return sorted(rows, key=lambda row: (row["images"], row["window"], row["ch"]))


def note(audit, rows):
    short = [x for x in rows if x["frames"] == 4]
    paired = [x[f"run{i}_best_fx_over_dense"] for x in short[1:] for i in REPS]
    first, _, same, _ = short
    lines = []
    for x in short:
        tag = "首" if x["window"] == "main" else "后"
        lines.append(
            f'| {tag} {x["ch"]} | {x["best_fx"]} | {x["fx_ms"]:.3f} | '
            f'{x["fft_dense_ms"]:.3f} | {x["project_3d_ms"]:.3f} | '
            f'{x["fx_over_fft_dense"]:.2f}× | {x["fx_over_project_3d"]:.2f}× | '
            f'{x["fx_first_wait_ms"]:.3f} / {x["fft_dense_first_wait_ms"]:.3f} / '
            f'{x["project_3d_first_wait_ms"]:.3f} |'
        )
    count = sum(audit[w]["samples"] for w in ("main", "tail"))
    err = max(max(audit[w]["max_abs_diff"].values()) for w in ("main", "tail"))
    mid = [x["fx_over_fft_dense"] for x in rows if x["frames"] == 16 and x["ch"] == 16]
    by_channel = audit["inputs"]["aavs2-tail"]["selected"]
    zeros = [audit["inputs"]["aavs2-all-32"]["selected"][16]["signed_zero_components"]]
    zeros.extend(x["signed_zero_components"] for x in by_channel.values())
    return f"""# 910C 单道短曝光复核

[EPIC 42ecc65](https://github.com/Zvezda117/EPIC/tree/42ecc65/experiments/epic_compute) · Ascend910_9362 · HF32 关闭 · [独立复算脚本](audit.py)

**同为第 16 道，稠密网格 FFT 相对各窗最快已测 FX 的吞吐倍率为首窗 {first['fx_over_fft_dense']:.2f}×、后窗 {same['fx_over_fft_dense']:.2f}×。** 后窗加入 FX 分块。若只在两边共有的两种整批 FX 中择快，后窗为 {same['untiled_fx_over_fft_dense']:.2f}×。两窗的倍率变化还有其他因素。精确三维电场投影在下面四组均比稠密 FFT 快。

每批 128 图，每图 4 帧，每帧 34.56 μs。以下 S 为主机接口整批服务时间，单位 ms。FFT 指稠密网格 FFT，DFT 指精确三维电场投影。倍率为最快 FX 的 S 除以相应 S。最后一列与前三列时间同序，均从**首图曝光结束**起算。

| 窗与道 | 最快 FX | FX S | FFT S | DFT S | FX / FFT | FX / DFT | 首图等待 FX / FFT / DFT（ms） |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

**等待为推算。** 若收齐整批后调用、无排队且同时返回，首图等待 = (128−1) × 4 × 0.03456 + S = {first['collect_after_first_ms']:.5f} + S ms。从首张曝光开始算再加 {first['exposure_ms']:.5f} ms。S 包括校准后电压的检查、上传、成像、积分、扣自项、回传和同步，未计原始采集、分频、校准和首次建表。首窗 FFT 摊销仅 {first['fft_dense_amortized_us']:.2f} μs/图。批跨度为 {first['batch_ms']:.5f} ms，四组 FFT、DFT 的典型服务时间均低于该值，四组 FX 均高于该值。持续无积压仍需连续回放检验。

**适用范围。** 后窗三道在同一观测中分别运行。每进程内单独选择最快 FX，九个 FX / FFT 倍率范围为 {min(paired):.2f}× 至 {max(paired):.2f}×。改为每图 16 帧、每批 32 图时，第 16 道的倍率降至首窗 {mid[0]:.3f}×、后窗 {mid[1]:.3f}×。[完整 20 组主机调用](cadence.csv)覆盖 512 帧扫描的全部曝光档位。

## 证据与复算

- [原始轮次](https://github.com/Zvezda117/EPIC/blob/42ecc65/experiments/epic_compute/results/samples.csv)与[后窗轮次](https://github.com/Zvezda117/EPIC/blob/42ecc65/experiments/epic_compute/results/tail_samples.csv)均通过归档大小、SHA-256、轮次、交错顺序和方法集核查。共 {count:,} 次调用，按每进程 12 轮取中位数，再对 3 进程取中位数。共复算 912 个进程中位数。主测 633 组 p10、p50、p90，主测与后窗 304 个方法中位数、44 行最快 FX 名称与时间、176 个倍率均吻合，发布数字的最大绝对偏差为 {err:.3g}。本次只复核存档，未启动加速器或复算逐像素误差。
- [输入与逐项数字](audit.json)记录本地和旧归档的 SHA-256。三份本地文件均符合 bounded_window 的输入清单。沿用其中的坐标、频率及从电压提取的有效馈源掩膜，用本地原始 IQ、增益及旧版校准次序重建，三份完整 NPZ 和五段入测电压均命中旧归档摘要。脚本仅对摘要锁定的原始文件按已知连续字节偏移读取。
- 本地 AAVS2 对比旧版本，首窗第 16 道 4100 帧、后窗第 0、16、31 道各 512 帧的复数值逐一相等。实虚分量中分别有 {', '.join(map(str, zeros))} 个零换了符号。首窗 NPZ 的字段顺序也不同。后窗全部 67,043,328 个复数仅一处数值差异，零基第 1782 帧、第 22 道、第 166 阵元 X 手实部差 4.656613×10⁻¹⁰，落在计时数据外。TART 有 4 个虚部相差 2.78×10⁻¹⁷，第 256 道入测电压字节完全相同。

在本目录运行 `/usr/bin/python3 -BI audit.py --data ../../../../epic-data`，只需 Python 3.11+ 标准库和 NumPy。本机重建归档字节使用 NumPy {np.__version__}，其他 FFT 版本的零符号和舍入可能变化。脚本只向输出目录写入此页、CSV 和 JSON。
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data",
        type=Path,
        default=HERE.parents[3] / "epic-data",
        help="directory with ascend24/, inputs/, raw/",
    )
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    data = args.data.resolve()
    root = data / "ascend24"
    results = root / "experiments/epic_compute/results"
    main_meta, tail_meta, audit = metadata(root, results)
    audit["numpy"] = np.__version__
    audit["main"] = score(root, results, False)
    audit["tail"] = score(root, results, True)
    audit["inputs"] = voltages(data, main_meta, tail_meta, root)
    delta = 1000 / read(data / "inputs/reference.json")["sample_derived_bin_width_hz"]
    check(abs(delta - 0.03456) < 1e-12, delta)
    rows = cadence(audit, delta)
    output = note(audit, rows)
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "audit.json").write_text(
        json.dumps(audit, indent=2, allow_nan=False) + "\n"
    )
    with (args.out / "cadence.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "AUDIT.md").write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
