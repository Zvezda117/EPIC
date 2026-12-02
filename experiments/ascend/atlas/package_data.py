"""Build and independently verify the full experiment data ZIP (Python 3.11+)."""

import argparse
import csv
import hashlib
import os
import re
from pathlib import Path
import shutil
import stat
import tempfile
import zipfile

DOMAINS = ("aavs2", "tart", "rf", "rdv_archive", "performance", "validation")
SUPPLEMENT_INDEXES = {
    "restart": "index.md",
    "rdv_delay": "README.md",
    "grid_sampling": "README.md",
    "grid_transfer": "README.md",
    "rdv_baseline": "README.md",
}
# Preserve the exact relative targets used by the six packaged domain indexes.
CROSS_REFERENCES = (
    "AAVS2.md",
    "RESULTS.md",
    "results/aavs2-solar-device.json",
    "atlas/aavs2_device.py",
    "atlas/aavs2_compare.py",
    "atlas/aavs2_inventory.py",
    "results/ata_psyche.json",
    "rdv70_sx.py",
    "results/rdv70_closure.json",
    "prepare_tart.py",
)
BLOCK = 4 << 20
FROZEN_RF = "d7ead813af593374e9e3367a8f8863bb086dd8cfff7eb685aee3b7e638cffbed"
README = """# 昇腾 EPIC / FX 实验完整对照数据

这里归档六组初始实验和 12 月 2 日新增的实机数据与分析。可按下表找到设备输出、独立参考、差值、绘图所用坐标与掩码，以及原分辨率图册。`atlas/` 附仓库内各域的数值表、精选图、分卷、原有清单与读法，保留既有目录结构。分组内的轴与单位以各自索引和数据文件为准。

| 目录 | 可直接打开的内容 |
|---|---|
| `aavs2/` | 公开太阳观测的 32 个频道、4,100 帧、256 元双偏振。`full_comparison.h5` 保存可见度、权重、三组协方差、四平面、设备与发布方产品的残差；`all_channels.pdf` 和 `all_visibilities.pdf` 可逐频道读图。[指标、轴定义和来源](atlas/aavs2/index.md) |
| `tart/` | Ghana TART 24 元单手观测的 513 个实信号频点。`device-513.npz`、`tart-comparisons.h5` 与三册原图涵盖电压派生产品、设备、参考和修正。[频道、极化和历史回放](atlas/tart/index.md) |
| `rf/` | ATA Psyche 与 RDV70 各自保存通道化电压、相干量、设备/主机计算结果或差值；`ATA_RDV70_full_channels_144p.pdf` 汇集 144 页。`atlas/rf/books/` 同时保留 32 个无损阅读分卷。[频率、延迟、偏振与各自的参考](atlas/rf/index.md) |
| `rdv_archive/` | RDV70 六站 KK/KP/LA/NL/NY/ON 的 DiFX SWIN 参考、CPU 回放和 NPU:1 设备回放。`device1/` 是 11 个积分的设备返回；`six_station_npu_cells.csv.gz` 有 59,136 条，`six_station_npu_closure.csv.gz` 有 56,320 条。独立归档相关器、时延模型和归一化的边界见[六站索引](atlas/rdv_archive/index.md)。 |
| `performance/` | TART、AAVS2 的阵列布局、孔径和时间分块组合及对应成像数组、原图。逐次计时与分位数在[性能索引](atlas/performance/index.md)。 |
| `validation/` | 点源、同站自项、弱源、射频轴、布局、固定 CUDA 对照及孔径核的输入、全量输出、图和数值复核。[可浏览目录](validation/index.html) · [实验说明](atlas/validation/index.md) |

## 12 月 2 日新增实测及图表

TART 的[三档网格与驻留计时](atlas/grid_sampling/README.md)、[质心归因和细网双线性对照](atlas/grid_sampling/moment_control.md)与[重启回放](atlas/restart/index.md)保留了实机四平面、复协方差和按键数表。[AAVS2 迁移](atlas/grid_transfer/README.md)使用第 17 道整段已校准电压和同窗公开可见度，输入位于 `aavs2/legacy/aavs2_solar_full.npz`，发布方参考在 `aavs2/full_comparison.h5`。RDV70 的[台站时延](atlas/rdv_delay/README.md)和[KP–ON 幅相残差](atlas/rdv_baseline/README.md)复用六站原始数值。

## 离线阅读代码与历史

六个域索引直接引用的脚本、历史数据与首轮说明，已按原相对路径随包放在 `atlas/`、`results/` 和根目录。`AAVS2.md` 和 `RESULTS.md` 直接链接的历史测量也已收录。后两份文档是仓库原文；其中 `../../src/`、`../../tests/` 和 `atlas/README.md` 应从完整代码树打开。脚本运行所需的仓内模块同样位于代码树。

随交付的 `昇腾全量实验分支.bundle` 可在断网环境还原完整代码和提交历史。下面的示例从交付目录执行，也可以把 `BUNDLE` 改为该文件的绝对路径。`git bundle list-heads` 会列出其分支；克隆后，在本地 Markdown 阅读器打开 `EPIC-offline/experiments/ascend/RESULTS.md` 或 `EPIC-offline/experiments/ascend/atlas/README.md`。此时源码、测试和历史结果的相对链接均可在该代码树中查找。

```sh
BUNDLE=./昇腾全量实验分支.bundle
git bundle list-heads "$BUNDLE"
git clone --branch ascend/dual-imaging-public-benchmarks "$BUNDLE" EPIC-offline
```

## 检查和重建

根目录 `data_manifest.tsv` 使用 UTF-8、制表符分隔。每行给出包内相对路径、字节数与 SHA-256；清单本身由旁边的整包 SHA-256 以及 ZIP 的 CRC 保护。包外同名 `.zip.sha256` 适合在传输后用 `sha256sum -c` 核对。单域原有的清单仍保留其原始相对路径。

在含代码的 EPIC 仓库中执行 `python experiments/ascend/atlas/package_data.py verify --source <解压目录> --zip <完整对照数据.zip>`，可逐项重读 ZIP（含 CRC），与根清单以及解压文件重新计算的 SHA-256 一一核对。若从六域目录与仓库图表重建，使用 `python experiments/ascend/atlas/package_data.py build --source <六域目录> --zip <目标.zip> --manifest <仓库清单路径>`。命令写入根说明、源文件清单与 `atlas/` 补充材料。ZIP 的时间戳与条目顺序固定。

NumPy 的 NPY/NPZ 可用 `numpy.load(..., allow_pickle=False)` 打开。HDF5 可用 h5py，CSV.GZ 可用标准 gzip 解压。此包保留派生电压、独立参考、图和差值；站方原始观测的取得方式和适用范围见各实验说明。
"""


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def all_files(directory):
    for p in sorted(directory.rglob("*")):
        if p.is_symlink():
            raise ValueError(f"Unexpected symlink: {p}")
        if p.is_file():
            yield p


def referenced_files(atlas):
    # The two historical guides also cite individual files under results/. Include
    # their measurements and direct sibling scripts, keeping the rest of the repo in the bundle.
    names = set(CROSS_REFERENCES)
    for name in ("AAVS2.md", "RESULTS.md"):
        for href in re.findall(
            r"\]\(([^ )]+)\)", (atlas.parent / name).read_text(encoding="utf-8")
        ):
            dest = href.split("#", 1)[0]
            if not dest:
                continue
            rel = Path(dest)
            if ".." in rel.parts or rel.is_absolute():
                continue
            if rel.parts[0] == "results" or (
                len(rel.parts) == 1 and rel.suffix == ".py"
            ):
                if (atlas.parent / rel).is_file():
                    names.add(rel.as_posix())
    return sorted(names)


def add_reading(source, atlas):
    extra = referenced_files(atlas)
    for name in extra:
        original = atlas.parent / name
        dest = source / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, dest)
    for domain in DOMAINS:
        if not (source / domain).is_dir():
            raise ValueError(f"Missing data domain: {domain}")
    indexes = {domain: "index.md" for domain in DOMAINS}
    for domain, index in (indexes | SUPPLEMENT_INDEXES).items():
        if not (atlas / domain / index).is_file():
            raise ValueError(f"Missing domain index: {domain}/{index}")
        for original in all_files(atlas / domain):
            rel = original.relative_to(atlas)
            if (
                "__pycache__" in rel.parts
                or original.suffix in (".pyc", ".pyo")
                or any(n.startswith(".") for n in rel.parts)
            ):
                continue
            dest = source / "atlas" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists() or sha(original) != sha(dest):
                shutil.copyfile(original, dest)
    (source / "README.md").write_text(README, encoding="utf-8")
    return extra


def inventory(source):
    manifest = source / "data_manifest.tsv"
    rows = [
        (p.relative_to(source).as_posix(), p.stat().st_size, sha(p))
        for p in all_files(source)
        if p != manifest
    ]
    with manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(("relative_path", "bytes", "sha256"))
        w.writerows(rows)
    return rows


def read_inventory(path):
    with path.open(encoding="utf-8", newline="") as f:
        r = csv.DictReader(f, delimiter="\t")
        return [(x["relative_path"], int(x["bytes"]), x["sha256"]) for x in r]


def check_frozen(rows):
    known = {name: (length, checksum) for name, length, checksum in rows}
    if known["rf/ATA_RDV70_full_channels_144p.pdf"][1] != FROZEN_RF:
        raise ValueError("Unexpected RF 144-page volume hash")
    required = (
        "aavs2/full_comparison.h5",
        "rdv_archive/six_station_npu_cells.csv.gz",
        "rdv_archive/six_station_npu_closure.csv.gz",
        "rdv_archive/six_station_device_comparison.npz",
        "tart/tart-comparisons.h5",
        "performance/timing-images.pdf",
        "validation/index.html",
    )
    for name in required:
        if known[name][0] == 0:
            raise ValueError(f"Empty required product: {name}")
    if (
        len(
            [
                name
                for name in known
                if name.startswith("rdv_archive/device1/npu_") and name.endswith(".npz")
            ]
        )
        != 11
    ):
        raise ValueError("Expected eleven six-station device integrations")


def verify(source, path):
    rows = read_inventory(source / "data_manifest.tsv")
    check_frozen(rows)
    rows.append(
        (
            "data_manifest.tsv",
            (source / "data_manifest.tsv").stat().st_size,
            sha(source / "data_manifest.tsv"),
        )
    )
    expected = {name for name, _, _ in rows}
    if {p.relative_to(source).as_posix() for p in all_files(source)} != expected:
        raise ValueError("Source file set changed")
    with zipfile.ZipFile(path) as z:
        if len(z.infolist()) != len(rows) or set(z.namelist()) != expected:
            raise ValueError("ZIP member set differs from the manifest")
        for name, length, checksum in rows:
            if (
                z.getinfo(name).file_size != length
                or (source / name).stat().st_size != length
            ):
                raise ValueError(f"Length mismatch: {name}")
            # Reading each member to EOF also checks ZipExtFile's CRC32 against the central directory.
            with z.open(name) as f:
                archived = hashlib.file_digest(f, "sha256").hexdigest()
            if archived != checksum or sha(source / name) != checksum:
                raise ValueError(f"SHA256 mismatch: {name}")
    print(
        f"Verified {len(rows)} members, source and ZIP SHA256, all CRCs; {sum(s for _, s, _ in rows)} uncompressed bytes",
        flush=True,
    )


def build(source, path, manifest, atlas):
    extra = set(add_reading(source, atlas))
    rows = inventory(source)
    check_frozen(rows)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    if manifest.resolve() != (source / "data_manifest.tsv").resolve():
        shutil.copyfile(source / "data_manifest.tsv", manifest)
    print(f"Inventoried {len(rows)} files: {manifest}", flush=True)
    # Already compressed files are copied losslessly; uncompressed numerical arrays benefit from level-one deflate.
    deflatable = {
        ".npy",
        ".csv",
        ".json",
        ".txt",
        ".md",
        ".tsv",
        ".html",
        ".sha256",
        ".py",
        ".cpp",
    }
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=path.name + ".", suffix=".partial", delete=False
    ) as t:
        staged = Path(t.name)
    try:
        with zipfile.ZipFile(staged, "w", allowZip64=True) as z:
            for name in sorted([x[0] for x in rows] + ["data_manifest.tsv"]):
                p = source / name
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = (stat.S_IFREG | 0o644) << 16
                if p.suffix in deflatable:
                    info.compress_type = zipfile.ZIP_DEFLATED
                    info._compresslevel = 1
                info.file_size = p.stat().st_size
                with (
                    p.open("rb") as reader,
                    z.open(info, "w", force_zip64=True) as writer,
                ):
                    shutil.copyfileobj(reader, writer, BLOCK)
        verify(source, staged)
        for name, _, checksum in rows:
            if (name.startswith("atlas/") or name in extra) and sha(
                atlas.parent / name
            ) != checksum:
                raise ValueError(
                    f"Supplementary original changed during packaging: {name}"
                )
        digest = sha(staged)
        staged.chmod(0o644)
        os.replace(staged, path)
        path.with_suffix(path.suffix + ".sha256").write_text(
            f"{digest}  {path.name}\n", encoding="utf-8"
        )
        print(f"{path.stat().st_size} bytes; SHA256 {digest}; {path}", flush=True)
    finally:
        if staged.exists():
            staged.unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for mode in ("build", "verify"):
        q = sub.add_parser(mode)
        q.add_argument("--source", type=Path, required=True)
        q.add_argument("--zip", type=Path, required=True)
        if mode == "build":
            q.add_argument("--manifest", type=Path, required=True)
            q.add_argument(
                "--atlas", type=Path, default=Path(__file__).resolve().parent
            )
    a = p.parse_args()
    source = a.source.resolve()
    target = a.zip.resolve()
    if target.is_relative_to(source):
        p.error("Place the ZIP outside the source tree")
    if a.mode == "verify":
        verify(source, target)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        build(source, target, a.manifest, a.atlas)


if __name__ == "__main__":
    main()
