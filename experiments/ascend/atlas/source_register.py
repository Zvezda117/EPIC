"""Map every original experiment record to its full-array comparison or timing figure."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"


def target(key):
    if key.startswith(
        ("aavs2-timing-", "tart-timing-", "aavs2_small-sip-", "ghana-sip-")
    ):
        group = key.rsplit("-", 1)[0]
        return (
            "原始逐次计时和对应工作量完整图",
            f"performance/{group}.png",
            "performance/resident_samples.csv",
            "performance/books/index.md",
        )
    if key in ("aavs2-cli", "tart-cli", "tart-epic-fft-ablation"):
        table = "fft_pairs" if "ablation" in key else "cold_cli"
        return (
            "原始调用与相同几何数值回放",
            "performance/fft-cold.png",
            f"performance/{table}.csv",
            "performance/index.md",
        )
    if key in ("aavs2-frozen", "aavs2-heldout"):
        return (
            "冻结预测与8种配置的全体选择",
            "performance/holdout.png",
            (
                "performance/frozen_predictions.csv"
                if key == "aavs2-frozen"
                else "performance/holdout_decisions.csv"
            ),
            "performance/index.md",
        )
    if key == "full-array-compact-grid-npu1":
        return (
            "占用格优化全部计时对及逐像素比较",
            "performance/compact-pairs.png",
            "performance/compact_pairs.csv",
            "performance/books/index.md",
        )
    if "cann" in key:
        plot = (
            "cann-compact-compact" if "compact" in key else "cann-cann-moff_epic_asdsip"
        )
        return (
            "逐设备核分组及耗时",
            "performance/" + plot + ".png",
            "performance/kernel_groups.csv",
            "performance/index.md",
        )
    validation = {
        "9178-weak-source-npu1": "weak-9178",
        "aavs2-layout-wavelength-npu1": "layout",
        "cuda-fx-replay-npu1": "cuda-fixed",
        "rf-axis": "rf-axis",
    }
    if key in validation:
        return (
            "逐场景全像素或拒绝原因",
            f"validation/{validation[key]}.png",
            "validation/coverage.json",
            "validation/books/index.md",
        )
    if key.startswith("aavs2-"):
        if "solar" in key:
            plot, table = "solar_models.png", "solar_peaks.csv.gz"
        elif "dirty" in key or "flags" in key:
            plot, table = "ch17_flagged_bilinear.png", "image_metrics.csv.gz"
        elif "external" in key:
            plot, table = "visibility.png", "visibility_metrics.csv.gz"
        else:
            plot, table = "ch01_flagged_epic.png", "image_metrics.csv.gz"
        return (
            "全部已发布配对频道、基线、掩码及图层",
            "aavs2/" + plot,
            "aavs2/" + table,
            "aavs2/books/index.md",
        )
    if key.startswith("tart"):
        return (
            "历史64帧与完整记录的逐阵元、逐像素比较",
            "tart/historical-replays.pdf",
            "tart/metrics.csv",
            "tart/books/index.md",
        )
    if key.startswith("ata"):
        return (
            "公开切片全部1024频道四平面",
            "rf/ata_channels.html",
            "rf/ata_image_metrics.csv",
            "rf/index.md",
        )
    if key == "rdv_ata_device":
        return (
            "ATA 1,024 频道成像与三站 RDV70 两窗复相关；六站为后续扩展",
            "rf/ata_carrier_epic_vs_fx.png",
            "rf/ata_image_metrics.csv",
            "rf/index.md",
        )
    if key in ("rdv70_sx", "rdv70_closure"):
        table = "rdv_all_spectra" if key == "rdv70_sx" else "rdv_all_closure"
        return (
            "三站两窗 S/X 交叉谱与闭合相位；六站为后续扩展",
            "rf/rdv_X_w0.png",
            f"rf/{table}.csv",
            "rf/index.md",
        )
    raise ValueError(f"Unmapped experiment record {key}")


def main():
    with (HERE / "source_register.csv").open("w", newline="", encoding="utf-8") as out:
        w = csv.writer(out)
        w.writerow(
            [
                "source_record",
                "comparison_scope",
                "figure",
                "table",
                "atlas",
                "additional_table",
                "extension_atlas",
            ]
        )
        for p in sorted(RESULTS.glob("*.json")):
            row = target(p.stem)
            paired = "rf/rdv_all_spectra.csv" if p.stem == "rdv_ata_device" else ""
            extension = (
                "rdv_archive/index.md"
                if p.stem in {"rdv70_sx", "rdv70_closure", "rdv_ata_device"}
                else ""
            )
            for link in filter(None, (*row[1:], paired, extension)):
                if not (HERE / link).is_file():
                    raise FileNotFoundError(link)
            w.writerow([f"../results/{p.name}", *row, paired, extension])


if __name__ == "__main__":
    main()
