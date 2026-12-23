"""Build a self-contained sky layer viewer from verified FITS and numerical plots."""

import argparse
from base64 import b64encode
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm, Normalize
from astropy.io import fits
import numpy as np

HERE = Path(__file__).resolve().parent


def uri(data):
    return "data:image/png;base64," + b64encode(data).decode("ascii")


def layer(z, norm, ticks, diverging=False):
    fig = plt.figure(figsize=(5.7, 5.5))
    ax = fig.add_axes([0.047, 0.14, 0.906, 0.815])
    ax.axis("off")
    im = ax.imshow(
        z,
        origin="lower",
        norm=norm,
        cmap="RdBu_r" if diverging else "magma",
        interpolation="nearest",
    )
    ax.set(xlim=(36, 220), ylim=(36, 220))
    ax.text(
        0.5,
        1.01,
        "N",
        ha="center",
        va="bottom",
        transform=ax.transAxes,
        color="#476579",
    )
    ax.text(
        -0.01,
        0.5,
        "E",
        ha="right",
        va="center",
        transform=ax.transAxes,
        color="#476579",
    )
    c = fig.colorbar(
        im,
        cax=fig.add_axes([0.12, 0.074, 0.76, 0.026]),
        orientation="horizontal",
        ticks=ticks,
    )
    c.set_ticklabels([f"{t:g}" for t in ticks])
    c.outline.set_visible(False)
    c.ax.tick_params(colors="#476579", labelsize=10)
    c.ax.minorticks_off()
    buf = BytesIO()
    fig.savefig(buf, dpi=145, facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def radio(name, items):
    inputs, panes, rules = [], [], []
    for j, (title, description, data) in enumerate(items):
        k = name + str(j)
        inputs.append(
            f'<input type="radio" name="{name}" id="{k}" {"checked" if not j else ""}><label for="{k}">{title}</label>'
        )
        panes.append(
            f'<figure id="{k}img"><img alt="{title}" src="{uri(data)}"><figcaption>{description}</figcaption></figure>'
        )
        rules.append(f"#{k}:checked ~ #{k}img {{display:block}}")
    return "".join(inputs + panes), "".join(rules)


def open_map(file):
    with fits.open(file, checksum=True) as h:
        assert all(a.verify_checksum() == a.verify_datasum() == 1 for a in h)
        return {a.name: a.data.astype(float) for a in h if a.data.ndim == 2}


def render(out, target):
    d = open_map(out / "eda23.fits")
    t = open_map(out / "LWA1-1800.fits")
    common = AsinhNorm(24, vmin=-85, vmax=7100)
    sky = []
    for key, label, desc in [
        ("SUBTRACT", "扣太阳后", "双手均图。银心附近的亮斑与银河平面均可辨认。"),
        ("OBSERVED", "扣除前", "双手均图。与扣除后使用相同的颜色刻度。"),
        ("SUNMODEL", "太阳模型", "扣除前图减去扣除后图。使用至少 5λ 的基线估计。"),
        ("SURV159", "159 MHz", "EDA2 另一批观测的无先验巡天，赤道坐标投影。"),
        ("SURV150", "150 MHz", "另一仪器的低频巡天，银道坐标投影。"),
    ]:
        ref = key.startswith("SURV")
        z = (
            layer(
                d[key] / 1000,
                AsinhNorm(0.6, vmin=0.14, vmax=8.5),
                [0.2, 0.5, 1, 2, 4, 8],
            )
            if ref
            else layer(d[key], common, [-80, 0, 80, 400, 1800, 7000])
        )
        sky.append(
            (
                label,
                desc
                + (
                    " 色标单位为千开尔文。"
                    if ref
                    else " 色标为相干系数求和的相对功率。"
                ),
                z,
            )
        )
    north = []
    for key, label, desc in [
        ("TILT", "910C 成图", "设备端循环采样与解码，主机完成方向插值。"),
        ("EXACT", "三维参考", "双精度逐对参考图。"),
        ("BOUNDED21", "水平阵面", "未旋转时的 CPU 有界核对照。"),
        ("DIFF", "910C 残差", "设备成图减三维参考，色标为参考峰值的百万分之一。"),
    ]:
        if key == "DIFF":
            z = layer(
                (t["TILT"] - t["EXACT"]) * 1e6 / np.nanmax(t["EXACT"]),
                Normalize(-160, 160),
                [-160, -80, 0, 80, 160],
                True,
            )
        else:
            desc += " 色标为千数字单位。"
            z = layer(
                t[key] / 1000, AsinhNorm(16, vmin=-35, vmax=355), [-30, 0, 30, 100, 350]
            )
        north.append((label, desc, z))
    book = [
        (
            "共享积分",
            "单尺度与四尺度使用相同帧数和方向。上下两排的计时边界分开给出。",
            HERE.parent / "ascend_bank/results/bank.png",
        ),
        (
            "尺度与峰位",
            "第 12 道 XX 的两个固定方向在四档高通之间两次交换名次。",
            HERE.parent / "ascend_scale/results/peaks.png",
        ),
        (
            "校正阶数",
            "CPU 全带复算。不同尺度下垂直与曲率修正的贡献不同。",
            HERE.parent / "ascend_scale/results/orders.png",
        ),
        (
            "瞬变检索",
            "真实背景的五源注入。目标召回与复现全秩榜单分开计算。",
            HERE.parent / "ascend_candidates/results/candidates.png",
        ),
        (
            "AAVS2 图差",
            "同核与精确三维逐对图分别衡量加权误差与总误差。",
            out / "quality.png",
        ),
        (
            "910C 耗时",
            "上排为等权成图，下排只比较二阶算法的三种实现。",
            out / "timing.png",
        ),
        ("EDA2 方位", "36 个方位中，正确朝向在两频巡天上都居首。", out / "eda23.png"),
        (
            "LWA1 采样",
            "CPU 双精度对照。斜格和一维循环索引均可避免真实孔径的差值碰撞。",
            HERE.parent / "ascend_lwa/results/lwa1.png",
        ),
        (
            "低秩对照",
            "CPU 拟合与成图。图差降低后，近等高峰仍可能交换次序。",
            HERE.parent / "ascend_rank/results/rank.png",
        ),
    ]
    a, ca = radio("eda", sky)
    b, cb = radio("lwa", north)
    c, cc = radio(
        "fig", [(name, caption, file.read_bytes()) for name, caption, file in book]
    )
    text = (HERE / "atlas.html.in").read_text()
    target.write_text(
        text.replace("{{styles}}", ca + cb + cc)
        .replace("{{eda}}", a)
        .replace("{{lwa}}", b)
        .replace("{{fig}}", c)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("html", type=Path)
    a = p.parse_args()
    render(a.out, a.html)
