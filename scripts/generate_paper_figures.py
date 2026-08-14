"""Generate publication-quality PDF figures for the paper (def.tex).

Produces 7 figures into figures_final/:
  1. dataset_composition.pdf   — pie chart of modality distribution
  2. performance_trajectory.pdf — EM line plot, Qwen vs InternVL, v1→v3
  3. modality_heatmap.pdf      — dual-panel per-modality heatmap
  4. task_radar.pdf            — polar chart, Qwen v3 vs InternVL v2
  5. ablation_optical.pdf      — optical MIS bar chart across checkpoints
  6. ablation_mis_heatmap.pdf  — full MIS heatmap, tasks × checkpoints
  7. attention_distribution.pdf — stacked bar, image vs text attention
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
FIG_DIR = ROOT / "figures_final"
FIG_DIR.mkdir(exist_ok=True)

QWEN_EVAL = OUTPUTS / "qwen_model_versions_comprehensive.json"
INTERNVL_EVAL = OUTPUTS / "internvl_model_versions_comprehensive.json"
QWEN_ABL = OUTPUTS / "qwen_ablation_study_comprehensive.json"
INTERNVL_ABL = OUTPUTS / "internvl_ablation_study_comprehensive.json"

COL_WIDTH = 3.3     # inches, single-column
FULL_WIDTH = 7.0    # inches, double-column

QWEN_COLOR = "#0072B2"
INTERNVL_COLOR = "#D55E00"


def _setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "grid.linewidth": 0.4,
        "lines.linewidth": 1.2,
        "lines.markersize": 4,
    })


def _load(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def _save(fig, name: str):
    out = FIG_DIR / name
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"  ✓ {out.name}")


# ── Fig 1: Dataset Composition ──────────────────────────────────────────

def fig_dataset_composition():
    labels = ["RGB Optical\n(7,999)", "SAR\n(6,000)",
              "Optical MS\n(3,996)", "Cross-Modal\nPaired (2,000)"]
    sizes = [7999, 6000, 3996, 2000]
    colors = ["#3A7CA5", "#81B29A", "#E07A5F", "#F2CC8F"]
    explode = (0, 0, 0, 0.06)

    fig, ax = plt.subplots(figsize=(COL_WIDTH, COL_WIDTH * 0.85))
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, autopct="%1.0f%%", startangle=140,
        colors=colors, explode=explode, pctdistance=0.72,
        wedgeprops=dict(linewidth=0.5, edgecolor="white"),
        textprops=dict(fontsize=7),
    )
    for at in autotexts:
        at.set_fontsize(7)
        at.set_fontweight("bold")
    ax.set_title("EarthDial-Mini: 19,995 Examples", fontsize=9, fontweight="bold", pad=8)
    _save(fig, "dataset_composition.pdf")


# ── Fig 2: Performance Trajectory ───────────────────────────────────────

def fig_performance_trajectory():
    q = _load(QWEN_EVAL)["evaluation_results"]
    i = _load(INTERNVL_EVAL)["evaluation_results"]

    versions = ["v1", "v2", "v3"]
    q_em = [q[v]["overall_metrics"]["exact_match"] * 100 for v in versions]
    i_em = [i[v]["overall_metrics"]["exact_match"] * 100 for v in versions]

    fig, ax = plt.subplots(figsize=(COL_WIDTH, COL_WIDTH * 0.65))
    ax.plot(versions, q_em, "o-", color=QWEN_COLOR, label="Qwen2.5-VL-7B", zorder=3)
    ax.plot(versions, i_em, "s-", color=INTERNVL_COLOR, label="InternVL3.5-8B", zorder=3)

    for x, yq, yi in zip(versions, q_em, i_em):
        ax.annotate(f"{yq:.1f}", (x, yq), textcoords="offset points",
                    xytext=(0, 7), fontsize=6.5, ha="center", color=QWEN_COLOR)
        ax.annotate(f"{yi:.1f}", (x, yi), textcoords="offset points",
                    xytext=(0, 7), fontsize=6.5, ha="center", color=INTERNVL_COLOR)

    ax.set_xlabel("Fine-Tuning Version")
    ax.set_ylabel("Exact Match (%)")
    ax.set_ylim(23, 31)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", framealpha=0.9)
    ax.set_title("Performance Trajectory", fontsize=9, fontweight="bold")
    _save(fig, "performance_trajectory.pdf")


# ── Fig 3: Per-Modality Heatmap (dual panel) ────────────────────────────

def fig_modality_heatmap():
    q = _load(QWEN_EVAL)["evaluation_results"]
    i = _load(INTERNVL_EVAL)["evaluation_results"]

    versions = ["v1", "v2", "v3"]
    modalities = ["rgb", "sar", "optical_ms", "rgb_sar_paired"]
    mod_labels = ["RGB", "SAR", "Optical MS", "Cross-Modal"]

    def _get_metric(data, ver, mod):
        m = data[ver]["by_modality"].get(mod, {})
        if "accuracy" in m:
            return m["accuracy"] * 100
        return m.get("exact_match", 0) * 100

    q_data = np.array([[_get_metric(q, v, m) for v in versions] for m in modalities])
    i_data = np.array([[_get_metric(i, v, m) for v in versions] for m in modalities])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL_WIDTH, FULL_WIDTH * 0.32),
                                    gridspec_kw={"wspace": 0.15})

    for ax, data, title, cmap in [
        (ax1, q_data, "Qwen2.5-VL-7B", "Blues"),
        (ax2, i_data, "InternVL3.5-8B", "Oranges"),
    ]:
        im = ax.imshow(data, cmap=cmap, aspect="auto", vmin=0, vmax=100)
        ax.set_xticks(range(len(versions)))
        ax.set_xticklabels(["V1", "V2", "V3"])
        ax.set_yticks(range(len(modalities)))
        ax.set_yticklabels(mod_labels if ax is ax1 else [])
        ax.set_title(title, fontsize=8, fontweight="bold")

        for row in range(len(modalities)):
            for col in range(len(versions)):
                val = data[row, col]
                color = "white" if val > 60 else "black"
                ax.text(col, row, f"{val:.1f}", ha="center", va="center",
                        fontsize=7, color=color, fontweight="bold")

    fig.suptitle("Per-Modality Performance (Accuracy / Exact Match %)",
                 fontsize=9, fontweight="bold", y=1.04)
    _save(fig, "modality_heatmap.pdf")


# ── Fig 4: Task Generalization Radar ────────────────────────────────────

def fig_task_radar():
    q = _load(QWEN_EVAL)["evaluation_results"]["v3"]
    i = _load(INTERNVL_EVAL)["evaluation_results"]["v2"]

    labels = ["Classification", "Localization\n(Token F1)", "VQA\n(EM)",
              "Captioning\n(ROUGE-L)", "SAR\n(Token F1)"]
    q_vals = [
        q["by_task_type"]["classification"]["accuracy"] * 100,
        q["by_task_type"]["localization"]["token_f1"] * 100,
        q["by_task_type"]["vqa"]["exact_match"] * 100,
        q["by_task_type"]["captioning"]["rouge_l"] * 100,
        q["by_modality"]["sar"]["token_f1"] * 100,
    ]
    i_vals = [
        i["by_task_type"]["classification"]["accuracy"] * 100,
        i["by_task_type"]["localization"]["token_f1"] * 100,
        i["by_task_type"]["vqa"]["exact_match"] * 100,
        i["by_task_type"]["captioning"]["rouge_l"] * 100,
        i["by_modality"]["sar"]["token_f1"] * 100,
    ]

    N = len(labels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]
    q_vals += q_vals[:1]
    i_vals += i_vals[:1]

    fig, ax = plt.subplots(figsize=(COL_WIDTH, COL_WIDTH), subplot_kw=dict(polar=True))
    ax.plot(angles, q_vals, "o-", color=QWEN_COLOR, linewidth=1.3, label="Qwen v3")
    ax.fill(angles, q_vals, alpha=0.12, color=QWEN_COLOR)
    ax.plot(angles, i_vals, "s-", color=INTERNVL_COLOR, linewidth=1.3, label="InternVL v2")
    ax.fill(angles, i_vals, alpha=0.12, color=INTERNVL_COLOR)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80])
    ax.set_yticklabels(["20", "40", "60", "80"], fontsize=6)
    ax.legend(loc="lower right", bbox_to_anchor=(1.15, -0.08), framealpha=0.9)
    ax.set_title("Task Generalization Profile", fontsize=9, fontweight="bold", y=1.08)
    _save(fig, "task_radar.pdf")


# ── Fig 5: Ablation Optical Contribution Bars ───────────────────────────

def fig_ablation_optical():
    q = _load(QWEN_ABL)["ablation_results_by_checkpoint"]
    i = _load(INTERNVL_ABL)["ablation_results_by_checkpoint"]

    def _cap_optical(data, ckpt):
        for r in data[ckpt]["results"]:
            if r["task"] == "rgb_sar_paired_captioning":
                return r["metrics"]["optical_mis"] * 100
        return 0.0

    checkpoints = ["zero_shot", "v1", "v2", "v3"]
    labels = ["Zero-shot", "V1", "V2", "V3"]

    q_vals = [_cap_optical(q, c) for c in checkpoints]
    i_vals = [_cap_optical(i, c) for c in checkpoints]

    x = np.arange(len(checkpoints))
    width = 0.32

    fig, ax = plt.subplots(figsize=(COL_WIDTH, COL_WIDTH * 0.7))

    bars_q = ax.bar(x - width / 2, q_vals, width, label="Qwen2.5-VL-7B",
                     color=QWEN_COLOR, edgecolor="white", linewidth=0.3, zorder=3)
    bars_i = ax.bar(x + width / 2, i_vals, width, label="InternVL3.5-8B",
                     color=INTERNVL_COLOR, edgecolor="white", linewidth=0.3, zorder=3)

    for bars in [bars_q, bars_i]:
        for bar in bars:
            h = bar.get_height()
            y_off = 1.0 if h >= 0 else -1.5
            ax.text(bar.get_x() + bar.get_width() / 2, h + y_off,
                    f"{h:+.1f}", ha="center", va="bottom" if h >= 0 else "top",
                    fontsize=5.5, fontweight="bold")

    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Optical MIS (%)")
    ax.set_title("Optical Contribution on Paired Captioning", fontsize=9, fontweight="bold")
    ax.legend(loc="upper left", framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)

    ax.axhspan(0, max(max(q_vals), max(i_vals)) + 3, alpha=0.04, color="green", zorder=0)
    ax.axhspan(min(min(q_vals), min(i_vals)) - 3, 0, alpha=0.04, color="red", zorder=0)

    _save(fig, "ablation_optical.pdf")


# ── Fig 6: Full Ablation MIS Heatmap ───────────────────────────────────

def fig_ablation_mis_heatmap():
    q = _load(QWEN_ABL)["ablation_results_by_checkpoint"]
    i = _load(INTERNVL_ABL)["ablation_results_by_checkpoint"]

    checkpoints = ["zero_shot", "v1", "v2", "v3"]
    ckpt_labels = ["ZS", "V1", "V2", "V3"]
    tasks = [
        "rgb_sar_paired_captioning",
        "rgb_sar_paired_localization",
        "rgb_sar_paired_vqa",
        "sar_only_localization",
    ]
    task_labels = ["Paired\nCaptioning", "Paired\nLocalization", "Paired\nVQA", "SAR-only\nLocalization"]

    def _get_image_mis(data, ckpt, task):
        for r in data[ckpt]["results"]:
            if r["task"] == task:
                mis = r["metrics"].get("image_mis")
                if mis is None:
                    mis = r["metrics"].get("image_contribution", 0)
                return mis * 100
        return 0.0

    q_data = np.array([[_get_image_mis(q, c, t) for c in checkpoints] for t in tasks])
    i_data = np.array([[_get_image_mis(i, c, t) for c in checkpoints] for t in tasks])

    vmax = max(abs(q_data).max(), abs(i_data).max())
    vmax = max(vmax, 5)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL_WIDTH, FULL_WIDTH * 0.33),
                                    gridspec_kw={"wspace": 0.08, "right": 0.88})

    for ax, data, title in [
        (ax1, q_data, "Qwen2.5-VL-7B"),
        (ax2, i_data, "InternVL3.5-8B"),
    ]:
        im = ax.imshow(data, cmap="RdBu", aspect="auto", vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(len(checkpoints)))
        ax.set_xticklabels(ckpt_labels)
        ax.set_yticks(range(len(tasks)))
        ax.set_yticklabels(task_labels if ax is ax1 else [], fontsize=6.5)
        ax.set_title(title, fontsize=8, fontweight="bold")

        for row in range(len(tasks)):
            for col in range(len(checkpoints)):
                val = data[row, col]
                color = "white" if abs(val) > vmax * 0.55 else "black"
                ax.text(col, row, f"{val:+.1f}", ha="center", va="center",
                        fontsize=6, color=color, fontweight="bold")

    cax = fig.add_axes([0.90, 0.18, 0.015, 0.65])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Image MIS (%)", fontsize=7)
    cb.ax.tick_params(labelsize=6)

    fig.suptitle("Image Contribution (MIS) Across Tasks and Checkpoints",
                 fontsize=9, fontweight="bold", y=1.04)
    _save(fig, "ablation_mis_heatmap.pdf")


# ── Fig 7: Attention Distribution ───────────────────────────────────────

def fig_attention_distribution():
    checkpoints = ["zero_shot", "v1", "v2", "v3"]
    labels = ["Zero-shot", "V1", "V2", "V3"]

    q_img, q_txt, i_img, i_txt = [], [], [], []

    for ckpt in checkpoints:
        qp = OUTPUTS / "ablation_qwen" / ckpt / "test3_summary.json"
        ip = OUTPUTS / "ablation_internvl" / ckpt / "test3_summary.json"

        with open(qp) as f:
            qd = json.load(f)
        with open(ip) as f:
            id_ = json.load(f)

        qi = (qd["avg_attn_image_1"] + qd["avg_attn_image_2"]) * 100
        q_img.append(qi)
        q_txt.append(qd["avg_attn_text"] * 100)

        ii = (id_["avg_attn_image_1"] + id_["avg_attn_image_2"]) * 100
        i_img.append(ii)
        i_txt.append(id_["avg_attn_text"] * 100)

    x = np.arange(len(checkpoints))
    width = 0.35

    fig, ax = plt.subplots(figsize=(COL_WIDTH, COL_WIDTH * 0.72))

    ax.bar(x - width / 2, q_img, width, label="Qwen Image",
           color=QWEN_COLOR, alpha=0.85, edgecolor="white", linewidth=0.3, zorder=3)
    ax.bar(x - width / 2, q_txt, width, bottom=q_img, label="Qwen Text",
           color=QWEN_COLOR, alpha=0.3, edgecolor="white", linewidth=0.3, zorder=3)

    ax.bar(x + width / 2, i_img, width, label="InternVL Image",
           color=INTERNVL_COLOR, alpha=0.85, edgecolor="white", linewidth=0.3, zorder=3)
    ax.bar(x + width / 2, i_txt, width, bottom=i_img, label="InternVL Text",
           color=INTERNVL_COLOR, alpha=0.3, edgecolor="white", linewidth=0.3, zorder=3)

    for idx in range(len(checkpoints)):
        ax.text(x[idx] - width / 2, q_img[idx] / 2, f"{q_img[idx]:.1f}%",
                ha="center", va="center", fontsize=5.5, fontweight="bold", color="white")
        ax.text(x[idx] + width / 2, i_img[idx] / 2, f"{i_img[idx]:.1f}%",
                ha="center", va="center", fontsize=5.5, fontweight="bold", color="white")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Attention Share (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Attention Distribution: Image vs Text Tokens", fontsize=9, fontweight="bold")
    ax.legend(loc="upper right", fontsize=6, ncol=2, framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)

    _save(fig, "attention_distribution.pdf")


# ── Main ────────────────────────────────────────────────────────────────

def main():
    _setup_style()
    print("Generating paper figures...")

    fig_dataset_composition()
    fig_performance_trajectory()
    fig_modality_heatmap()
    fig_task_radar()
    fig_ablation_optical()
    fig_ablation_mis_heatmap()
    fig_attention_distribution()

    print(f"\nDone — 7 figures in {FIG_DIR}/")


if __name__ == "__main__":
    main()
