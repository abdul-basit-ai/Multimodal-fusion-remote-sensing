"""Generate publication-style PDF plots for Qwen and InternVL evaluations.

The script reads the comprehensive model-version JSON files and writes one
separate PDF per figure, organized into subfolders:
- academic_plots/qwen/{data_type,task_type}/<metric>.pdf
- academic_plots/internvl/{data_type,task_type}/<metric>.pdf
- academic_plots/comparison/{data_type,task_type}/<metric>.pdf

Qwen v4 is intentionally excluded from every plot.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
PLOT_DIR = OUTPUTS / "academic_plots"

QWEN_PATH = OUTPUTS / "qwen_model_versions_comprehensive.json"
INTERNVL_PATH = OUTPUTS / "internvl_model_versions_comprehensive.json"
QWEN_ABLATION_PATH = OUTPUTS / "qwen_ablation_study_comprehensive.json"
INTERNVL_ABLATION_PATH = OUTPUTS / "internvl_ablation_study_comprehensive.json"
QWEN_ZERO_SHOT_TEST1_PATH = OUTPUTS / "ablation_qwen" / "zero_shot" / "test1_summary.json"
INTERNVL_ZERO_SHOT_TEST1_PATH = OUTPUTS / "ablation_internvl" / "zero_shot" / "test1_summary.json"

ZERO_SHOT_TASK_LABELS = {
    "rgb_sar_paired_captioning": "Paired Captioning",
    "rgb_sar_paired_localization": "Paired Localization",
    "rgb_sar_paired_vqa": "Paired VQA",
    "sar_only_localization": "SAR-only Localization",
}
ZERO_SHOT_TASK_ORDER = list(ZERO_SHOT_TASK_LABELS.keys())

VERSIONS = ["v1", "v2", "v3"]
VERSION_LABELS = {"v1": "V1", "v2": "V2", "v3": "V3"}
PLOT_VERSIONS = ["zero_shot", "v1", "v2", "v3"]
PLOT_VERSION_LABELS = {"zero_shot": "V0 (Zero-shot)", **VERSION_LABELS}

CATEGORY_KEYS = {
    "data_type": "by_modality",
    "task_type": "by_task_type",
}

CATEGORY_TITLES = {
    "data_type": "Data Type",
    "task_type": "Task Type",
}

CATEGORY_LABELS = {
    "sar": "SAR",
    "optical_ms": "Optical MS",
    "rgb": "RGB",
    "rgb_sar_paired": "RGB-SAR Paired",
    "localization": "Localization",
    "vqa": "VQA",
    "classification": "Classification",
    "captioning": "Captioning",
}

METRIC_LABELS = {
    "exact_match": "Exact Match (%)",
    "token_f1": "Token F1 (%)",
    "accuracy": "Accuracy (%)",
    "bleu4": "BLEU-4 (%)",
    "rouge_l": "ROUGE-L (%)",
}

METRIC_ORDER = ["exact_match", "token_f1", "accuracy", "bleu4", "rouge_l"]

MODEL_COLORS = {
    "Qwen2.5-VL-7B": "#0072B2",
    "InternVL3.5-8B": "#D55E00",
}

VERSION_COLORS = {
    "v1": "#0072B2",
    "v2": "#009E73",
    "v3": "#D55E00",
}

VERSION_MARKERS = {
    "v1": "o",
    "v2": "s",
    "v3": "^",
}


def load_results(path: Path) -> Mapping[str, Mapping]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)["evaluation_results"]


def load_zero_shot(path: Path) -> Dict[str, Mapping]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    results = data["ablation_results_by_checkpoint"]["zero_shot"]["results"]
    return {entry["task"]: entry["metrics"] for entry in results}


def load_zero_shot_proxy_scores(path: Path) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Proxy zero-shot score (mean_score_full, weighted by n) per data type and task type.

    No exact_match/token_f1/accuracy/bleu4/rouge_l breakdown exists for the base
    (non-fine-tuned) model, so this single generic score is reused as a V0 stand-in
    on every metric plot.
    """
    with path.open("r", encoding="utf-8") as handle:
        entries = json.load(handle)

    modality_sum: Dict[str, float] = {}
    modality_weight: Dict[str, float] = {}
    task_sum: Dict[str, float] = {}
    task_weight: Dict[str, float] = {}
    for entry in entries:
        weight = entry.get("n", 1)
        score = entry["mean_score_full"]
        modality = entry["modality"]
        task_type = entry["task_type"]
        modality_sum[modality] = modality_sum.get(modality, 0.0) + score * weight
        modality_weight[modality] = modality_weight.get(modality, 0.0) + weight
        task_sum[task_type] = task_sum.get(task_type, 0.0) + score * weight
        task_weight[task_type] = task_weight.get(task_type, 0.0) + weight

    by_modality = {key: modality_sum[key] / modality_weight[key] for key in modality_sum}
    by_task_type = {key: task_sum[key] / task_weight[key] for key in task_sum}
    return by_modality, by_task_type


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def category_label(category: str) -> str:
    return CATEGORY_LABELS.get(category, category.replace("_", " ").title())


def metric_label(metric: str) -> str:
    return METRIC_LABELS.get(metric, metric.replace("_", " ").title())


def collect_categories(results: Mapping[str, Mapping], section_key: str) -> List[str]:
    categories: List[str] = []
    for version in VERSIONS:
        section = results.get(version, {}).get(section_key, {})
        for category in section:
            if category not in categories:
                categories.append(category)
    return categories


def collect_metrics(results: Mapping[str, Mapping], section_key: str, categories: Sequence[str]) -> List[str]:
    metrics = set()
    for version in VERSIONS:
        section = results.get(version, {}).get(section_key, {})
        for category in categories:
            metrics.update(
                key for key, value in section.get(category, {}).items()
                if key != "count" and isinstance(value, (int, float))
            )
    return [metric for metric in METRIC_ORDER if metric in metrics]


def metric_values(
    results: Mapping[str, Mapping],
    section_key: str,
    category: str,
    metric: str,
    zero_shot_map: Optional[Mapping[str, float]] = None,
) -> List[Optional[float]]:
    values: List[Optional[float]] = []
    if zero_shot_map is not None:
        proxy = zero_shot_map.get(category)
        values.append(None if proxy is None else proxy * 100.0)
    for version in VERSIONS:
        value = results.get(version, {}).get(section_key, {}).get(category, {}).get(metric)
        values.append(None if value is None else value * 100.0)
    return values


def available_values(values: Iterable[Optional[float]]) -> List[float]:
    return [value for value in values if value is not None]


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.titlesize": 15,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    })


def finalize_axis(ax, ylabel: str) -> None:
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def make_model_metric_figure(
    results: Mapping[str, Mapping],
    model_name: str,
    section_name: str,
    metric: str,
    categories: Sequence[str],
    zero_shot_map: Optional[Mapping[str, float]] = None,
):
    plot_versions = PLOT_VERSIONS if zero_shot_map else VERSIONS
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    x_positions = list(range(len(plot_versions)))
    plotted = False
    all_numbers: List[float] = []

    for index, category in enumerate(categories):
        values = metric_values(results, CATEGORY_KEYS[section_name], category, metric, zero_shot_map)
        numeric = available_values(values)
        if not numeric:
            continue
        plotted = True
        all_numbers.extend(numeric)
        ax.plot(
            x_positions,
            values,
            marker=VERSION_MARKERS[VERSIONS[index % len(VERSIONS)]],
            linewidth=2.0,
            markersize=6,
            label=category_label(category),
        )

    if not plotted:
        plt.close(fig)
        return None

    ax.set_xticks(x_positions)
    ax.set_xticklabels([PLOT_VERSION_LABELS[version] for version in plot_versions])
    ax.set_xlabel("Fine-tuning version")
    finalize_axis(ax, metric_label(metric))
    ax.set_title(f"{model_name}: {metric_label(metric)} by {CATEGORY_TITLES[section_name]}")
    ax.set_ylim(bottom=0, top=min(100, max(all_numbers) * 1.18 if all_numbers else 100))
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    return fig


def write_model_figures(
    results: Mapping[str, Mapping],
    model_name: str,
    section_name: str,
    output_dir: Path,
    zero_shot_map: Optional[Mapping[str, float]] = None,
) -> List[Path]:
    section_key = CATEGORY_KEYS[section_name]
    categories = collect_categories(results, section_key)
    metrics = collect_metrics(results, section_key, categories)

    output_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for metric in metrics:
        fig = make_model_metric_figure(results, model_name, section_name, metric, categories, zero_shot_map)
        if fig is None:
            continue
        path = output_dir / f"{slugify(metric)}.pdf"
        fig.savefig(path)
        plt.close(fig)
        written.append(path)
    return written


def comparison_matrix(
    qwen: Mapping[str, Mapping],
    internvl: Mapping[str, Mapping],
    section_name: str,
    metric: str,
    categories: Sequence[str],
    qwen_zero_shot_map: Optional[Mapping[str, float]] = None,
    internvl_zero_shot_map: Optional[Mapping[str, float]] = None,
):
    plot_versions = PLOT_VERSIONS if (qwen_zero_shot_map or internvl_zero_shot_map) else VERSIONS
    fig, axes = plt.subplots(
        nrows=len(categories),
        ncols=1,
        figsize=(7.2, max(2.2, 1.65 * len(categories))),
        sharex=True,
    )
    if len(categories) == 1:
        axes = [axes]

    plotted_any = False
    x_positions = list(range(len(plot_versions)))
    width = 0.33

    for ax, category in zip(axes, categories):
        qwen_values = metric_values(qwen, CATEGORY_KEYS[section_name], category, metric, qwen_zero_shot_map)
        internvl_values = metric_values(
            internvl, CATEGORY_KEYS[section_name], category, metric, internvl_zero_shot_map
        )
        if not available_values(qwen_values) and not available_values(internvl_values):
            ax.set_visible(False)
            continue

        plotted_any = True
        ax.bar(
            [position - width / 2 for position in x_positions],
            [0.0 if value is None else value for value in qwen_values],
            width=width,
            color=MODEL_COLORS["Qwen2.5-VL-7B"],
            edgecolor="#202020",
            linewidth=0.4,
            label="Qwen2.5-VL-7B",
        )
        ax.bar(
            [position + width / 2 for position in x_positions],
            [0.0 if value is None else value for value in internvl_values],
            width=width,
            color=MODEL_COLORS["InternVL3.5-8B"],
            edgecolor="#202020",
            linewidth=0.4,
            label="InternVL3.5-8B",
        )
        ax.set_title(category_label(category), loc="left", pad=2, fontsize=10, fontweight="bold")
        finalize_axis(ax, metric_label(metric))
        available = available_values(qwen_values) + available_values(internvl_values)
        ax.set_ylim(bottom=0, top=min(100, max(available) * 1.20 if available else 100))

    if not plotted_any:
        plt.close(fig)
        return None

    axes[-1].set_xticks(x_positions)
    axes[-1].set_xticklabels([PLOT_VERSION_LABELS[version] for version in plot_versions])
    axes[-1].set_xlabel("Fine-tuning version")
    fig.suptitle(f"Qwen vs InternVL: {metric_label(metric)} by {CATEGORY_TITLES[section_name]}", y=0.995)
    fig.legend(
        handles=[
            Patch(facecolor=MODEL_COLORS["Qwen2.5-VL-7B"], edgecolor="#202020", label="Qwen2.5-VL-7B"),
            Patch(facecolor=MODEL_COLORS["InternVL3.5-8B"], edgecolor="#202020", label="InternVL3.5-8B"),
        ],
        frameon=False,
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, -0.015),
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    return fig


def make_zero_shot_figure(model_name: str, zero_shot: Mapping[str, Mapping]):
    tasks = [task for task in ZERO_SHOT_TASK_ORDER if task in zero_shot]
    full_scores = [zero_shot[task]["full_model_score"] * 100.0 for task in tasks]
    no_image_scores = [zero_shot[task]["no_image_score"] * 100.0 for task in tasks]

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    x_positions = list(range(len(tasks)))
    width = 0.35
    ax.bar(
        [position - width / 2 for position in x_positions],
        full_scores,
        width=width,
        color=MODEL_COLORS.get(model_name, "#0072B2"),
        edgecolor="#202020",
        linewidth=0.4,
        label="Full model (with image)",
    )
    ax.bar(
        [position + width / 2 for position in x_positions],
        no_image_scores,
        width=width,
        color="#999999",
        edgecolor="#202020",
        linewidth=0.4,
        label="No image (text/metadata only)",
    )
    ax.set_xticks(x_positions)
    ax.set_xticklabels([ZERO_SHOT_TASK_LABELS[task] for task in tasks], rotation=15, ha="right")
    finalize_axis(ax, "Task Score (%)")
    ax.set_title(f"{model_name}: Zero-shot Performance With vs Without Image")
    ax.set_ylim(bottom=0, top=min(100, max(full_scores + no_image_scores) * 1.2))
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.28))
    fig.tight_layout()
    return fig


def make_zero_shot_comparison_figure(
    qwen_zero_shot: Mapping[str, Mapping], internvl_zero_shot: Mapping[str, Mapping]
):
    tasks = [
        task for task in ZERO_SHOT_TASK_ORDER
        if task in qwen_zero_shot or task in internvl_zero_shot
    ]
    qwen_scores = [qwen_zero_shot.get(task, {}).get("full_model_score", 0.0) * 100.0 for task in tasks]
    internvl_scores = [
        internvl_zero_shot.get(task, {}).get("full_model_score", 0.0) * 100.0 for task in tasks
    ]

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    x_positions = list(range(len(tasks)))
    width = 0.35
    ax.bar(
        [position - width / 2 for position in x_positions],
        qwen_scores,
        width=width,
        color=MODEL_COLORS["Qwen2.5-VL-7B"],
        edgecolor="#202020",
        linewidth=0.4,
        label="Qwen2.5-VL-7B",
    )
    ax.bar(
        [position + width / 2 for position in x_positions],
        internvl_scores,
        width=width,
        color=MODEL_COLORS["InternVL3.5-8B"],
        edgecolor="#202020",
        linewidth=0.4,
        label="InternVL3.5-8B",
    )
    ax.set_xticks(x_positions)
    ax.set_xticklabels([ZERO_SHOT_TASK_LABELS[task] for task in tasks], rotation=15, ha="right")
    finalize_axis(ax, "Full Model Score (%)")
    ax.set_title("Qwen vs InternVL: Zero-shot Performance by Task")
    ax.set_ylim(bottom=0, top=min(100, max(qwen_scores + internvl_scores) * 1.2))
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.28))
    fig.tight_layout()
    return fig


def write_comparison_figures(
    qwen: Mapping[str, Mapping],
    internvl: Mapping[str, Mapping],
    section_name: str,
    output_dir: Path,
    qwen_zero_shot_map: Optional[Mapping[str, float]] = None,
    internvl_zero_shot_map: Optional[Mapping[str, float]] = None,
) -> List[Path]:
    section_key = CATEGORY_KEYS[section_name]
    categories = collect_categories(qwen, section_key)
    for category in collect_categories(internvl, section_key):
        if category not in categories:
            categories.append(category)

    metrics = [
        metric for metric in METRIC_ORDER
        if metric in collect_metrics(qwen, section_key, categories)
        or metric in collect_metrics(internvl, section_key, categories)
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for metric in metrics:
        fig = comparison_matrix(
            qwen, internvl, section_name, metric, categories, qwen_zero_shot_map, internvl_zero_shot_map
        )
        if fig is None:
            continue
        path = output_dir / f"{slugify(metric)}.pdf"
        fig.savefig(path)
        plt.close(fig)
        written.append(path)
    return written


def main() -> None:
    setup_style()
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    qwen = load_results(QWEN_PATH)
    internvl = load_results(INTERNVL_PATH)
    qwen_zero_shot = load_zero_shot(QWEN_ABLATION_PATH)
    internvl_zero_shot = load_zero_shot(INTERNVL_ABLATION_PATH)
    qwen_zs_by_modality, qwen_zs_by_task = load_zero_shot_proxy_scores(QWEN_ZERO_SHOT_TEST1_PATH)
    internvl_zs_by_modality, internvl_zs_by_task = load_zero_shot_proxy_scores(INTERNVL_ZERO_SHOT_TEST1_PATH)

    written: List[Path] = []
    written += write_model_figures(
        qwen, "Qwen2.5-VL-7B", "data_type", PLOT_DIR / "qwen" / "data_type", qwen_zs_by_modality
    )
    written += write_model_figures(
        qwen, "Qwen2.5-VL-7B", "task_type", PLOT_DIR / "qwen" / "task_type", qwen_zs_by_task
    )
    written += write_model_figures(
        internvl, "InternVL3.5-8B", "data_type", PLOT_DIR / "internvl" / "data_type", internvl_zs_by_modality
    )
    written += write_model_figures(
        internvl, "InternVL3.5-8B", "task_type", PLOT_DIR / "internvl" / "task_type", internvl_zs_by_task
    )
    written += write_comparison_figures(
        qwen,
        internvl,
        "data_type",
        PLOT_DIR / "comparison" / "data_type",
        qwen_zs_by_modality,
        internvl_zs_by_modality,
    )
    written += write_comparison_figures(
        qwen,
        internvl,
        "task_type",
        PLOT_DIR / "comparison" / "task_type",
        qwen_zs_by_task,
        internvl_zs_by_task,
    )

    zero_shot_qwen_dir = PLOT_DIR / "qwen" / "zero_shot"
    zero_shot_internvl_dir = PLOT_DIR / "internvl" / "zero_shot"
    zero_shot_comparison_dir = PLOT_DIR / "comparison" / "zero_shot"
    zero_shot_qwen_dir.mkdir(parents=True, exist_ok=True)
    zero_shot_internvl_dir.mkdir(parents=True, exist_ok=True)
    zero_shot_comparison_dir.mkdir(parents=True, exist_ok=True)

    fig = make_zero_shot_figure("Qwen2.5-VL-7B", qwen_zero_shot)
    path = zero_shot_qwen_dir / "full_vs_no_image.pdf"
    fig.savefig(path)
    plt.close(fig)
    written.append(path)

    fig = make_zero_shot_figure("InternVL3.5-8B", internvl_zero_shot)
    path = zero_shot_internvl_dir / "full_vs_no_image.pdf"
    fig.savefig(path)
    plt.close(fig)
    written.append(path)

    fig = make_zero_shot_comparison_figure(qwen_zero_shot, internvl_zero_shot)
    path = zero_shot_comparison_dir / "full_model_score.pdf"
    fig.savefig(path)
    plt.close(fig)
    written.append(path)

    print(f"Saved {len(written)} academic plot PDFs under: {PLOT_DIR}")
    for path in sorted(written):
        print(f"- {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()