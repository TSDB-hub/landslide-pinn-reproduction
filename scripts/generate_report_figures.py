#!/usr/bin/env python3
"""Generate report figures from the saved reproduction results."""

from __future__ import annotations

import io
import json
import sqlite3
import tarfile
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "report_figures"
DATA_PATH = ROOT / "data" / "raw" / "NepalEqUSGSGallen.gpkg"

BASE_ARCHIVE = ROOT / "landslide-pinn-results-20260612.tar.gz"
DROPOUT_ARCHIVE = ROOT / "dropout-ablation-results.tar.gz"
SPATIAL_DROPOUT_ARCHIVE = ROOT / "spatial-dropout005-results.tar.gz"

BLUE = "#0077BB"
CYAN = "#33BBEE"
TEAL = "#009988"
ORANGE = "#EE7733"
RED = "#CC3311"
MAGENTA = "#EE3377"
GREY = "#BBBBBB"
DARK_GREY = "#555555"


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def read_csv(archive: Path, member: str) -> pd.DataFrame:
    with tarfile.open(archive, "r:gz") as bundle:
        handle = bundle.extractfile(member)
        if handle is None:
            raise FileNotFoundError(f"{member} is missing from {archive.name}")
        return pd.read_csv(io.BytesIO(handle.read()))


def read_json(archive: Path, member: str) -> dict:
    with tarfile.open(archive, "r:gz") as bundle:
        handle = bundle.extractfile(member)
        if handle is None:
            raise FileNotFoundError(f"{member} is missing from {archive.name}")
        return json.loads(handle.read().decode("utf-8"))


def save_figure(figure: plt.Figure, stem: str, svg: bool = False) -> None:
    figure.savefig(OUTPUT / f"{stem}.png", dpi=300, facecolor="white")
    figure.savefig(OUTPUT / f"{stem}.pdf", facecolor="white")
    if svg:
        figure.savefig(OUTPUT / f"{stem}.svg", facecolor="white")
    plt.close(figure)


def panel_label(axis, label: str) -> None:
    axis.text(
        -0.08,
        1.04,
        label,
        transform=axis.transAxes,
        fontsize=10,
        fontweight="bold",
        va="bottom",
    )


def add_north_arrow(axis) -> None:
    axis.annotate(
        "N",
        xy=(0.94, 0.94),
        xytext=(0.94, 0.82),
        xycoords="axes fraction",
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
        arrowprops={"arrowstyle": "-|>", "color": "black", "lw": 1.0},
    )


def add_scale_bar(axis, length_m: float = 10_000) -> None:
    xmin, xmax = axis.get_xlim()
    ymin, ymax = axis.get_ylim()
    x0 = xmin + 0.07 * (xmax - xmin)
    y0 = ymin + 0.06 * (ymax - ymin)
    axis.plot([x0, x0 + length_m], [y0, y0], color="black", lw=2)
    axis.plot([x0, x0], [y0 - 0.006 * (ymax - ymin), y0 + 0.006 * (ymax - ymin)], color="black", lw=1)
    axis.plot(
        [x0 + length_m, x0 + length_m],
        [y0 - 0.006 * (ymax - ymin), y0 + 0.006 * (ymax - ymin)],
        color="black",
        lw=1,
    )
    axis.text(
        x0 + length_m / 2,
        y0 + 0.018 * (ymax - ymin),
        f"{length_m / 1000:g} km",
        ha="center",
        va="bottom",
        fontsize=7,
    )


def load_geodata() -> gpd.GeoDataFrame:
    geodata = gpd.read_file(DATA_PATH)
    with sqlite3.connect(DATA_PATH) as connection:
        identifiers = pd.read_sql_query(
            "SELECT fid, cat FROM NepalEqUSGSGallen ORDER BY fid",
            connection,
        )
    if len(identifiers) != len(geodata) or not np.array_equal(
        identifiers["cat"].to_numpy(),
        geodata["cat"].to_numpy(),
    ):
        raise RuntimeError("GeoPackage feature order does not match its attribute table.")
    geodata.insert(0, "fid", identifiers["fid"].to_numpy())
    geodata = geodata.loc[geodata["Slp_m"] > 10].copy()
    return geodata.sort_values("fid").reset_index(drop=True)


def plot_architecture() -> None:
    figure, axis = plt.subplots(figsize=(13.5, 5.0))
    axis.set_xlim(0, 16)
    axis.set_ylim(0, 7)
    axis.axis("off")

    def box(x, y, width, height, text, color, fontsize=9, edge="#333333"):
        patch = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.03,rounding_size=0.08",
            facecolor=color,
            edgecolor=edge,
            linewidth=1.0,
        )
        axis.add_patch(patch)
        axis.text(
            x + width / 2,
            y + height / 2,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            linespacing=1.35,
        )
        return patch

    def arrow(x1, y1, x2, y2, color="#444444", style="-|>", connection=None):
        axis.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle=style,
                mutation_scale=12,
                linewidth=1.2,
                color=color,
                connectionstyle=connection,
            )
        )

    box(
        0.2,
        4.5,
        2.1,
        1.35,
        "Input features\n12 numerical variables\n+ geology (GLG)",
        "#E8F1F8",
    )
    box(2.65, 4.5, 1.9, 1.35, "Preprocessing\nstandardization\n+ one-hot encoding", "#E6F4EA")
    box(
        4.9,
        4.35,
        2.7,
        1.65,
        "Neural backbone\nDense(64)\n+ 12 × [Dense(64)–BN–ReLU]",
        "#FFF4D6",
    )
    box(7.95, 4.5, 1.7, 1.35, "Latent layer\n2 units, ReLU", "#FCE8E6")
    box(10.05, 5.1, 1.2, 0.85, r"$C/t$", "#F8E8FF", fontsize=11)
    box(10.05, 3.9, 1.2, 0.85, r"$\phi$", "#F8E8FF", fontsize=11)
    box(
        11.65,
        3.9,
        1.55,
        2.05,
        "Newmark\nphysics layer\n\nFS → $a_c$ → $D$",
        "#E8F1F8",
    )
    box(8.8, 2.1, 1.4, 0.85, "Slope", "#E6F4EA")
    box(10.45, 2.1, 1.4, 0.85, "PGA", "#E6F4EA")
    box(13.65, 4.5, 1.75, 0.85, "Displacement $D$", "#FFF4D6")
    box(
        13.25,
        2.65,
        2.55,
        0.85,
        "Sigmoid\n" + r"$p=1/[1+\exp(5-D)]$",
        "#FCE8E6",
        fontsize=8,
    )
    box(13.65, 1.05, 1.75, 0.85, "Landslide\nprobability", "#F8E8FF", fontsize=8.5)

    arrow(2.3, 5.18, 2.65, 5.18)
    arrow(4.55, 5.18, 4.9, 5.18)
    arrow(7.6, 5.18, 7.95, 5.18)
    arrow(9.65, 5.18, 10.05, 5.52)
    arrow(9.65, 5.18, 10.05, 4.32)
    arrow(11.25, 5.52, 11.65, 5.28)
    arrow(11.25, 4.32, 11.65, 4.55)
    arrow(9.5, 2.95, 11.8, 3.9, connection="arc3,rad=-0.08")
    arrow(11.15, 2.95, 12.45, 3.9)
    arrow(13.2, 4.92, 13.65, 4.92)
    arrow(14.52, 4.5, 14.52, 3.5)
    arrow(14.52, 2.65, 14.52, 1.9)

    axis.text(
        0.25,
        6.55,
        "Code-based architecture of the reproduced PINN",
        fontsize=13,
        fontweight="bold",
        ha="left",
    )
    axis.text(
        0.25,
        6.16,
        "Slope and PGA are included among the input features and also enter the physical layer directly.",
        fontsize=8.5,
        color=DARK_GREY,
        ha="left",
    )
    save_figure(figure, "figure_2_1_pinn_architecture", svg=True)


def plot_sigmoid() -> None:
    displacement = np.linspace(0, 12, 600)
    probability = 1.0 / (1.0 + np.exp(5.0 - displacement))
    figure, axis = plt.subplots(figsize=(6.9, 4.2))
    axis.plot(displacement, probability, color=BLUE, lw=2)
    axis.axvline(5, color=ORANGE, linestyle="--", lw=1)
    axis.axhline(0.5, color=GREY, linestyle="--", lw=1)
    axis.scatter([5], [0.5], color=RED, zorder=4)
    axis.annotate(
        "$D=5$ cm, $p=0.5$",
        xy=(5, 0.5),
        xytext=(6.1, 0.32),
        arrowprops={"arrowstyle": "->", "color": DARK_GREY},
        fontsize=8,
    )
    axis.set(xlabel="Permanent displacement, $D$ (cm)", ylabel="Landslide probability, $p$", xlim=(0, 12), ylim=(0, 1))
    axis.grid(axis="both", color="#E6E6E6", lw=0.6)
    figure.tight_layout()
    save_figure(figure, "figure_2_2_displacement_probability")


def plot_data_and_spatial_folds(geodata: gpd.GeoDataFrame) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.5))

    non_landslide = geodata.loc[geodata["Landslide"] == 0]
    landslide = geodata.loc[geodata["Landslide"] == 1]
    non_landslide.plot(
        ax=axes[0],
        color="#D7D7D7",
        edgecolor="none",
        rasterized=True,
    )
    landslide.plot(
        ax=axes[0],
        color=RED,
        edgecolor="none",
        rasterized=True,
    )
    axes[0].legend(
        handles=[
            Patch(facecolor="#D7D7D7", label=f"Non-landslide (n={len(non_landslide):,})"),
            Patch(facecolor=RED, label=f"Landslide (n={len(landslide):,})"),
        ],
        loc="lower right",
        frameon=True,
    )
    axes[0].set_title("Landslide inventory")

    fold_values = sorted(int(value) for value in geodata["id"].dropna().unique())
    fold_cmap = ListedColormap(plt.get_cmap("tab10").colors[: len(fold_values)])
    norm = BoundaryNorm(np.arange(0.5, len(fold_values) + 1.5), fold_cmap.N)
    geodata.assign(fold=geodata["id"].astype(int)).plot(
        column="fold",
        ax=axes[1],
        cmap=fold_cmap,
        norm=norm,
        edgecolor="none",
        rasterized=True,
    )
    axes[1].legend(
        handles=[
            Patch(facecolor=fold_cmap(index - 1), label=f"Fold {index}")
            for index in fold_values
        ],
        ncol=2,
        loc="lower right",
        frameon=True,
        columnspacing=0.8,
        handlelength=1.2,
    )
    axes[1].set_title("Ten spatial cross-validation regions")

    for index, axis in enumerate(axes):
        panel_label(axis, chr(ord("A") + index))
        axis.set_axis_off()
        axis.set_aspect("equal")
        add_north_arrow(axis)
        add_scale_bar(axis)

    figure.suptitle(
        "Gorkha earthquake-induced landslide slope units (slope > 10°)",
        y=0.98,
        fontsize=11,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    save_figure(figure, "figure_3_1_data_spatial_partitions")


def plot_experiment_workflow() -> None:
    figure, axis = plt.subplots(figsize=(12.3, 5.1))
    axis.set_xlim(0, 15)
    axis.set_ylim(0, 6)
    axis.axis("off")

    def box(x, y, width, height, text, color):
        patch = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            facecolor=color,
            edgecolor="#333333",
            linewidth=1,
        )
        axis.add_patch(patch)
        axis.text(
            x + width / 2,
            y + height / 2,
            text,
            ha="center",
            va="center",
            fontsize=8.5,
            linespacing=1.3,
        )

    def arrow(x1, y1, x2, y2, connection=None):
        axis.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>",
                mutation_scale=12,
                linewidth=1.1,
                color="#444444",
                connectionstyle=connection,
            )
        )

    box(0.2, 3.9, 2.0, 1.2, "GeoPackage\n16,533 slope units", "#E8F1F8")
    box(2.7, 3.9, 2.0, 1.2, "Filter slope > 10°\n14,925 units", "#E6F4EA")
    box(5.2, 3.9, 2.0, 1.2, "Preprocessing\nnormalization + GLG encoding", "#FFF4D6")
    box(7.7, 3.9, 2.0, 1.2, "Main split\n70% / 15% / 15%", "#FCE8E6")
    box(10.2, 3.9, 2.0, 1.2, "PINN training\n100 epochs, batch 32", "#F8E8FF")
    box(12.7, 3.9, 2.0, 1.2, "Independent test\nmetrics + products", "#E8F1F8")

    box(4.0, 1.25, 2.3, 1.2, "Random 10-fold CV\nwithin-region stability", "#E6F4EA")
    box(6.7, 1.25, 2.3, 1.2, "Spatial 10-fold CV\nregional generalization", "#FFF4D6")
    box(9.4, 1.25, 2.3, 1.2, "Bootstrap × 50\n50% subsampling", "#FCE8E6")
    box(12.1, 1.25, 2.3, 1.2, "Improvement tests\nMLP, fusion, Dropout", "#F8E8FF")

    for x in [2.2, 4.7, 7.2, 9.7, 12.2]:
        arrow(x, 4.5, x + 0.5, 4.5)
    arrow(8.7, 3.9, 5.15, 2.45, connection="arc3,rad=0.05")
    arrow(8.7, 3.9, 7.85, 2.45)
    arrow(8.7, 3.9, 10.55, 2.45)
    arrow(11.2, 3.9, 13.25, 2.45)

    axis.text(0.2, 5.55, "Reproduction and improvement experiment workflow", fontsize=13, fontweight="bold")
    axis.text(
        0.2,
        0.55,
        "All evaluation products were saved as histories, fold metrics, predictions, checkpoints and spatial outputs.",
        fontsize=8.5,
        color=DARK_GREY,
    )
    save_figure(figure, "figure_3_2_experiment_workflow", svg=True)


def plot_main_performance() -> None:
    predictions = read_csv(
        BASE_ARCHIVE,
        "outputs/main_seed42_bs32/test_predictions.csv",
    )
    target = predictions["Landslide"].to_numpy(dtype=int)
    probability = predictions["probability"].to_numpy(dtype=float)
    binary = predictions["prediction"].to_numpy(dtype=int)

    fpr, tpr, _ = roc_curve(target, probability)
    precision, recall, _ = precision_recall_curve(target, probability)
    auc = roc_auc_score(target, probability)
    ap = average_precision_score(target, probability)
    matrix = confusion_matrix(target, binary)
    prevalence = target.mean()

    figure, axes = plt.subplots(2, 2, figsize=(9.2, 7.3))

    axes[0, 0].plot(fpr, tpr, color=BLUE, label=f"ROC-AUC = {auc:.4f}")
    axes[0, 0].plot([0, 1], [0, 1], "--", color=GREY, lw=1)
    axes[0, 0].set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1))
    axes[0, 0].legend(frameon=False, loc="lower right")
    axes[0, 0].set_title("ROC curve")

    axes[0, 1].plot(recall, precision, color=ORANGE, label=f"AP = {ap:.4f}")
    axes[0, 1].axhline(prevalence, linestyle="--", color=GREY, lw=1, label=f"Positive rate = {prevalence:.4f}")
    axes[0, 1].set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    axes[0, 1].legend(frameon=False, loc="upper right")
    axes[0, 1].set_title("Precision–recall curve")

    image = axes[1, 0].imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            axes[1, 0].text(
                column,
                row,
                f"{matrix[row, column]:,}",
                ha="center",
                va="center",
                fontsize=11,
                color="white" if matrix[row, column] > matrix.max() / 2 else "black",
            )
    axes[1, 0].set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Non-landslide", "Landslide"],
        yticklabels=["Non-landslide", "Landslide"],
        xlabel="Predicted class",
        ylabel="True class",
    )
    axes[1, 0].set_title("Confusion matrix at threshold 0.5")
    figure.colorbar(image, ax=axes[1, 0], fraction=0.046, pad=0.04)

    bins = np.linspace(0, 1, 31)
    axes[1, 1].hist(
        probability[target == 0],
        bins=bins,
        density=True,
        histtype="stepfilled",
        alpha=0.45,
        color=BLUE,
        label="Non-landslide",
    )
    axes[1, 1].hist(
        probability[target == 1],
        bins=bins,
        density=True,
        histtype="step",
        lw=1.8,
        color=RED,
        label="Landslide",
    )
    axes[1, 1].axvline(0.5, color=DARK_GREY, linestyle="--", lw=1, label="Threshold = 0.5")
    axes[1, 1].set(xlabel="Predicted probability", ylabel="Density", xlim=(0, 1))
    axes[1, 1].legend(frameon=False)
    axes[1, 1].set_title("Prediction probability distributions")

    for label, axis in zip(["A", "B", "C", "D"], axes.flat):
        panel_label(axis, label)
    figure.tight_layout()
    save_figure(figure, "figure_4_1_main_model_performance")


def jittered_distribution(axis, values_by_group, labels, ylabel, colors) -> None:
    positions = np.arange(1, len(values_by_group) + 1)
    box = axis.boxplot(
        values_by_group,
        positions=positions,
        widths=0.48,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "lw": 1.2},
        whiskerprops={"color": DARK_GREY},
        capprops={"color": DARK_GREY},
    )
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
    offsets = np.linspace(-0.09, 0.09, max(len(values) for values in values_by_group))
    for position, values, color in zip(positions, values_by_group, colors):
        axis.scatter(
            position + offsets[: len(values)],
            values,
            color=color,
            edgecolor="white",
            linewidth=0.4,
            s=28,
            zorder=3,
        )
    axis.set_xticks(positions)
    axis.set_xticklabels(labels)
    axis.set_ylabel(ylabel)
    axis.grid(axis="y", color="#E8E8E8", lw=0.6)


def plot_overfitting_and_cv() -> None:
    history = read_csv(
        BASE_ARCHIVE,
        "outputs/main_seed42_bs32/checkpoint/history.csv",
    )
    random_metrics = read_csv(
        BASE_ARCHIVE,
        "outputs/cv_random_bs32/fold_metrics.csv",
    )
    spatial_metrics = read_csv(
        BASE_ARCHIVE,
        "outputs/cv_spatial_bs32/fold_metrics.csv",
    )

    figure = plt.figure(figsize=(9.4, 7.0))
    grid = figure.add_gridspec(2, 3, height_ratios=[1.2, 1])
    training_axis = figure.add_subplot(grid[0, :])
    auc_axis = figure.add_subplot(grid[1, 0])
    ap_axis = figure.add_subplot(grid[1, 1])
    f1_axis = figure.add_subplot(grid[1, 2])

    epochs = history["epoch"].to_numpy() + 1
    training_axis.plot(epochs, history["auc"], color=BLUE, label="Training AUC")
    training_axis.plot(epochs, history["val_auc"], color=ORANGE, label="Validation AUC")
    best_index = int(history["val_auc"].idxmax())
    best_epoch = int(history.loc[best_index, "epoch"]) + 1
    best_auc = float(history.loc[best_index, "val_auc"])
    training_axis.scatter([best_epoch], [best_auc], color=RED, zorder=4)
    training_axis.annotate(
        f"Best validation AUC\nEpoch {best_epoch}: {best_auc:.4f}",
        xy=(best_epoch, best_auc),
        xytext=(best_epoch + 8, best_auc - 0.10),
        arrowprops={"arrowstyle": "->", "color": DARK_GREY},
        fontsize=8,
    )
    training_axis.set(xlabel="Epoch", ylabel="AUC", xlim=(1, epochs.max()), ylim=(0.5, 1.01))
    training_axis.legend(frameon=False, ncol=2, loc="lower right")
    training_axis.grid(axis="y", color="#E8E8E8", lw=0.6)
    training_axis.set_title("Original PINN training behavior")

    groups = ["Random 10-fold", "Spatial 10-fold"]
    colors = [BLUE, ORANGE]
    jittered_distribution(
        auc_axis,
        [random_metrics["roc_auc"], spatial_metrics["roc_auc"]],
        groups,
        "ROC-AUC",
        colors,
    )
    jittered_distribution(
        ap_axis,
        [random_metrics["average_precision"], spatial_metrics["average_precision"]],
        groups,
        "Average precision",
        colors,
    )
    jittered_distribution(
        f1_axis,
        [random_metrics["f1"], spatial_metrics["f1"]],
        groups,
        "F1 score",
        colors,
    )
    for axis in [auc_axis, ap_axis, f1_axis]:
        axis.tick_params(axis="x", rotation=18)

    for label, axis in zip(["A", "B", "C", "D"], [training_axis, auc_axis, ap_axis, f1_axis]):
        panel_label(axis, label)
    figure.tight_layout()
    save_figure(figure, "figure_4_2_overfitting_cross_validation")


def plot_bootstrap_geotechnical(geodata: gpd.GeoDataFrame) -> None:
    bootstrap = read_csv(
        BASE_ARCHIVE,
        "outputs/bootstrap_bs32/geotechnical_summary.csv",
    )
    merged = geodata.merge(bootstrap, on="fid", how="inner", validate="one_to_one")
    cohesion_columns = [
        "cohesion_kpa_per_m_q05",
        "cohesion_kpa_per_m_median",
        "cohesion_kpa_per_m_q95",
    ]
    friction_columns = [
        "internal_friction_deg_q05",
        "internal_friction_deg_median",
        "internal_friction_deg_q95",
    ]
    titles = ["5th percentile", "Median", "95th percentile"]

    cohesion_values = merged[cohesion_columns].to_numpy().ravel()
    cohesion_vmin = 0.0
    cohesion_vmax = float(np.nanquantile(cohesion_values, 0.99))
    friction_values = merged[friction_columns].to_numpy().ravel()
    friction_vmin = float(np.nanmin(friction_values))
    friction_vmax = float(np.nanmax(friction_values))

    figure, axes = plt.subplots(2, 3, figsize=(12, 7.8))
    row_specs = [
        (cohesion_columns, "viridis", cohesion_vmin, cohesion_vmax, r"$C/t$ (kPa m$^{-1}$)"),
        (friction_columns, "magma", friction_vmin, friction_vmax, r"$\phi$ (degrees)"),
    ]
    for row, (columns, color_map, minimum, maximum, label) in enumerate(row_specs):
        last_collection = None
        for column_index, (axis, column, title) in enumerate(zip(axes[row], columns, titles)):
            merged.plot(
                column=column,
                ax=axis,
                cmap=color_map,
                vmin=minimum,
                vmax=maximum,
                edgecolor="none",
                rasterized=True,
            )
            last_collection = axis.collections[-1]
            axis.set_axis_off()
            axis.set_aspect("equal")
            axis.set_title(title)
            panel_label(axis, chr(ord("A") + row * 3 + column_index))
            add_north_arrow(axis)
            add_scale_bar(axis)
        colorbar = figure.colorbar(
            last_collection,
            ax=axes[row, :].tolist(),
            orientation="horizontal",
            fraction=0.045,
            pad=0.02,
            aspect=45,
        )
        colorbar.set_label(label)
    figure.suptitle("Bootstrap distributions of latent geotechnical parameters", fontsize=11, y=0.985)
    figure.text(
        0.5,
        0.01,
        f"Note: The shared $C/t$ color scale is capped at the 99th percentile ({cohesion_vmax:.2f} kPa m$^{{-1}}$); larger values are saturated.",
        ha="center",
        fontsize=7.5,
        color=DARK_GREY,
    )
    figure.subplots_adjust(left=0.02, right=0.98, top=0.94, bottom=0.07, wspace=0.02, hspace=0.12)
    save_figure(figure, "figure_4_3_bootstrap_geotechnical_parameters")


def plot_main_spatial_products(geodata: gpd.GeoDataFrame) -> None:
    products = read_csv(
        BASE_ARCHIVE,
        "outputs/main_seed42_bs32/all_products.csv",
    )
    merged = geodata.merge(products, on="fid", how="inner", validate="one_to_one")
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    specs = [
        ("critical_acceleration_ms2", "Critical acceleration", "cividis", r"$a_c$ (m s$^{-2}$)"),
        ("probability", "Landslide susceptibility", "inferno", "Probability"),
    ]
    for index, (axis, (column, title, color_map, label)) in enumerate(zip(axes, specs)):
        merged.plot(
            column=column,
            ax=axis,
            cmap=color_map,
            vmin=float(merged[column].min()),
            vmax=float(merged[column].max()),
            edgecolor="none",
            rasterized=True,
        )
        collection = axis.collections[-1]
        colorbar = figure.colorbar(collection, ax=axis, orientation="horizontal", fraction=0.05, pad=0.02, aspect=35)
        colorbar.set_label(label)
        axis.set_axis_off()
        axis.set_aspect("equal")
        axis.set_title(title)
        panel_label(axis, chr(ord("A") + index))
        add_north_arrow(axis)
        add_scale_bar(axis)
    figure.tight_layout()
    save_figure(figure, "figure_4_4_critical_acceleration_susceptibility")


def plot_dropout_ablation() -> None:
    histories = {
        "Original PINN": read_csv(
            BASE_ARCHIVE,
            "outputs/main_seed42_bs32/checkpoint/history.csv",
        ),
        "Dropout 0.05": read_csv(
            DROPOUT_ARCHIVE,
            "outputs/pinn_dropout005_seed42_bs32/checkpoint/history.csv",
        ),
        "Dropout 0.10": read_csv(
            DROPOUT_ARCHIVE,
            "outputs/pinn_dropout010_seed42_bs32/checkpoint/history.csv",
        ),
    }
    metrics = {
        "Original PINN": read_json(
            BASE_ARCHIVE,
            "outputs/main_seed42_bs32/test_metrics.json",
        ),
        "Dropout 0.05": read_json(
            DROPOUT_ARCHIVE,
            "outputs/pinn_dropout005_seed42_bs32/test_metrics.json",
        ),
        "Dropout 0.10": read_json(
            DROPOUT_ARCHIVE,
            "outputs/pinn_dropout010_seed42_bs32/test_metrics.json",
        ),
    }
    colors = {"Original PINN": BLUE, "Dropout 0.05": ORANGE, "Dropout 0.10": TEAL}
    styles = {"Original PINN": "-", "Dropout 0.05": "--", "Dropout 0.10": ":"}

    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw={"width_ratios": [1.2, 1]})
    for label, history in histories.items():
        epochs = history["epoch"].to_numpy() + 1
        axes[0].plot(
            epochs,
            history["val_auc"],
            color=colors[label],
            linestyle=styles[label],
            label=label,
        )
        best_index = int(history["val_auc"].idxmax())
        axes[0].scatter(
            history.loc[best_index, "epoch"] + 1,
            history.loc[best_index, "val_auc"],
            color=colors[label],
            s=24,
            zorder=4,
        )
    axes[0].set(xlabel="Epoch", ylabel="Validation AUC", xlim=(1, 100), ylim=(0.65, 0.9))
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", color="#E8E8E8", lw=0.6)
    axes[0].set_title("Validation AUC curves")

    metric_names = ["roc_auc", "average_precision", "f1", "brier_score"]
    display_names = ["ROC-AUC", "AP", "F1", "Brier"]
    x = np.arange(len(metric_names))
    width = 0.24
    for offset, label in zip([-width, 0, width], metrics):
        values = [metrics[label][name] for name in metric_names]
        bars = axes[1].bar(
            x + offset,
            values,
            width,
            color=colors[label],
            label=label,
            edgecolor="black",
            linewidth=0.35,
        )
        axes[1].bar_label(bars, labels=[f"{value:.3f}" for value in values], padding=2, fontsize=6.5, rotation=90)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(display_names)
    axes[1].set_ylabel("Metric value")
    axes[1].set_ylim(0, 1.02)
    axes[1].grid(axis="y", color="#E8E8E8", lw=0.6)
    axes[1].set_title("Independent-test metrics")
    axes[1].text(
        0.5,
        -0.19,
        "Higher is better for ROC-AUC, AP and F1; lower is better for Brier.",
        transform=axes[1].transAxes,
        ha="center",
        fontsize=7,
        color=DARK_GREY,
    )
    for label, axis in zip(["A", "B"], axes):
        panel_label(axis, label)
    figure.tight_layout()
    save_figure(figure, "figure_5_1_dropout_ablation")


def paired_metric_plot(axis, base, improved, metric_label, negative_fold) -> None:
    x_positions = [0, 1]
    for fold in base.index:
        old = float(base.loc[fold])
        new = float(improved.loc[fold])
        is_negative = new < old
        color = RED if is_negative else "#9A9A9A"
        linewidth = 2.0 if is_negative else 1.0
        axis.plot(x_positions, [old, new], color=color, lw=linewidth, alpha=0.9, zorder=1)
        axis.scatter(
            x_positions,
            [old, new],
            color=[BLUE, ORANGE],
            edgecolor="white",
            linewidth=0.5,
            s=35,
            zorder=2,
        )
        if int(fold) == negative_fold:
            delta = new - old
            axis.annotate(
                f"Fold {fold}: {delta:+.4f}",
                xy=(1, new),
                xytext=(-95, 24),
                textcoords="offset points",
                arrowprops={"arrowstyle": "->", "color": RED, "lw": 1},
                color=RED,
                fontsize=8,
                fontweight="bold",
            )
    axis.set_xticks(x_positions)
    axis.set_xticklabels(["Original PINN", "Dropout 0.05"])
    axis.set_ylabel(metric_label)
    axis.grid(axis="y", color="#E8E8E8", lw=0.6)
    axis.set_xlim(-0.15, 1.15)


def plot_spatial_fold_pairs() -> None:
    base = read_csv(
        BASE_ARCHIVE,
        "outputs/cv_spatial_bs32/fold_metrics.csv",
    ).set_index("fold")
    improved = read_csv(
        SPATIAL_DROPOUT_ARCHIVE,
        "outputs/cv_spatial_dropout005_bs32/fold_metrics.csv",
    ).set_index("fold")

    figure, axes = plt.subplots(1, 2, figsize=(9.5, 4.7))
    paired_metric_plot(
        axes[0],
        base["roc_auc"],
        improved["roc_auc"],
        "ROC-AUC",
        negative_fold=6,
    )
    axes[0].set_title("Fold-level ROC-AUC")
    paired_metric_plot(
        axes[1],
        base["average_precision"],
        improved["average_precision"],
        "Average precision",
        negative_fold=10,
    )
    axes[1].set_title("Fold-level average precision")
    axes[0].legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE, markeredgecolor="white", label="Original PINN"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=ORANGE, markeredgecolor="white", label="Dropout 0.05"),
            Line2D([0], [0], color=RED, lw=2, label="Performance decrease"),
        ],
        frameon=False,
        loc="lower left",
    )
    for label, axis in zip(["A", "B"], axes):
        panel_label(axis, label)
    figure.tight_layout()
    save_figure(figure, "figure_5_2_spatial_fold_pairs")


def write_manifest() -> None:
    text = """# 最终报告图件清单

以下图件均由本复现保存的真实数据或当前源码生成，没有重新训练模型。

| 文件 | 类型 | 直接来源 | 建议位置 |
|---|---|---|---|
| `figure_2_1_pinn_architecture` | 源码结构示意图，可用Visio导入SVG | `src/landslide_pinn/model.py` | 2.1模型架构末尾 |
| `figure_2_2_displacement_probability` | 公式计算图 | 式（2.4） | 式（2.4）后，可选 |
| `figure_3_1_data_spatial_partitions` | 实际空间数据图 | `data/raw/NepalEqUSGSGallen.gpkg` | 3.2数据划分表之后 |
| `figure_3_2_experiment_workflow` | 源码与实验记录示意图，可用Visio导入SVG | `train.py`、`cross_validate.py`、`bootstrap_geotechnical.py` | 3.3末尾，可选 |
| `figure_4_1_main_model_performance` | 实验结果图 | `main_seed42_bs32/test_predictions.csv` | 表4.1之后 |
| `figure_4_2_overfitting_cross_validation` | 训练与十折结果图 | 主模型`history.csv`、随机/空间十折`fold_metrics.csv` | 4.2末尾 |
| `figure_4_3_bootstrap_geotechnical_parameters` | Bootstrap六联空间图 | `bootstrap_bs32/geotechnical_summary.csv`与GeoPackage | 4.3岩土参数讨论后 |
| `figure_4_4_critical_acceleration_susceptibility` | 物理输出空间图 | `main_seed42_bs32/all_products.csv`与GeoPackage | 4.3或附录，可选 |
| `figure_5_1_dropout_ablation` | 消融结果图 | 三个模型的`history.csv`与`test_metrics.json` | 表5.1之后 |
| `figure_5_2_spatial_fold_pairs` | 空间十折配对图 | 原始与Dropout 0.05空间十折`fold_metrics.csv` | 表5.2之后 |

## 数据来源说明

- 原始空间数据：Zenodo record 14626080，文件`NepalEqUSGSGallen.gpkg`。
- 主模型、随机十折、空间十折和Bootstrap：`landslide-pinn-results-20260612.tar.gz`。
- Dropout 0.05与0.10：`dropout-ablation-results.tar.gz`。
- Dropout 0.05空间十折：`spatial-dropout005-results.tar.gz`。
- 架构图与流程图是根据本复现源码绘制的示意图，不是从原论文复制的图片。
- PINN–MLP权重搜索图未生成，因为现有归档没有`validation_weight_search.csv`，不能用测试集结果替代验证集搜索结果。

## 排版建议

- Word优先插入PNG；PDF用于打印或后续矢量排版。
- 架构图和流程图另有SVG，可直接导入Visio后拆分、重绘或调整中文标签。
- Bootstrap图的`C/t`色标在全体六联数据的99%分位处截断，极端值以饱和颜色显示，图注必须保留这一说明。
"""
    (OUTPUT / "FIGURE_SOURCES.md").write_text(text, encoding="utf-8")


def main() -> None:
    configure_style()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    geodata = load_geodata()
    plot_architecture()
    plot_sigmoid()
    plot_data_and_spatial_folds(geodata)
    plot_experiment_workflow()
    plot_main_performance()
    plot_overfitting_and_cv()
    plot_bootstrap_geotechnical(geodata)
    plot_main_spatial_products(geodata)
    plot_dropout_ablation()
    plot_spatial_fold_pairs()
    write_manifest()
    print(f"Generated report figures in {OUTPUT}")


if __name__ == "__main__":
    main()
