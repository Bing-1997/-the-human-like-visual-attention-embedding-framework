#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Redraw Figure 8 directly from validated RSM files:
- Exact original preprocessing and r calculation (no permutation for observed r)
- Correct layer mapping per architecture
- Delta strictly computed as GVA r minus baseline r
- Unified fixed value ranges, abbreviated region labels, significance stars
- Exports full tables and 5-row integrated heatmap
"""
import pathlib
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

ROOT = pathlib.Path(r"E:\EEG-RSA")
RSM_DIR = ROOT / "RSM"
OUT_DIR = ROOT / "redrawn_figure8"
FIG_DIR = OUT_DIR / "figures"
STATS_PATH = ROOT / "RSA_corrected" / "all_rsa_results_full.csv"
OUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

REGIONS = ["F", "P", "T", "O"]
LAYER_NAMES = {0: "P3", 1: "P4", 2: "P5"}

# Fixed unified value ranges, cover all data and ensure full comparability
GLOBAL_R_MIN = -0.05
GLOBAL_R_MAX = 0.05
GLOBAL_DELTA_MIN = -0.03
GLOBAL_DELTA_MAX = 0.03

# Model config: display name, file prefix, stats name, RSM layer numbers
MODEL_CONFIG = [
    ("Faster R-CNN", "frcnn", "frcnn", [4, 5, 6]),
    ("YOLOv5", "yolo5", "yolo5", [3, 4, 5]),
    ("RetinaNet", "retinanet", "retinanet", [3, 4, 5]),
    ("CenterNet", "centernet", "centernet", [3, 4, 5]),
    ("YOLOv8", "yolo8", "yolo8", [3, 4, 5]),
]


def get_star(p: float) -> str:
    """Return significance stars based on adjusted p-value."""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def make_annot(r_df: pd.DataFrame, p_df: pd.DataFrame) -> pd.DataFrame:
    """Combine 3-decimal r value and significance stars as annotation."""
    annot = pd.DataFrame(index=r_df.index, columns=r_df.columns, dtype=str)
    for region in r_df.index:
        for layer in r_df.columns:
            val = r_df.loc[region, layer]
            p = p_df.loc[region, layer]
            annot.loc[region, layer] = f"{val:.3f}{get_star(p)}"
    return annot


def load_and_preprocess(csv_path: pathlib.Path):
    """Exact original load_rsm logic: row-wise Min-Max normalization."""
    df = pd.read_csv(csv_path, index_col=0)
    arr = df.apply(lambda x: (x - x.min()) / (x.max() - x.min() + 1e-8), axis=1).values
    return arr


def compute_r_single_layer(eeg_rsms: dict, model_rsm: np.ndarray):
    """Compute r for one layer across all four regions, return Series indexed by region."""
    result = pd.Series(index=REGIONS, dtype=float)
    triu_mask = np.triu_indices_from(model_rsm, k=1)
    model_v = model_rsm[triu_mask]
    model_ranks = np.argsort(np.argsort(model_v))

    for region in REGIONS:
        eeg_arr = eeg_rsms[region]
        eeg_v = eeg_arr[triu_mask]
        eeg_ranks = np.argsort(np.argsort(eeg_v))
        r, _ = pearsonr(eeg_ranks, model_ranks)
        result.loc[region] = r
    return result


def main():
    # Load precomputed adjusted p-values
    stats_df = pd.read_csv(STATS_PATH)

    # Preload all EEG RSMs
    eeg_rsms = {}
    for region in REGIONS:
        eeg_rsms[region] = load_and_preprocess(RSM_DIR / f"rsm_EEG_{region}.csv")

    all_model_data = []
    all_summary = []

    for display_name, base_prefix, stats_name, layer_nums in MODEL_CONFIG:
        base_r_full = pd.DataFrame(index=REGIONS, columns=[0, 1, 2], dtype=float)
        gva_r_full = base_r_full.copy()

        for col_idx, layer_num in enumerate(layer_nums):
            base_rsm = load_and_preprocess(RSM_DIR / f"rsm_{base_prefix}_{layer_num}.csv")
            gva_rsm = load_and_preprocess(RSM_DIR / f"rsm_{base_prefix}hva_{layer_num}.csv")
            base_r_col = compute_r_single_layer(eeg_rsms, base_rsm)
            gva_r_col = compute_r_single_layer(eeg_rsms, gva_rsm)
            base_r_full.iloc[:, col_idx] = base_r_col.values
            gva_r_full.iloc[:, col_idx] = gva_r_col.values

        delta_r = gva_r_full - base_r_full

        # Set layer labels, keep region abbreviations
        for df in (base_r_full, gva_r_full, delta_r):
            df.columns = [LAYER_NAMES[x] for x in df.columns]

        # Extract p-value matrices for this model
        model_stats = stats_df[stats_df["model"] == stats_name].reset_index(drop=True)
        base_p = base_r_full.copy()
        gva_p = gva_r_full.copy()
        delta_p = delta_r.copy()

        for i, row in model_stats.iterrows():
            region = row["region"]
            layer_idx = int(row["layer"]) - 3 if stats_name != "frcnn" else int(row["layer"]) - 4
            layer_name = LAYER_NAMES[layer_idx]
            base_p.loc[region, layer_name] = row["baseline_p_adj_global"]
            gva_p.loc[region, layer_name] = row["gva_p_adj_global"]
            delta_p.loc[region, layer_name] = row["delta_p_adj_global"]

        # Generate star annotations
        base_annot = make_annot(base_r_full, base_p)
        gva_annot = make_annot(gva_r_full, gva_p)
        delta_annot = make_annot(delta_r, delta_p)

        # Save individual Excel tables
        with pd.ExcelWriter(OUT_DIR / f"rsa_table_{base_prefix}.xlsx") as writer:
            base_r_full.to_excel(writer, sheet_name="baseline_r")
            gva_r_full.to_excel(writer, sheet_name="gva_r")
            delta_r.to_excel(writer, sheet_name="delta_r")

        all_model_data.append((
            base_r_full, gva_r_full, delta_r,
            base_annot, gva_annot, delta_annot
        ))

        for region in delta_r.index:
            for layer in delta_r.columns:
                all_summary.append({
                    "model": display_name,
                    "region": region,
                    "layer": layer,
                    "baseline_r": base_r_full.loc[region, layer],
                    "gva_r": gva_r_full.loc[region, layer],
                    "delta_r": delta_r.loc[region, layer]
                })

    # Larger figure size for bigger cells, no crowding
    n_rows = len(MODEL_CONFIG)
    fig, axes = plt.subplots(
        nrows=n_rows, ncols=3,
        figsize=(10, 14),
        constrained_layout=True
    )

    for row_idx, (base_df, gva_df, delta_df, base_ann, gva_ann, delta_ann) in enumerate(all_model_data):
        ax_base, ax_gva, ax_delta = axes[row_idx]

        # Baseline: no colorbar, use shared scale from GVA axis
        sns.heatmap(
            base_df, ax=ax_base, cmap="coolwarm",
            vmin=GLOBAL_R_MIN, vmax=GLOBAL_R_MAX,
            annot=base_ann, fmt="",
            cbar=False,
            annot_kws={"size": 10}
        )
        ax_base.set_title("")
        ax_base.set_ylabel("")
        ax_base.tick_params(axis="both", labelsize=11)

        # GVA: keep colorbar, shared identical value range
        sns.heatmap(
            gva_df, ax=ax_gva, cmap="coolwarm",
            vmin=GLOBAL_R_MIN, vmax=GLOBAL_R_MAX,
            annot=gva_ann, fmt="",
            cbar=True,
            cbar_kws={"label": "Spearman r", "shrink": 0.8},
            annot_kws={"size": 10}
        )
        ax_gva.set_title("")
        ax_gva.set_ylabel("")
        ax_gva.set_yticklabels([])
        ax_gva.tick_params(axis="both", labelsize=11)

        # Change: independent colorbar, unified delta range
        sns.heatmap(
            delta_df, ax=ax_delta, cmap="RdBu_r",
            vmin=GLOBAL_DELTA_MIN, vmax=GLOBAL_DELTA_MAX,
            annot=delta_ann, fmt="",
            cbar=True,
            cbar_kws={"label": "Change in Spearman r", "shrink": 0.8},
            annot_kws={"size": 10}
        )
        ax_delta.set_title("")
        ax_delta.set_ylabel("")
        ax_delta.set_yticklabels([])
        ax_delta.tick_params(axis="both", labelsize=11)

    fig.savefig(FIG_DIR / "Figure8_corrected_integrated.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    pd.DataFrame(all_summary).to_csv(OUT_DIR / "all_rsa_full_summary.csv", index=False)
    print(f"All corrected figures and tables saved to: {OUT_DIR}")
    print(f"Integrated figure: {FIG_DIR / 'Figure8_corrected_integrated.png'}")


if __name__ == "__main__":
    main()
