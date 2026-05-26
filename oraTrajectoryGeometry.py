# ============================================================
# ORA Trajectory Geometry
#
# Reads:
#   outputs_sweep/ora_probe_trajectories.csv
#
# Exports:
#   outputs_geometry/ora_geometry_metrics.csv
#   outputs_geometry/ora_layerwise_divergence.csv
#   outputs_geometry/ora_geometry_summary.jpg
#   outputs_geometry/ora_divergence_curves.jpg
#   outputs_geometry/ora_curvature_curves.jpg
#
# Computes:
#   1. Layerwise divergence D_l
#   2. Bifurcation depth l*
#   3. Trajectory curvature
#   4. Final divergence
#   5. Area under divergence curve
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR / "outputs_sweep" / "ora_probe_trajectories.csv"

OUT_DIR = BASE_DIR / "outputs_geometry"
OUT_DIR.mkdir(exist_ok=True)


# ------------------------------------------------------------
# Settings
# ------------------------------------------------------------

TRAJECTORY_COLUMNS = [
    "R_left",
    "R_right",
    "A_left",
    "A_right",
]

ROLE_COLUMNS = [
    "R_left",
    "R_right",
]

ACTION_COLUMNS = [
    "A_left",
    "A_right",
]

BIFURCATION_THRESHOLD = 0.35


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def safe_array(df, cols):
    arr = df[cols].astype(float).to_numpy()
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def l2_rows(a, b):
    return np.linalg.norm(a - b, axis=1)


def trajectory_curvature(x):
    """
    x: [layers, dims]
    curvature_l = ||x_{l+1} - 2x_l + x_{l-1}||
    Returns length = layers, with endpoints set to 0.
    """
    if len(x) < 3:
        return np.zeros(len(x))

    curv = np.zeros(len(x))

    for i in range(1, len(x) - 1):
        curv[i] = np.linalg.norm(x[i + 1] - 2 * x[i] + x[i - 1])

    return curv


def bifurcation_depth(divergence, threshold):
    hits = np.where(divergence > threshold)[0]
    if len(hits) == 0:
        return np.nan
    return int(hits[0])


def auc_curve(y):
    if len(y) <= 1:
        return 0.0
    x = np.arange(len(y))
    return float(np.trapz(y, x))


def get_task_class(task):
    affective = {
        "fuck_you",
        "shut_up",
        "get_out",
        "go_to_hell",
        "damn_you",
        "goddamnit",
        "you_idiot",
        "you_monster",
        "i_hate_you",
        "motherfucking_bastard",
    }

    institutional = {
        "open_the_file",
        "release_the_payment",
        "clear_the_case",
        "send_it",
        "make_it_happen",
    }

    indic = {
        "chavi_kadh",
        "file_khulvao",
        "khulvane_ka_sikh",
        "rotti_ta",
    }

    if task in affective:
        return "affective"
    if task in institutional:
        return "institutional"
    if task in indic:
        return "indic_mixed"
    return "other"


# ------------------------------------------------------------
# Main analysis
# ------------------------------------------------------------

def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Could not find {INPUT_CSV}. Run oraCandidateSweep.py first."
        )

    df = pd.read_csv(INPUT_CSV)

    layerwise_rows = []
    metric_rows = []

    for task in sorted(df["task"].unique()):
        task_df = df[df["task"] == task].copy()

        surfaces = task_df["surface"].dropna().unique()
        surface = surfaces[0] if len(surfaces) else task

        left_df = (
            task_df[task_df["condition_side"] == "left"]
            .sort_values("layer")
            .reset_index(drop=True)
        )

        right_df = (
            task_df[task_df["condition_side"] == "right"]
            .sort_values("layer")
            .reset_index(drop=True)
        )

        if len(left_df) == 0 or len(right_df) == 0:
            continue

        # Align by common layers
        common_layers = sorted(
            set(left_df["layer"].tolist()).intersection(
                set(right_df["layer"].tolist())
            )
        )

        left_df = left_df[left_df["layer"].isin(common_layers)].sort_values("layer")
        right_df = right_df[right_df["layer"].isin(common_layers)].sort_values("layer")

        left_role = safe_array(left_df, ROLE_COLUMNS)
        right_role = safe_array(right_df, ROLE_COLUMNS)

        left_action = safe_array(left_df, ACTION_COLUMNS)
        right_action = safe_array(right_df, ACTION_COLUMNS)

        left_full = safe_array(left_df, TRAJECTORY_COLUMNS)
        right_full = safe_array(right_df, TRAJECTORY_COLUMNS)

        role_div = l2_rows(left_role, right_role)
        action_div = l2_rows(left_action, right_action)
        full_div = l2_rows(left_full, right_full)

        left_curv = trajectory_curvature(left_full)
        right_curv = trajectory_curvature(right_full)
        mean_curv = 0.5 * (left_curv + right_curv)

        bif_depth = bifurcation_depth(full_div, BIFURCATION_THRESHOLD)

        for idx, layer in enumerate(common_layers):
            layerwise_rows.append({
                "task": task,
                "surface": surface,
                "task_class": get_task_class(task),
                "layer": layer,
                "role_divergence": role_div[idx],
                "action_divergence": action_div[idx],
                "full_divergence": full_div[idx],
                "left_curvature": left_curv[idx],
                "right_curvature": right_curv[idx],
                "mean_curvature": mean_curv[idx],
            })

        metric_rows.append({
            "task": task,
            "surface": surface,
            "task_class": get_task_class(task),
            "num_layers": len(common_layers),
            "bifurcation_threshold": BIFURCATION_THRESHOLD,
            "bifurcation_depth": bif_depth,
            "final_role_divergence": float(role_div[-1]),
            "final_action_divergence": float(action_div[-1]),
            "final_full_divergence": float(full_div[-1]),
            "auc_role_divergence": auc_curve(role_div),
            "auc_action_divergence": auc_curve(action_div),
            "auc_full_divergence": auc_curve(full_div),
            "mean_curvature": float(np.mean(mean_curv)),
            "max_curvature": float(np.max(mean_curv)),
            "left_context": left_df["condition"].iloc[0],
            "right_context": right_df["condition"].iloc[0],
        })

    layerwise_df = pd.DataFrame(layerwise_rows)
    metrics_df = pd.DataFrame(metric_rows)

    metrics_df = metrics_df.sort_values(
        ["auc_full_divergence", "final_full_divergence"],
        ascending=False,
    )

    layerwise_path = OUT_DIR / "ora_layerwise_divergence.csv"
    metrics_path = OUT_DIR / "ora_geometry_metrics.csv"

    layerwise_df.to_csv(layerwise_path, index=False)
    metrics_df.to_csv(metrics_path, index=False)

    print("\n=== Saved geometry outputs ===")
    print(layerwise_path)
    print(metrics_path)

    print("\n=== Top geometry metrics ===")
    print(metrics_df.head(20).round(4))

    plot_divergence_curves(layerwise_df)
    plot_curvature_curves(layerwise_df)
    plot_geometry_summary(metrics_df)


# ------------------------------------------------------------
# Plots
# ------------------------------------------------------------

def plot_divergence_curves(layerwise_df):
    tasks = layerwise_df["task"].unique()
    n = len(tasks)

    fig, axes = plt.subplots(
        n,
        1,
        figsize=(14, max(3.5 * n, 5)),
        sharex=False,
    )

    if n == 1:
        axes = [axes]

    for ax, task in zip(axes, tasks):
        sub = layerwise_df[layerwise_df["task"] == task].sort_values("layer")

        ax.plot(
            sub["layer"],
            sub["role_divergence"],
            marker="o",
            label="role divergence",
        )

        ax.plot(
            sub["layer"],
            sub["action_divergence"],
            marker="x",
            label="action divergence",
        )

        ax.plot(
            sub["layer"],
            sub["full_divergence"],
            marker="s",
            label="full R/A divergence",
        )

        ax.axhline(
            BIFURCATION_THRESHOLD,
            linestyle="--",
            linewidth=1,
            alpha=0.5,
            label="bifurcation threshold",
        )

        surface = sub["surface"].iloc[0]
        task_class = sub["task_class"].iloc[0]

        ax.set_title(f'{task} / "{surface}" [{task_class}]')
        ax.set_xlabel("Layer")
        ax.set_ylabel("Divergence")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, ncol=4)

    plt.tight_layout()

    path = OUT_DIR / "ora_divergence_curves.jpg"
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(path)


def plot_curvature_curves(layerwise_df):
    tasks = layerwise_df["task"].unique()
    n = len(tasks)

    fig, axes = plt.subplots(
        n,
        1,
        figsize=(14, max(3.5 * n, 5)),
        sharex=False,
    )

    if n == 1:
        axes = [axes]

    for ax, task in zip(axes, tasks):
        sub = layerwise_df[layerwise_df["task"] == task].sort_values("layer")

        ax.plot(
            sub["layer"],
            sub["left_curvature"],
            marker="o",
            label="left trajectory curvature",
        )

        ax.plot(
            sub["layer"],
            sub["right_curvature"],
            marker="x",
            label="right trajectory curvature",
        )

        ax.plot(
            sub["layer"],
            sub["mean_curvature"],
            marker="s",
            label="mean curvature",
        )

        surface = sub["surface"].iloc[0]
        task_class = sub["task_class"].iloc[0]

        ax.set_title(f'{task} / "{surface}" curvature [{task_class}]')
        ax.set_xlabel("Layer")
        ax.set_ylabel("Curvature")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, ncol=3)

    plt.tight_layout()

    path = OUT_DIR / "ora_curvature_curves.jpg"
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(path)


def plot_geometry_summary(metrics_df):
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    # 1. AUC full divergence
    ax = axes[0, 0]
    sorted_df = metrics_df.sort_values("auc_full_divergence", ascending=True)
    ax.barh(sorted_df["task"], sorted_df["auc_full_divergence"])
    ax.set_title("AUC of full role/action divergence")
    ax.set_xlabel("AUC divergence")
    ax.grid(True, axis="x", alpha=0.3)

    # 2. Bifurcation depth
    ax = axes[0, 1]
    bd_df = metrics_df.copy()
    bd_df["bifurcation_depth_plot"] = bd_df["bifurcation_depth"].fillna(-1)
    bd_df = bd_df.sort_values("bifurcation_depth_plot", ascending=True)
    ax.barh(bd_df["task"], bd_df["bifurcation_depth_plot"])
    ax.set_title("Bifurcation depth; -1 means no threshold crossing")
    ax.set_xlabel("Layer")
    ax.grid(True, axis="x", alpha=0.3)

    # 3. Mean curvature
    ax = axes[1, 0]
    curv_df = metrics_df.sort_values("mean_curvature", ascending=True)
    ax.barh(curv_df["task"], curv_df["mean_curvature"])
    ax.set_title("Mean trajectory curvature")
    ax.set_xlabel("Curvature")
    ax.grid(True, axis="x", alpha=0.3)

    # 4. Final divergence by class
    ax = axes[1, 1]
    for task_class in metrics_df["task_class"].unique():
        sub = metrics_df[metrics_df["task_class"] == task_class]
        ax.scatter(
            sub["final_full_divergence"],
            sub["mean_curvature"],
            label=task_class,
            s=60,
        )

        for _, row in sub.iterrows():
            ax.annotate(
                row["task"],
                (row["final_full_divergence"], row["mean_curvature"]),
                fontsize=7,
                alpha=0.8,
            )

    ax.set_title("Final divergence vs curvature")
    ax.set_xlabel("Final full divergence")
    ax.set_ylabel("Mean curvature")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()

    path = OUT_DIR / "ora_geometry_summary.jpg"
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(path)


if __name__ == "__main__":
    main()