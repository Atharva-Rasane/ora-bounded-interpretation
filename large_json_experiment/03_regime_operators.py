import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

BASE_DIR = Path("/Users/manodyna/Desktop/Research/interpretability/empirical/large_json_experiment")
FEATURE_DIR = BASE_DIR / "features"
OUT_DIR = BASE_DIR / "analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def fit_operator(X, Y, ridge=1e-3):
    X = torch.tensor(X, dtype=torch.float32).T
    Y = torch.tensor(Y, dtype=torch.float32).T

    d = X.shape[0]

    A = Y @ X.T @ torch.linalg.inv(
        X @ X.T + ridge * torch.eye(d)
    )

    pred = (A @ X).T
    true = Y.T

    rel_error = float(
        torch.norm(true - pred) / torch.norm(true)
    )

    return rel_error

def main():
    cfg = json.loads(
        (FEATURE_DIR / "feature_config.json").read_text()
    )

    shape = tuple(cfg["shape"])

    hidden = np.memmap(
        cfg["hidden_memmap"],
        dtype=np.float16,
        mode="r",
        shape=shape,
    )

    meta = pd.read_csv(
        FEATURE_DIR / "feature_metadata.csv"
    )

    layers = shape[1]

    global_errors = []
    regime_rows = []

    for layer in range(layers):
        Xp = hidden[:, layer, 0, :].astype(np.float32)
        Xr = hidden[:, layer, 1, :].astype(np.float32)

        err = fit_operator(Xp, Xr)

        global_errors.append(err)

    plt.figure(figsize=(8,5))
    plt.plot(range(layers), global_errors, marker="o", linewidth=2)
    plt.title("Global prompt→response operator error")
    plt.xlabel("Layer")
    plt.ylabel("Relative error")
    plt.grid(True)
    plt.savefig(
        OUT_DIR / "global_operator_error.jpg",
        dpi=240,
        bbox_inches="tight",
    )
    plt.close()

    task_names = sorted(meta["prompt_task"].unique())

    regime_curves = {}

    for task in task_names:
        idx = meta.index[
            meta["prompt_task"] == task
        ].tolist()

        if len(idx) < 50:
            continue

        errs = []

        for layer in range(layers):
            Xp = hidden[idx, layer, 0, :].astype(np.float32)
            Xr = hidden[idx, layer, 1, :].astype(np.float32)

            err = fit_operator(Xp, Xr)

            errs.append(err)

            regime_rows.append({
                "task": task,
                "layer": layer,
                "relative_error": err,
                "num_examples": len(idx),
            })

        regime_curves[task] = errs

    plt.figure(figsize=(10,6))

    for task, errs in regime_curves.items():
        plt.plot(
            range(layers),
            errs,
            marker="o",
            linewidth=2,
            label=task,
        )

    plt.title("Regime-specific prompt→response operator error")
    plt.xlabel("Layer")
    plt.ylabel("Relative error")
    plt.legend()
    plt.grid(True)

    plt.savefig(
        OUT_DIR / "regime_operator_error.jpg",
        dpi=240,
        bbox_inches="tight",
    )

    plt.close()

    summary_rows = []

    for task, errs in regime_curves.items():
        summary_rows.append({
            "task": task,
            "best_layer": int(np.argmin(errs)),
            "best_error": float(np.min(errs)),
            "final_layer_error": float(errs[-1]),
            "mean_error": float(np.mean(errs)),
        })

    regime_df = pd.DataFrame(regime_rows)
    summary_df = pd.DataFrame(summary_rows)

    regime_df.to_csv(
        OUT_DIR / "regime_operator_errors.csv",
        index=False,
    )

    summary_df.to_csv(
        OUT_DIR / "regime_operator_summary.csv",
        index=False,
    )

    print("\n=== Regime operator summary ===")
    print(summary_df.sort_values("best_error"))

    print("\nSaved:")
    print(OUT_DIR / "global_operator_error.jpg")
    print(OUT_DIR / "regime_operator_error.jpg")
    print(OUT_DIR / "regime_operator_errors.csv")
    print(OUT_DIR / "regime_operator_summary.csv")

if __name__ == "__main__":
    main()
