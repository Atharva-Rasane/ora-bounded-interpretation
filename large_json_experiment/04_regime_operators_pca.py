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

RANK = 32
RIDGE = 1e-2
MIN_EXAMPLES = 80

def pca_project_pair(Xp, Xr, rank=32):
    X = np.concatenate([Xp, Xr], axis=0)
    X = torch.tensor(X, dtype=torch.float32)

    mu = X.mean(dim=0, keepdim=True)
    Xc = X - mu

    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)

    r = min(rank, Vh.shape[0])
    V = Vh[:r].T

    Z = Xc @ V

    explained = float((S[:r] ** 2).sum() / (S ** 2).sum())

    Zp = Z[: len(Xp)].numpy()
    Zr = Z[len(Xp):].numpy()

    return Zp, Zr, explained

def fit_operator(X, Y, ridge=1e-2):
    X = torch.tensor(X, dtype=torch.float32).T
    Y = torch.tensor(Y, dtype=torch.float32).T

    d = X.shape[0]

    A = Y @ X.T @ torch.linalg.inv(
        X @ X.T + ridge * torch.eye(d)
    )

    pred = (A @ X).T
    true = Y.T

    rel_error = float(torch.norm(true - pred) / torch.norm(true))

    return rel_error

def main():
    cfg = json.loads((FEATURE_DIR / "feature_config.json").read_text())
    shape = tuple(cfg["shape"])

    hidden = np.memmap(
        cfg["hidden_memmap"],
        dtype=np.float16,
        mode="r",
        shape=shape,
    )

    meta = pd.read_csv(FEATURE_DIR / "feature_metadata.csv")
    layers = shape[1]

    all_rows = []

    for layer in range(layers):
        Xp_all = hidden[:, layer, 0, :].astype(np.float32)
        Xr_all = hidden[:, layer, 1, :].astype(np.float32)

        Zp_all, Zr_all, explained_all = pca_project_pair(Xp_all, Xr_all, RANK)
        global_err = fit_operator(Zp_all, Zr_all, RIDGE)

        all_rows.append({
            "regime_type": "global",
            "regime": "GLOBAL",
            "layer": layer,
            "rank": RANK,
            "ridge": RIDGE,
            "num_examples": len(meta),
            "pca_explained": explained_all,
            "relative_error": global_err,
        })

        for regime_type in ["prompt_task", "response_family"]:
            for regime in sorted(meta[regime_type].astype(str).unique()):
                idx = np.where(meta[regime_type].astype(str).values == regime)[0]

                if len(idx) < MIN_EXAMPLES:
                    continue

                Xp = hidden[idx, layer, 0, :].astype(np.float32)
                Xr = hidden[idx, layer, 1, :].astype(np.float32)

                Zp, Zr, explained = pca_project_pair(Xp, Xr, RANK)
                err = fit_operator(Zp, Zr, RIDGE)

                all_rows.append({
                    "regime_type": regime_type,
                    "regime": regime,
                    "layer": layer,
                    "rank": RANK,
                    "ridge": RIDGE,
                    "num_examples": len(idx),
                    "pca_explained": explained,
                    "relative_error": err,
                })

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "regime_operator_pca_errors.csv", index=False)

    summary = (
        df.groupby(["regime_type", "regime"])
        .agg(
            best_layer=("layer", lambda x: int(x.iloc[df.loc[x.index, "relative_error"].argmin()])),
            best_error=("relative_error", "min"),
            final_layer_error=("relative_error", lambda x: float(x.iloc[-1])),
            mean_error=("relative_error", "mean"),
            mean_pca_explained=("pca_explained", "mean"),
            num_examples=("num_examples", "max"),
        )
        .reset_index()
        .sort_values("best_error")
    )

    summary.to_csv(OUT_DIR / "regime_operator_pca_summary.csv", index=False)

    for regime_type in df["regime_type"].unique():
        sub = df[df["regime_type"] == regime_type]

        plt.figure(figsize=(11, 6))

        for regime in sorted(sub["regime"].unique()):
            s = sub[sub["regime"] == regime].sort_values("layer")
            plt.plot(s["layer"], s["relative_error"], marker="o", linewidth=2, label=regime)

        plt.title(f"PCA rank-{RANK} prompt→response operator error: {regime_type}")
        plt.xlabel("Layer")
        plt.ylabel("Relative error")
        plt.grid(True)
        plt.legend(fontsize=8, ncol=2)
        plt.savefig(OUT_DIR / f"regime_operator_pca_error_{regime_type}.jpg", dpi=240, bbox_inches="tight")
        plt.close()

    print("\n=== PCA regime operator summary ===")
    print(summary.round(4))

    print("\nSaved:")
    print(OUT_DIR / "regime_operator_pca_errors.csv")
    print(OUT_DIR / "regime_operator_pca_summary.csv")

if __name__ == "__main__":
    main()
