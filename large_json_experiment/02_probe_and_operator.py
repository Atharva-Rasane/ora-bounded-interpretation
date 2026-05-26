import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

BASE_DIR = Path("/Users/manodyna/Desktop/Research/interpretability/empirical/large_json_experiment")
FEATURE_DIR = BASE_DIR / "features"
OUT_DIR = BASE_DIR / "analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

class LinearProbe(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.linear = nn.Linear(d, k)

    def forward(self, x):
        return self.linear(x)

def encode(series):
    vals = sorted(series.astype(str).unique())
    mapping = {v: i for i, v in enumerate(vals)}
    return series.astype(str).map(mapping).values, mapping

def train_probe(X, y, epochs=50):
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.long)

    idx = torch.randperm(len(y))
    n_train = int(0.8 * len(y))

    tr = idx[:n_train]
    te = idx[n_train:]

    model = LinearProbe(X.shape[1], int(y.max()) + 1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(epochs):
        logits = model(X[tr])
        loss = loss_fn(logits, y[tr])

        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        train_acc = (model(X[tr]).argmax(-1) == y[tr]).float().mean().item()
        test_acc = (model(X[te]).argmax(-1) == y[te]).float().mean().item()

    return train_acc, test_acc

def fit_transition(X, Y, ridge=1e-3):
    X = torch.tensor(X, dtype=torch.float32).T
    Y = torch.tensor(Y, dtype=torch.float32).T

    d = X.shape[0]

    A = Y @ X.T @ torch.linalg.inv(X @ X.T + ridge * torch.eye(d))

    pred = (A @ X).T
    true = Y.T

    return float(torch.norm(true - pred) / torch.norm(true))

def main():
    cfg = json.loads((FEATURE_DIR / "feature_config.json").read_text())
    shape = tuple(cfg["shape"])

    hidden = np.memmap(cfg["hidden_memmap"], dtype=np.float16, mode="r", shape=shape)
    meta = pd.read_csv(FEATURE_DIR / "feature_metadata.csv")

    results = []

    for label in ["response_family", "prompt_task"]:
        y, mapping = encode(meta[label])

        for pos_idx, pos_name in [(0, "prompt_end"), (1, "response_end")]:
            accs = []

            for layer in range(shape[1]):
                X = hidden[:, layer, pos_idx, :].astype(np.float32)

                train_acc, test_acc = train_probe(X, y)

                accs.append(test_acc)

                results.append({
                    "label": label,
                    "position": pos_name,
                    "layer": layer,
                    "train_accuracy": train_acc,
                    "test_accuracy": test_acc,
                })

                print(label, pos_name, layer, test_acc)

            plt.plot(range(shape[1]), accs, marker="o", label=f"{label}-{pos_name}")

        plt.title(f"Probe accuracy: {label}")
        plt.xlabel("Layer")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.grid(True)
        plt.savefig(OUT_DIR / f"{label}_probe_accuracy.jpg", dpi=220)
        plt.close()

    trans = []

    for layer in range(shape[1]):
        Xp = hidden[:, layer, 0, :].astype(np.float32)
        Xr = hidden[:, layer, 1, :].astype(np.float32)

        err = fit_transition(Xp, Xr)

        trans.append(err)

    plt.plot(range(shape[1]), trans, marker="o")
    plt.title("Prompt→response operator error")
    plt.xlabel("Layer")
    plt.ylabel("Relative error")
    plt.grid(True)
    plt.savefig(OUT_DIR / "transition_operator_error.jpg", dpi=220)

    pd.DataFrame(results).to_csv(OUT_DIR / "probe_results.csv", index=False)

    print("Saved analysis.")

if __name__ == "__main__":
    main()
