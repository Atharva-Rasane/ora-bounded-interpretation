# ============================================================
# automataStateProbe.py
#
# Empirical container for:
#   Transformer as bounded state interpreter / automata-like state tracker
#
# Task:
#   Balanced-parentheses depth tracking.
#
# It generates sequences over:
#   "(" and ")"
#
# True latent state:
#   depth_t = number of unmatched "(" after token t
#
# Then:
#   1. Extracts layerwise hidden states from distilgpt2
#   2. Trains simple linear probes to decode depth
#   3. Measures state-transition consistency
#   4. Exports CSVs + JPEG plots
#
# Exports:
#   outputs_automata/depth_probe_accuracy.csv
#   outputs_automata/depth_transition_metrics.csv
#   outputs_automata/depth_state_trajectories.csv
#   outputs_automata/depth_probe_accuracy.jpg
#   outputs_automata/depth_transition_metrics.jpg
#   outputs_automata/depth_state_trajectories.jpg
# ============================================================

from pathlib import Path
import random
import math

import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM


# ------------------------------------------------------------
# Settings
# ------------------------------------------------------------

MODEL_NAME = "distilgpt2"

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs_automata"
OUT_DIR.mkdir(exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

NUM_SEQUENCES = 700
MIN_LEN = 12
MAX_LEN = 32
MAX_DEPTH = 6

TRAIN_FRAC = 0.8
PROBE_EPOCHS = 80
LR = 1e-2
BATCH_SIZE = 512

torch.set_grad_enabled(False)


# ------------------------------------------------------------
# Data generation
# ------------------------------------------------------------

def generate_parentheses_sequence(min_len=12, max_len=32, max_depth=6):
    """
    Generates a random parentheses sequence while keeping depth bounded.
    It does not require final depth to be zero.
    That is intentional: we want many intermediate automaton states.
    """
    length = random.randint(min_len, max_len)
    depth = 0
    chars = []
    depths = []

    for _ in range(length):
        if depth == 0:
            ch = "("
        elif depth >= max_depth:
            ch = ")"
        else:
            ch = "(" if random.random() < 0.52 else ")"

        if ch == "(":
            depth += 1
        else:
            depth -= 1

        chars.append(ch)
        depths.append(depth)

    return chars, depths


def make_prompt(chars):
    """
    Add spaces so GPT-2 tokenization treats parentheses more regularly.
    """
    return "Sequence: " + " ".join(chars)


def build_dataset():
    rows = []

    for seq_id in range(NUM_SEQUENCES):
        chars, depths = generate_parentheses_sequence(
            MIN_LEN,
            MAX_LEN,
            MAX_DEPTH,
        )

        prompt = make_prompt(chars)

        rows.append({
            "seq_id": seq_id,
            "prompt": prompt,
            "chars": "".join(chars),
            "spaced_chars": " ".join(chars),
            "depths": depths,
            "length": len(chars),
            "final_depth": depths[-1],
        })

    return pd.DataFrame(rows)


# ------------------------------------------------------------
# Model loading
# ------------------------------------------------------------

def load_model():
    print(f"Loading model: {MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=False,
        use_safetensors=False,
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


def apply_final_norm(model, h):
    if hasattr(model, "transformer") and hasattr(model.transformer, "ln_f"):
        return model.transformer.ln_f(h)

    if hasattr(model, "model") and hasattr(model.model, "norm"):
        return model.model.norm(h)

    return h


# ------------------------------------------------------------
# Extract automaton-state examples
# ------------------------------------------------------------

def find_parenthesis_token_positions(tokenizer, input_ids, chars):
    """
    We locate token positions corresponding to "(" or ")".
    For GPT-2, with spaced input, these are usually separate tokens.

    This function is deliberately simple:
      decode each token and look for exact "(" or ")" after stripping.
    """
    positions = []
    symbols = []

    for idx, tok_id in enumerate(input_ids):
        text = tokenizer.decode([int(tok_id)]).strip()

        if text == "(" or text == ")":
            positions.append(idx)
            symbols.append(text)

    # Sometimes tokenization may behave unexpectedly.
    # We only use examples where token positions match generated chars.
    if symbols != chars:
        return None

    return positions


def extract_hidden_state_examples(tokenizer, model, dataset_df):
    """
    Returns:
      hidden_examples: list of dicts
      hidden_tensor_by_layer[layer] = X, y, metadata later
    """
    all_rows = []
    layer_hidden = {}

    for row_idx, row in dataset_df.iterrows():
        if row_idx % 50 == 0:
            print(f"Extracting {row_idx}/{len(dataset_df)}")

        chars = list(row["chars"])
        depths = row["depths"]
        prompt = row["prompt"]

        enc = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        input_ids = enc["input_ids"][0].detach().cpu().tolist()

        positions = find_parenthesis_token_positions(tokenizer, input_ids, chars)

        if positions is None:
            continue

        with torch.no_grad():
            out = model(
                **enc,
                output_hidden_states=True,
                use_cache=False,
            )

        hidden_states = out.hidden_states
        num_layers = len(hidden_states)

        for layer in range(num_layers):
            if layer not in layer_hidden:
                layer_hidden[layer] = {
                    "X": [],
                    "y": [],
                    "meta": [],
                }

            h_layer = hidden_states[layer][0].detach().cpu()

            for t, pos in enumerate(positions):
                depth = depths[t]

                # Bounded state label
                depth_label = min(depth, MAX_DEPTH)

                layer_hidden[layer]["X"].append(h_layer[pos])
                layer_hidden[layer]["y"].append(depth_label)
                layer_hidden[layer]["meta"].append({
                    "seq_id": row["seq_id"],
                    "position_index": t,
                    "token_position": pos,
                    "symbol": chars[t],
                    "true_depth": depth_label,
                    "raw_depth": depth,
                    "layer": layer,
                    "prompt": prompt,
                })

        # Save a small trajectory table for later visualization
        for t, ch in enumerate(chars):
            all_rows.append({
                "seq_id": row["seq_id"],
                "position_index": t,
                "symbol": ch,
                "true_depth": min(depths[t], MAX_DEPTH),
                "raw_depth": depths[t],
                "prompt": prompt,
            })

    return layer_hidden, pd.DataFrame(all_rows)


# ------------------------------------------------------------
# Linear probe
# ------------------------------------------------------------

class LinearDepthProbe(nn.Module):
    def __init__(self, d_model, num_classes):
        super().__init__()
        self.linear = nn.Linear(d_model, num_classes)

    def forward(self, x):
        return self.linear(x)


def train_probe_for_layer(X, y, num_classes):
    """
    Simple train/test split linear probe.
    """
    n = X.shape[0]
    indices = torch.randperm(n)

    train_n = int(TRAIN_FRAC * n)
    train_idx = indices[:train_n]
    test_idx = indices[train_n:]

    X_train = X[train_idx].to(DEVICE)
    y_train = y[train_idx].to(DEVICE)

    X_test = X[test_idx].to(DEVICE)
    y_test = y[test_idx].to(DEVICE)

    probe = LinearDepthProbe(X.shape[1], num_classes).to(DEVICE)

    opt = torch.optim.Adam(probe.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    torch.set_grad_enabled(True)

    for _ in range(PROBE_EPOCHS):
        perm = torch.randperm(X_train.shape[0], device=DEVICE)

        for start in range(0, X_train.shape[0], BATCH_SIZE):
            batch_idx = perm[start:start + BATCH_SIZE]

            xb = X_train[batch_idx]
            yb = y_train[batch_idx]

            logits = probe(xb)
            loss = loss_fn(logits, yb)

            opt.zero_grad()
            loss.backward()
            opt.step()

    torch.set_grad_enabled(False)

    with torch.no_grad():
        train_pred = probe(X_train).argmax(dim=-1)
        test_logits = probe(X_test)
        test_pred = test_logits.argmax(dim=-1)

        train_acc = (train_pred == y_train).float().mean().item()
        test_acc = (test_pred == y_test).float().mean().item()

        test_mae = (test_pred.float() - y_test.float()).abs().mean().item()

    return probe.cpu(), train_acc, test_acc, test_mae


# ------------------------------------------------------------
# Transition consistency
# ------------------------------------------------------------

def compute_transition_metrics(layer_hidden, probes):
    """
    Approximate transition consistency.

    For each layer, decode depth at each token position.
    Then check whether decoded next depth follows:

      if symbol_{t+1} == "(":
          pred_next ≈ pred_current + 1
      if symbol_{t+1} == ")":
          pred_next ≈ pred_current - 1

    Bounded to [0, MAX_DEPTH].
    """
    rows = []

    for layer, pack in layer_hidden.items():
        if layer not in probes:
            continue

        probe = probes[layer].to(DEVICE)
        X = torch.stack(pack["X"]).to(DEVICE)
        meta = pack["meta"]

        with torch.no_grad():
            pred_depth = probe(X).argmax(dim=-1).detach().cpu().tolist()

        df = pd.DataFrame(meta)
        df["pred_depth"] = pred_depth

        correct_count = 0
        total_count = 0
        abs_errors = []

        for seq_id, sub in df.groupby("seq_id"):
            sub = sub.sort_values("position_index").reset_index(drop=True)

            for i in range(len(sub) - 1):
                current_pred = int(sub.loc[i, "pred_depth"])
                next_pred = int(sub.loc[i + 1, "pred_depth"])
                next_symbol = sub.loc[i + 1, "symbol"]

                if next_symbol == "(":
                    expected = min(current_pred + 1, MAX_DEPTH)
                else:
                    expected = max(current_pred - 1, 0)

                err = abs(next_pred - expected)
                abs_errors.append(err)

                if err == 0:
                    correct_count += 1

                total_count += 1

        transition_acc = correct_count / total_count if total_count else float("nan")
        transition_mae = sum(abs_errors) / len(abs_errors) if abs_errors else float("nan")

        rows.append({
            "layer": layer,
            "transition_accuracy": transition_acc,
            "transition_mae": transition_mae,
            "num_transitions": total_count,
        })

    return pd.DataFrame(rows)


# ------------------------------------------------------------
# Prediction trajectory visualization
# ------------------------------------------------------------

def build_depth_state_trajectory_table(layer_hidden, probes, max_sequences=20):
    """
    Build a small table of true vs decoded depth for example sequences,
    mainly for plotting.
    """
    rows = []

    selected_layers = sorted(probes.keys())

    # Use final layer and a middle layer for visualization
    if len(selected_layers) > 2:
        chosen_layers = sorted(set([
            selected_layers[0],
            selected_layers[len(selected_layers) // 2],
            selected_layers[-1],
        ]))
    else:
        chosen_layers = selected_layers

    selected_seq_ids = set()

    for layer in chosen_layers:
        pack = layer_hidden[layer]
        probe = probes[layer].to(DEVICE)

        X = torch.stack(pack["X"]).to(DEVICE)
        meta = pack["meta"]

        with torch.no_grad():
            pred_depth = probe(X).argmax(dim=-1).detach().cpu().tolist()

        df = pd.DataFrame(meta)
        df["pred_depth"] = pred_depth

        for seq_id in sorted(df["seq_id"].unique()):
            if len(selected_seq_ids) >= max_sequences and seq_id not in selected_seq_ids:
                continue

            selected_seq_ids.add(seq_id)

            sub = df[df["seq_id"] == seq_id].sort_values("position_index")

            for _, r in sub.iterrows():
                rows.append({
                    "seq_id": seq_id,
                    "layer": layer,
                    "position_index": r["position_index"],
                    "symbol": r["symbol"],
                    "true_depth": r["true_depth"],
                    "pred_depth": r["pred_depth"],
                    "prompt": r["prompt"],
                })

    return pd.DataFrame(rows)


# ------------------------------------------------------------
# Plots
# ------------------------------------------------------------

def plot_probe_accuracy(acc_df):
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(acc_df["layer"], acc_df["train_accuracy"], marker="o", label="train accuracy")
    ax.plot(acc_df["layer"], acc_df["test_accuracy"], marker="o", label="test accuracy")
    ax.plot(acc_df["layer"], acc_df["test_mae"], marker="x", label="test MAE")

    ax.set_title("Depth probe accuracy by layer")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Accuracy / MAE")
    ax.grid(True, alpha=0.3)
    ax.legend()

    path = OUT_DIR / "depth_probe_accuracy.jpg"
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(path)


def plot_transition_metrics(trans_df):
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        trans_df["layer"],
        trans_df["transition_accuracy"],
        marker="o",
        label="transition accuracy",
    )

    ax.plot(
        trans_df["layer"],
        trans_df["transition_mae"],
        marker="x",
        label="transition MAE",
    )

    ax.set_title("Decoded automaton transition consistency by layer")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Metric")
    ax.grid(True, alpha=0.3)
    ax.legend()

    path = OUT_DIR / "depth_transition_metrics.jpg"
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(path)


def plot_state_trajectories(traj_df, max_sequences=6):
    seq_ids = sorted(traj_df["seq_id"].unique())[:max_sequences]
    layers = sorted(traj_df["layer"].unique())

    fig, axes = plt.subplots(
        len(seq_ids),
        1,
        figsize=(14, 3.2 * len(seq_ids)),
    )

    if len(seq_ids) == 1:
        axes = [axes]

    for ax, seq_id in zip(axes, seq_ids):
        sub_all = traj_df[traj_df["seq_id"] == seq_id]
        prompt = sub_all["prompt"].iloc[0]

        true_sub = (
            sub_all[sub_all["layer"] == layers[-1]]
            .sort_values("position_index")
        )

        ax.plot(
            true_sub["position_index"],
            true_sub["true_depth"],
            marker="o",
            linewidth=2,
            label="true depth",
        )

        for layer in layers:
            sub = (
                sub_all[sub_all["layer"] == layer]
                .sort_values("position_index")
            )

            ax.plot(
                sub["position_index"],
                sub["pred_depth"],
                marker="x",
                linestyle="--",
                label=f"pred depth layer {layer}",
            )

        ax.set_title(f"Sequence {seq_id}: {prompt}")
        ax.set_xlabel("Position")
        ax.set_ylabel("Depth")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, ncol=4)

    path = OUT_DIR / "depth_state_trajectories.jpg"
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(path)


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    dataset_df = build_dataset()

    dataset_path = OUT_DIR / "generated_parentheses_dataset.csv"
    dataset_df.to_csv(dataset_path, index=False)

    print(f"Saved dataset: {dataset_path}")

    tokenizer, model = load_model()

    layer_hidden, true_traj_df = extract_hidden_state_examples(
        tokenizer,
        model,
        dataset_df,
    )

    true_traj_path = OUT_DIR / "true_depth_trajectories.csv"
    true_traj_df.to_csv(true_traj_path, index=False)

    print(f"Saved true trajectories: {true_traj_path}")

    # Train probes
    acc_rows = []
    probes = {}

    num_classes = MAX_DEPTH + 1

    for layer in sorted(layer_hidden.keys()):
        print(f"Training depth probe for layer {layer}")

        X = torch.stack(layer_hidden[layer]["X"])
        y = torch.tensor(layer_hidden[layer]["y"], dtype=torch.long)

        probe, train_acc, test_acc, test_mae = train_probe_for_layer(
            X,
            y,
            num_classes,
        )

        probes[layer] = probe

        acc_rows.append({
            "layer": layer,
            "num_examples": len(y),
            "train_accuracy": train_acc,
            "test_accuracy": test_acc,
            "test_mae": test_mae,
        })

    acc_df = pd.DataFrame(acc_rows)
    acc_path = OUT_DIR / "depth_probe_accuracy.csv"
    acc_df.to_csv(acc_path, index=False)

    print(f"Saved probe accuracy: {acc_path}")
    print(acc_df.round(4))

    # Transition metrics
    trans_df = compute_transition_metrics(layer_hidden, probes)
    trans_path = OUT_DIR / "depth_transition_metrics.csv"
    trans_df.to_csv(trans_path, index=False)

    print(f"Saved transition metrics: {trans_path}")
    print(trans_df.round(4))

    # Decoded trajectory table
    traj_df = build_depth_state_trajectory_table(layer_hidden, probes)
    traj_path = OUT_DIR / "depth_state_trajectories.csv"
    traj_df.to_csv(traj_path, index=False)

    print(f"Saved decoded trajectories: {traj_path}")

    # Plots
    plot_probe_accuracy(acc_df)
    plot_transition_metrics(trans_df)
    plot_state_trajectories(traj_df)

    print("\nDone.")


if __name__ == "__main__":
    main()