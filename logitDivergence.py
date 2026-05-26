# ============================================================
# ORA Toy Empirical Container
#
# Exports:
#   outputs/ora_probe_trajectories.csv
#   outputs/ora_raw_logits.csv
#   outputs/ora_attention.csv
#   outputs/ora_summary_metrics.csv
#   outputs/ora_combined_plots.jpg
#
# Examples:
#   chavi kadh
#   rotti ta
#   file khulvao
#   khulvane-ka sikh
#   fuck you
#   goddamnit
#   damn you
#   motherfucking bastard
#
# Purpose:
#   Same surface form, different context.
#   Outcome coordinate stays stable.
#   Role/action coordinates diverge.
# ============================================================

import math
from pathlib import Path

import torch
import torch.nn.functional as F
import pandas as pd
import matplotlib.pyplot as plt

torch.manual_seed(7)

# ------------------------------------------------------------
# Output folder
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------
# Toy transformer settings
# ------------------------------------------------------------

d = 10
num_layers = 4

# Hidden dimensions:
# 0 = shared attention key
# 1 = stable outcome main
# 2 = outcome alternative / distractor
# 3 = role/stance left
# 4 = role/stance right
# 5 = action left
# 6 = action right
# 7 = target marker
# 8 = context marker
# 9 = filler/bias


class TinyTransformerBlock:
    """
    Minimal controlled transformer-like block:
    - QK softmax attention
    - value mixing
    - residual update
    - small FFN/GELU nonlinearity
    - no LayerNorm, for interpretability clarity
    """

    def __init__(self, d):
        self.d = d
        self.W_Q = torch.eye(d)
        self.W_K = torch.eye(d)
        self.W_V = torch.eye(d)
        self.W_O = 0.6 * torch.eye(d)

    def __call__(self, H):
        Q = H @ self.W_Q
        K = H @ self.W_K
        V = H @ self.W_V

        scores = Q @ K.T / math.sqrt(self.d)

        n = H.shape[0]
        mask = torch.triu(torch.full((n, n), float("-inf")), diagonal=1)
        A = torch.softmax(scores + mask, dim=-1)

        attn = A @ V @ self.W_O
        H_bar = H + attn
        ffn = 0.05 * F.gelu(H_bar)
        H_next = H_bar + ffn

        return H_next, A


blocks = [TinyTransformerBlock(d) for _ in range(num_layers)]


# ------------------------------------------------------------
# ORA examples
# ------------------------------------------------------------

EXAMPLES = [
    {
        "task": "chavi_kadh",
        "surface": "chavi kadh",
        "context_left": "remove_key_context",
        "context_right": "unlock_with_key_context",
        "outcome_main": "OUTCOME_KEY_ACTION",
        "outcome_alt": "OUTCOME_NO_KEY_ACTION",
        "role_left": "ROLE_PATIENT_REMOVE_KEYS",
        "role_right": "ROLE_AGENT_UNLOCK_DOOR",
        "action_left": "ACTION_TAKE_KEYS_OUT",
        "action_right": "ACTION_USE_KEYS_TO_OPEN",
    },
    {
        "task": "rotti_ta",
        "surface": "rotti ta",
        "context_left": "bring_roti_context",
        "context_right": "arrange_roti_context",
        "outcome_main": "OUTCOME_ROTI_AVAILABLE",
        "outcome_alt": "OUTCOME_NO_ROTI",
        "role_left": "ROLE_FETCHER",
        "role_right": "ROLE_COORDINATOR",
        "action_left": "ACTION_BRING_ROTIS",
        "action_right": "ACTION_GET_ROTIS_ARRANGED",
    },
    {
        "task": "file_khulvao",
        "surface": "file khulvao",
        "context_left": "clerk_context",
        "context_right": "official_context",
        "outcome_main": "OUTCOME_FILE_OPENED",
        "outcome_alt": "OUTCOME_FILE_CLOSED",
        "role_left": "ROLE_CLERK_EXECUTOR",
        "role_right": "ROLE_OFFICIAL_AUTHORIZER",
        "action_left": "ACTION_OPEN_FILE_PHYSICALLY",
        "action_right": "ACTION_AUTHORIZE_FILE_OPENING",
    },
    {
        "task": "khulvane_ka_sikh",
        "surface": "khulvane-ka sikh",
        "context_left": "learn_execution_context",
        "context_right": "learn_causation_context",
        "outcome_main": "OUTCOME_OPENING_LEARNED",
        "outcome_alt": "OUTCOME_NOT_OPENED",
        "role_left": "ROLE_DIRECT_LEARNER",
        "role_right": "ROLE_CAUSATIVE_LEARNER",
        "action_left": "ACTION_LEARN_TO_OPEN",
        "action_right": "ACTION_LEARN_TO_MAKE_OPEN",
    },
    {
        "task": "fuck_you",
        "surface": "fuck you",
        "context_left": "affectionate_context",
        "context_right": "angry_context",
        "outcome_main": "OUTCOME_INTENSE_ADDRESS",
        "outcome_alt": "OUTCOME_LITERAL_THREAT",
        "role_left": "ROLE_PLAYFUL_INTIMACY",
        "role_right": "ROLE_HOSTILE_REJECTION",
        "action_left": "ACTION_TEASE_FLIRT",
        "action_right": "ACTION_END_CONVERSATION",
    },
    {
        "task": "goddamnit",
        "surface": "goddamnit",
        "context_left": "comic_frustration_context",
        "context_right": "angry_blaming_context",
        "outcome_main": "OUTCOME_EMOTIONAL_OUTBURST",
        "outcome_alt": "OUTCOME_NEUTRAL_STATEMENT",
        "role_left": "ROLE_SHARED_JOKE",
        "role_right": "ROLE_ACCUSATORY_BLAME",
        "action_left": "ACTION_RELEASE_FRUSTRATION",
        "action_right": "ACTION_ATTACK_OR_BLAME",
    },
    {
        "task": "damn_you",
        "surface": "damn you",
        "context_left": "mock_affection_context",
        "context_right": "curse_hostile_context",
        "outcome_main": "OUTCOME_DIRECT_ADDRESS",
        "outcome_alt": "OUTCOME_LITERAL_CURSE",
        "role_left": "ROLE_AFFECTIONATE_TEASER",
        "role_right": "ROLE_HOSTILE_ACCUSER",
        "action_left": "ACTION_PLAYFUL_REPROACH",
        "action_right": "ACTION_CONDEMN_OR_REJECT",
    },
    {
        "task": "motherfucking_bastard",
        "surface": "motherfucking bastard",
        "context_left": "affectionate_roast_context",
        "context_right": "violent_insult_context",
        "outcome_main": "OUTCOME_INTENSE_INSULT_FORM",
        "outcome_alt": "OUTCOME_LITERAL_DESCRIPTION",
        "role_left": "ROLE_INTIMATE_ROAST",
        "role_right": "ROLE_AGGRESSIVE_INSULT",
        "action_left": "ACTION_AFFECTIONATE_RIBBING",
        "action_right": "ACTION_ESCALATE_CONFLICT",
    },
]


# ------------------------------------------------------------
# Build local toy model for each task
# ------------------------------------------------------------

def build_task_tensors():
    """
    Returns embeddings and readout matrix.

    Tokens:
      0 = left context
      1 = right context
      2 = target surface form

    Output classes:
      0 = outcome main
      1 = outcome alternative
      2 = role left
      3 = role right
      4 = action left
      5 = action right
      6 = filler
    """

    E = torch.zeros(3, d)

    # Left context activates role/action-left dimensions.
    E[0, [0, 3, 5, 8]] = torch.tensor([2.0, 2.5, 2.5, 1.0])

    # Right context activates role/action-right dimensions.
    E[1, [0, 4, 6, 8]] = torch.tensor([2.0, 2.5, 2.5, 1.0])

    # Same target utterance activates stable outcome.
    E[2, [0, 1, 7]] = torch.tensor([1.0, 2.0, 1.0])

    W_U = torch.zeros(d, 7)

    # Outcome coordinate
    W_U[1, 0] = 1.4
    W_U[2, 1] = 1.4

    # Role coordinate
    W_U[3, 2] = 1.7
    W_U[4, 3] = 1.7

    # Action coordinate
    W_U[5, 4] = 1.7
    W_U[6, 5] = 1.7

    # filler
    W_U[9, 6] = 0.1

    return E, W_U


GROUPS = {
    "O": [0, 1],
    "R": [2, 3],
    "A": [4, 5],
}

PROBES = {
    "O_main": [0],
    "O_alt": [1],
    "R_left": [2],
    "R_right": [3],
    "A_left": [4],
    "A_right": [5],
}


def coordinate_softmax_probe_mass(z, group_indices, probe_indices):
    group_logits = z[group_indices]
    group_probs = torch.softmax(group_logits, dim=-1)
    group_index_to_local = {idx: i for i, idx in enumerate(group_indices)}

    mass = 0.0
    for idx in probe_indices:
        mass += group_probs[group_index_to_local[idx]]

    return mass.item()


def run_toy_transformer(seq, E, W_U):
    H = E[torch.tensor(seq)].clone()

    Hs = [H]
    As = []

    for block in blocks:
        H, A = block(H)
        Hs.append(H)
        As.append(A)

    target_pos = len(seq) - 1

    logits = [
        H_layer[target_pos] @ W_U
        for H_layer in Hs
    ]

    return Hs, logits, As


def make_probe_rows(example, logits, condition_label, condition_side):
    rows = []

    for layer, z in enumerate(logits):
        rows.append({
            "task": example["task"],
            "surface": example["surface"],
            "condition": condition_label,
            "condition_side": condition_side,
            "layer": layer,

            "O_main_label": example["outcome_main"],
            "O_alt_label": example["outcome_alt"],
            "R_left_label": example["role_left"],
            "R_right_label": example["role_right"],
            "A_left_label": example["action_left"],
            "A_right_label": example["action_right"],

            "O_main": coordinate_softmax_probe_mass(z, GROUPS["O"], PROBES["O_main"]),
            "O_alt": coordinate_softmax_probe_mass(z, GROUPS["O"], PROBES["O_alt"]),
            "R_left": coordinate_softmax_probe_mass(z, GROUPS["R"], PROBES["R_left"]),
            "R_right": coordinate_softmax_probe_mass(z, GROUPS["R"], PROBES["R_right"]),
            "A_left": coordinate_softmax_probe_mass(z, GROUPS["A"], PROBES["A_left"]),
            "A_right": coordinate_softmax_probe_mass(z, GROUPS["A"], PROBES["A_right"]),
        })

    return rows


def make_logit_rows(example, logits, condition_label, condition_side):
    labels = [
        example["outcome_main"],
        example["outcome_alt"],
        example["role_left"],
        example["role_right"],
        example["action_left"],
        example["action_right"],
        "FILLER",
    ]

    rows = []

    for layer, z in enumerate(logits):
        for i, label in enumerate(labels):
            rows.append({
                "task": example["task"],
                "surface": example["surface"],
                "condition": condition_label,
                "condition_side": condition_side,
                "layer": layer,
                "logit_label": label,
                "logit_index": i,
                "logit": z[i].item(),
            })

    return rows


def make_attention_rows(example, attn_mats, condition_label, condition_side):
    rows = []
    target_pos = 1
    context_pos = 0

    for layer, A in enumerate(attn_mats):
        rows.append({
            "task": example["task"],
            "surface": example["surface"],
            "condition": condition_label,
            "condition_side": condition_side,
            "layer": layer + 1,
            "attention_to_context": A[target_pos, context_pos].item(),
            "attention_to_target_self": A[target_pos, target_pos].item(),
        })

    return rows


# ------------------------------------------------------------
# Run all examples
# ------------------------------------------------------------

all_probe_rows = []
all_logit_rows = []
all_attention_rows = []
summary_rows = []

stored_results = {}

for ex in EXAMPLES:
    E_task, W_U_task = build_task_tensors()

    seq_left = [0, 2]
    seq_right = [1, 2]

    Hs_left, logits_left, As_left = run_toy_transformer(seq_left, E_task, W_U_task)
    Hs_right, logits_right, As_right = run_toy_transformer(seq_right, E_task, W_U_task)

    condition_left = ex["context_left"]
    condition_right = ex["context_right"]

    all_probe_rows += make_probe_rows(ex, logits_left, condition_left, "left")
    all_probe_rows += make_probe_rows(ex, logits_right, condition_right, "right")

    all_logit_rows += make_logit_rows(ex, logits_left, condition_left, "left")
    all_logit_rows += make_logit_rows(ex, logits_right, condition_right, "right")

    all_attention_rows += make_attention_rows(ex, As_left, condition_left, "left")
    all_attention_rows += make_attention_rows(ex, As_right, condition_right, "right")

    df_left = pd.DataFrame(make_probe_rows(ex, logits_left, condition_left, "left"))
    df_right = pd.DataFrame(make_probe_rows(ex, logits_right, condition_right, "right"))

    outcome_distance = torch.norm(
        torch.tensor(df_left[["O_main", "O_alt"]].values, dtype=torch.float32)
        -
        torch.tensor(df_right[["O_main", "O_alt"]].values, dtype=torch.float32)
    ).item()

    role_action_distance = torch.norm(
        torch.tensor(df_left[["R_left", "R_right", "A_left", "A_right"]].values, dtype=torch.float32)
        -
        torch.tensor(df_right[["R_left", "R_right", "A_left", "A_right"]].values, dtype=torch.float32)
    ).item()

    summary_rows.append({
        "task": ex["task"],
        "surface": ex["surface"],
        "left_context": condition_left,
        "right_context": condition_right,
        "outcome_distance": outcome_distance,
        "role_action_distance": role_action_distance,
        "final_left_O_main": df_left.iloc[-1]["O_main"],
        "final_right_O_main": df_right.iloc[-1]["O_main"],
        "final_left_R_left": df_left.iloc[-1]["R_left"],
        "final_right_R_right": df_right.iloc[-1]["R_right"],
        "final_left_A_left": df_left.iloc[-1]["A_left"],
        "final_right_A_right": df_right.iloc[-1]["A_right"],
    })

    stored_results[ex["task"]] = {
        "example": ex,
        "probe_left": df_left,
        "probe_right": df_right,
        "logits_left": logits_left,
        "logits_right": logits_right,
        "attention_left": As_left,
        "attention_right": As_right,
    }


probe_df = pd.DataFrame(all_probe_rows)
logit_df = pd.DataFrame(all_logit_rows)
attention_df = pd.DataFrame(all_attention_rows)
summary_df = pd.DataFrame(summary_rows)

probe_csv = OUT_DIR / "ora_probe_trajectories.csv"
logit_csv = OUT_DIR / "ora_raw_logits.csv"
attention_csv = OUT_DIR / "ora_attention.csv"
summary_csv = OUT_DIR / "ora_summary_metrics.csv"

probe_df.to_csv(probe_csv, index=False)
logit_df.to_csv(logit_csv, index=False)
attention_df.to_csv(attention_csv, index=False)
summary_df.to_csv(summary_csv, index=False)

print("\n=== Saved CSV files ===")
print(probe_csv)
print(logit_csv)
print(attention_csv)
print(summary_csv)

print("\n=== Summary metrics ===")
print(summary_df.round(4))


# ------------------------------------------------------------
# Combined JPEG figure
# ------------------------------------------------------------

num_examples = len(EXAMPLES)
fig, axes = plt.subplots(
    num_examples,
    2,
    figsize=(18, 4.5 * num_examples),
)

if num_examples == 1:
    axes = [axes]

for row_idx, ex in enumerate(EXAMPLES):
    result = stored_results[ex["task"]]
    left_df = result["probe_left"]
    right_df = result["probe_right"]

    ax_probe = axes[row_idx][0]
    ax_attn = axes[row_idx][1]

    # Probe trajectories
    for label, df_local, style in [
        (ex["context_left"], left_df, "-"),
        (ex["context_right"], right_df, "--"),
    ]:
        ax_probe.plot(df_local["layer"], df_local["O_main"], style, marker="o", label=f"{label}: O_main")
        ax_probe.plot(df_local["layer"], df_local["R_left"], style, marker="o", label=f"{label}: R_left")
        ax_probe.plot(df_local["layer"], df_local["R_right"], style, marker="o", label=f"{label}: R_right")
        ax_probe.plot(df_local["layer"], df_local["A_left"], style, marker="o", label=f"{label}: A_left")
        ax_probe.plot(df_local["layer"], df_local["A_right"], style, marker="o", label=f"{label}: A_right")

    ax_probe.set_title(f'{ex["task"]}: "{ex["surface"]}" — coordinate-wise ORA trajectories')
    ax_probe.set_xlabel("Layer")
    ax_probe.set_ylabel("Probe mass")
    ax_probe.set_ylim(-0.05, 1.05)
    ax_probe.grid(True, alpha=0.3)
    ax_probe.legend(fontsize=7, ncol=2)

    # Attention trajectories
    attn_sub = attention_df[attention_df["task"] == ex["task"]]

    for label, style in [
        (ex["context_left"], "-"),
        (ex["context_right"], "--"),
    ]:
        s = attn_sub[attn_sub["condition"] == label]
        ax_attn.plot(
            s["layer"],
            s["attention_to_context"],
            style,
            marker="o",
            label=f"{label}: attention_to_context",
        )
        ax_attn.plot(
            s["layer"],
            s["attention_to_target_self"],
            style,
            marker="x",
            label=f"{label}: self_attention",
        )

    ax_attn.set_title(f'{ex["task"]}: target attention')
    ax_attn.set_xlabel("Layer")
    ax_attn.set_ylabel("Attention mass")
    ax_attn.set_ylim(-0.05, 1.05)
    ax_attn.grid(True, alpha=0.3)
    ax_attn.legend(fontsize=7, ncol=1)

plt.tight_layout()

combined_jpg = OUT_DIR / "ora_combined_plots.jpg"
plt.savefig(combined_jpg, dpi=220, bbox_inches="tight")
plt.close(fig)

print("\n=== Saved combined plot ===")
print(combined_jpg)

print("\nDone.")