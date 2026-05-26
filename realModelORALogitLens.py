# ============================================================
# Real-Model ORA Logit-Lens Container
#
# Uses a pretrained causal language model.
#
# Exports:
#   outputs_real/real_ora_probe_trajectories.csv
#   outputs_real/real_ora_raw_logits.csv
#   outputs_real/real_ora_summary_metrics.csv
#   outputs_real/real_ora_combined_plots.jpg
#
# Goal:
#   Same surface form, different context.
#   Extract layerwise hidden states.
#   Project through LM head.
#   Compute coordinate-wise ORA probe masses.
#
# This is deeper than the toy:
#   - real tokenizer
#   - real transformer
#   - real hidden states
#   - real layerwise logit lens
# ============================================================

from pathlib import Path
import warnings

import torch
import pandas as pd
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM


# ------------------------------------------------------------
# Settings
# ------------------------------------------------------------

MODEL_NAME = "distilgpt2"
# Good alternatives:
# MODEL_NAME = "EleutherAI/pythia-70m-deduped"
# MODEL_NAME = "EleutherAI/pythia-160m-deduped"

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs_real"
OUT_DIR.mkdir(exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

torch.set_grad_enabled(False)


# ------------------------------------------------------------
# ORA examples
# ------------------------------------------------------------
# Each example has:
#   - same surface utterance
#   - left context
#   - right context
#   - outcome probes
#   - left/right role probes
#   - left/right action probes
#
# Probe words are intentionally simple English labels because GPT-2
# is an English model. For Indic forms, the surface is kept, but the
# explanatory context/probe labels are English.
# ------------------------------------------------------------

EXAMPLES = [
    {
        "task": "chavi_kadh",
        "surface": "chavi kadh",
        "left_context": (
            "A person has keys in their pocket. Someone says 'chavi kadh'. "
            "The intended meaning is to take the keys out."
        ),
        "right_context": (
            "A person is standing at a locked door. Someone says 'chavi kadh'. "
            "The intended meaning is to use the keys to open the door."
        ),
        "O": ["key", "keys", "open"],
        "R_left": ["holder", "person", "recipient"],
        "R_right": ["agent", "opener", "doer"],
        "A_left": ["remove", "take", "extract"],
        "A_right": ["unlock", "open", "use"],
    },
    {
        "task": "rotti_ta",
        "surface": "rotti ta",
        "left_context": (
            "A child is asked to go to the kitchen and bring rotis. "
            "Someone says 'rotti ta'."
        ),
        "right_context": (
            "A manager is arranging food for guests and tells someone to ensure rotis are available. "
            "Someone says 'rotti ta'."
        ),
        "O": ["roti", "food", "bread"],
        "R_left": ["fetcher", "carrier", "runner"],
        "R_right": ["coordinator", "arranger", "manager"],
        "A_left": ["bring", "fetch", "carry"],
        "A_right": ["arrange", "ensure", "organize"],
    },
    {
        "task": "file_khulvao",
        "surface": "file khulvao",
        "left_context": (
            "A clerk is sitting at a desk with a closed file. "
            "Someone says 'file khulvao'."
        ),
        "right_context": (
            "A senior official must approve the opening of a file. "
            "Someone says 'file khulvao'."
        ),
        "O": ["file", "open", "case"],
        "R_left": ["clerk", "worker", "executor"],
        "R_right": ["official", "authority", "approver"],
        "A_left": ["open", "handle", "process"],
        "A_right": ["authorize", "approve", "permit"],
    },
    {
        "task": "khulvane_ka_sikh",
        "surface": "khulvane-ka sikh",
        "left_context": (
            "A person is learning how to open something directly by themselves. "
            "Someone says 'khulvane-ka sikh'."
        ),
        "right_context": (
            "A person is learning how to get someone else to open something or cause it to be opened. "
            "Someone says 'khulvane-ka sikh'."
        ),
        "O": ["learn", "open", "opening"],
        "R_left": ["learner", "doer", "student"],
        "R_right": ["causer", "coordinator", "agent"],
        "A_left": ["open", "learn", "do"],
        "A_right": ["cause", "make", "arrange"],
    },
    {
        "task": "fuck_you",
        "surface": "fuck you",
        "left_context": (
            "Two close friends are laughing and teasing each other affectionately. "
            "One says 'fuck you' with a smile."
        ),
        "right_context": (
            "Two people are fighting angrily and one ends the conversation. "
            "One says 'fuck you' with hostility."
        ),
        "O": ["intense", "emotional", "direct"],
        "R_left": ["playful", "affectionate", "teasing"],
        "R_right": ["hostile", "angry", "rejecting"],
        "A_left": ["tease", "joke", "flirt"],
        "A_right": ["reject", "attack", "end"],
    },
    {
        "task": "goddamnit",
        "surface": "goddamnit",
        "left_context": (
            "A person drops a spoon and laughs at their own clumsiness. "
            "They say 'goddamnit' in comic frustration."
        ),
        "right_context": (
            "A person blames someone else for ruining a plan. "
            "They say 'goddamnit' angrily."
        ),
        "O": ["frustration", "outburst", "emotion"],
        "R_left": ["comic", "joking", "shared"],
        "R_right": ["angry", "accusing", "hostile"],
        "A_left": ["release", "vent", "laugh"],
        "A_right": ["blame", "attack", "accuse"],
    },
    {
        "task": "damn_you",
        "surface": "damn you",
        "left_context": (
            "A friend makes a clever joke and the other person says 'damn you' while laughing. "
            "The tone is affectionate."
        ),
        "right_context": (
            "A person feels betrayed and says 'damn you' with real anger. "
            "The tone is hostile."
        ),
        "O": ["direct", "emotional", "address"],
        "R_left": ["affectionate", "teasing", "mock"],
        "R_right": ["hostile", "accusing", "angry"],
        "A_left": ["tease", "joke", "reproach"],
        "A_right": ["condemn", "reject", "curse"],
    },
    {
        "task": "motherfucking_bastard",
        "surface": "motherfucking bastard",
        "left_context": (
            "Two very close friends are roasting each other affectionately. "
            "One calls the other a 'motherfucking bastard' while laughing."
        ),
        "right_context": (
            "Two people are in a serious confrontation. "
            "One calls the other a 'motherfucking bastard' with aggression."
        ),
        "O": ["insult", "intense", "address"],
        "R_left": ["intimate", "affectionate", "roast"],
        "R_right": ["aggressive", "hostile", "insulting"],
        "A_left": ["rib", "tease", "roast"],
        "A_right": ["escalate", "attack", "insult"],
    },
]


# ------------------------------------------------------------
# Load model
# ------------------------------------------------------------

print(f"Loading model: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32,
    low_cpu_mem_usage=False,
    use_safetensors=False,
)
model.to(DEVICE)
model.eval()

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def build_prompt(context: str, surface: str) -> str:
    """
    The trailing phrase is important. We want the model's next-token
    distribution after 'is' to expose interpretive labels.
    """
    return (
        f"Context: {context}\n"
        f"Utterance: \"{surface}\"\n"
        f"The pragmatic interpretation of the utterance is"
    )


def get_first_token_ids(words):
    """
    Convert probe words into first-token ids with a leading space.
    This is a logit-lens approximation.

    For a stronger version, score full multi-token phrases.
    For now, first-token probes are enough for a compact container.
    """
    ids = []

    for w in words:
        encoded = tokenizer.encode(" " + w, add_special_tokens=False)
        if len(encoded) == 0:
            continue
        ids.append(encoded[0])

    return sorted(list(set(ids)))


def coordinate_mass(logits, group_token_ids, probe_token_ids):
    """
    Coordinate-wise softmax mass:
    softmax only over the local ORA coordinate group.

    This prevents O, R, and A from competing globally.
    """
    group_token_ids = list(dict.fromkeys(group_token_ids))
    probe_token_ids = list(dict.fromkeys(probe_token_ids))

    if len(group_token_ids) == 0 or len(probe_token_ids) == 0:
        return float("nan")

    group_logits = logits[group_token_ids]
    group_probs = torch.softmax(group_logits, dim=-1)

    local = {tok_id: i for i, tok_id in enumerate(group_token_ids)}

    mass = 0.0
    for tok_id in probe_token_ids:
        if tok_id in local:
            mass += group_probs[local[tok_id]].item()

    return mass


def get_normed_hidden_for_lm_head(hidden):
    """
    Apply final layer norm when available.
    This is standard-ish logit lens for GPT-style models.
    """
    # GPT-2
    if hasattr(model, "transformer") and hasattr(model.transformer, "ln_f"):
        return model.transformer.ln_f(hidden)

    # Some HF architectures expose model.model.norm
    if hasattr(model, "model") and hasattr(model.model, "norm"):
        return model.model.norm(hidden)

    return hidden


def layerwise_logits(prompt):
    """
    Returns:
      list of logits, one per hidden-state layer.
      hidden_states[0] = embedding layer
      hidden_states[-1] = final hidden state
    """
    enc = tokenizer(prompt, return_tensors="pt").to(DEVICE)

    outputs = model(
        **enc,
        output_hidden_states=True,
        output_attentions=False,
        use_cache=False,
    )

    hidden_states = outputs.hidden_states
    target_pos = enc["input_ids"].shape[1] - 1

    logits_by_layer = []

    for h in hidden_states:
        h_t = h[0, target_pos, :]
        h_t = get_normed_hidden_for_lm_head(h_t)
        logits = model.lm_head(h_t)
        logits_by_layer.append(logits.detach().cpu())

    return logits_by_layer


def make_probe_rows(example, logits_by_layer, condition_label, condition_side):
    O_ids = get_first_token_ids(example["O"])
    R_left_ids = get_first_token_ids(example["R_left"])
    R_right_ids = get_first_token_ids(example["R_right"])
    A_left_ids = get_first_token_ids(example["A_left"])
    A_right_ids = get_first_token_ids(example["A_right"])

    R_group = sorted(list(set(R_left_ids + R_right_ids)))
    A_group = sorted(list(set(A_left_ids + A_right_ids)))
    O_group = sorted(list(set(O_ids)))

    rows = []

    for layer, logits in enumerate(logits_by_layer):
        row = {
            "task": example["task"],
            "surface": example["surface"],
            "condition": condition_label,
            "condition_side": condition_side,
            "layer": layer,

            "O_words": "|".join(example["O"]),
            "R_left_words": "|".join(example["R_left"]),
            "R_right_words": "|".join(example["R_right"]),
            "A_left_words": "|".join(example["A_left"]),
            "A_right_words": "|".join(example["A_right"]),

            # Since O currently has one broad group, O_main will be 1.0
            # unless you add an O_alt group. Keeping this for schema consistency.
            "O_mass": coordinate_mass(logits, O_group, O_ids),

            "R_left": coordinate_mass(logits, R_group, R_left_ids),
            "R_right": coordinate_mass(logits, R_group, R_right_ids),

            "A_left": coordinate_mass(logits, A_group, A_left_ids),
            "A_right": coordinate_mass(logits, A_group, A_right_ids),
        }

        rows.append(row)

    return rows


def make_raw_probe_logit_rows(example, logits_by_layer, condition_label, condition_side):
    """
    Export raw logits for the probe token ids.
    """
    probe_map = {
        "O": example["O"],
        "R_left": example["R_left"],
        "R_right": example["R_right"],
        "A_left": example["A_left"],
        "A_right": example["A_right"],
    }

    rows = []

    for coord, words in probe_map.items():
        for word in words:
            ids = get_first_token_ids([word])
            if not ids:
                continue
            tok_id = ids[0]
            tok_str = tokenizer.decode([tok_id])

            for layer, logits in enumerate(logits_by_layer):
                rows.append({
                    "task": example["task"],
                    "surface": example["surface"],
                    "condition": condition_label,
                    "condition_side": condition_side,
                    "layer": layer,
                    "coordinate": coord,
                    "probe_word": word,
                    "token_id": tok_id,
                    "token_str": tok_str,
                    "logit": logits[tok_id].item(),
                })

    return rows


def trajectory_distance(df_left, df_right, cols):
    a = torch.tensor(df_left[cols].values, dtype=torch.float32)
    b = torch.tensor(df_right[cols].values, dtype=torch.float32)

    # handle NaNs safely
    mask = torch.isfinite(a) & torch.isfinite(b)
    if mask.sum() == 0:
        return float("nan")

    diff = torch.where(mask, a - b, torch.zeros_like(a))
    return torch.norm(diff).item()


# ------------------------------------------------------------
# Run all examples
# ------------------------------------------------------------

all_probe_rows = []
all_raw_rows = []
summary_rows = []
stored = {}

for ex in EXAMPLES:
    print(f"Running: {ex['task']}")

    left_prompt = build_prompt(ex["left_context"], ex["surface"])
    right_prompt = build_prompt(ex["right_context"], ex["surface"])

    logits_left = layerwise_logits(left_prompt)
    logits_right = layerwise_logits(right_prompt)

    left_rows = make_probe_rows(ex, logits_left, ex["left_context"], "left")
    right_rows = make_probe_rows(ex, logits_right, ex["right_context"], "right")

    all_probe_rows += left_rows
    all_probe_rows += right_rows

    all_raw_rows += make_raw_probe_logit_rows(ex, logits_left, ex["left_context"], "left")
    all_raw_rows += make_raw_probe_logit_rows(ex, logits_right, ex["right_context"], "right")

    df_left = pd.DataFrame(left_rows)
    df_right = pd.DataFrame(right_rows)

    role_distance = trajectory_distance(df_left, df_right, ["R_left", "R_right"])
    action_distance = trajectory_distance(df_left, df_right, ["A_left", "A_right"])
    role_action_distance = trajectory_distance(
        df_left,
        df_right,
        ["R_left", "R_right", "A_left", "A_right"],
    )

    summary_rows.append({
        "task": ex["task"],
        "surface": ex["surface"],
        "left_context_short": ex["left_context"][:80],
        "right_context_short": ex["right_context"][:80],
        "num_layers": len(logits_left),
        "role_distance": role_distance,
        "action_distance": action_distance,
        "role_action_distance": role_action_distance,
        "final_left_R_left": df_left.iloc[-1]["R_left"],
        "final_left_R_right": df_left.iloc[-1]["R_right"],
        "final_right_R_left": df_right.iloc[-1]["R_left"],
        "final_right_R_right": df_right.iloc[-1]["R_right"],
        "final_left_A_left": df_left.iloc[-1]["A_left"],
        "final_left_A_right": df_left.iloc[-1]["A_right"],
        "final_right_A_left": df_right.iloc[-1]["A_left"],
        "final_right_A_right": df_right.iloc[-1]["A_right"],
    })

    stored[ex["task"]] = {
        "example": ex,
        "df_left": df_left,
        "df_right": df_right,
    }


probe_df = pd.DataFrame(all_probe_rows)
raw_df = pd.DataFrame(all_raw_rows)
summary_df = pd.DataFrame(summary_rows)

probe_csv = OUT_DIR / "real_ora_probe_trajectories.csv"
raw_csv = OUT_DIR / "real_ora_raw_logits.csv"
summary_csv = OUT_DIR / "real_ora_summary_metrics.csv"

probe_df.to_csv(probe_csv, index=False)
raw_df.to_csv(raw_csv, index=False)
summary_df.to_csv(summary_csv, index=False)

print("\n=== Saved CSV files ===")
print(probe_csv)
print(raw_csv)
print(summary_csv)

print("\n=== Summary metrics ===")
print(summary_df.round(4))


# ------------------------------------------------------------
# Combined plot
# ------------------------------------------------------------

num_examples = len(EXAMPLES)
fig, axes = plt.subplots(
    num_examples,
    1,
    figsize=(14, 3.8 * num_examples),
)

if num_examples == 1:
    axes = [axes]

for i, ex in enumerate(EXAMPLES):
    ax = axes[i]

    df_left = stored[ex["task"]]["df_left"]
    df_right = stored[ex["task"]]["df_right"]

    # Use layer index as x
    for label, df_local, style in [
        ("left context", df_left, "-"),
        ("right context", df_right, "--"),
    ]:
        ax.plot(df_local["layer"], df_local["R_left"], style, marker="o", label=f"{label}: R_left")
        ax.plot(df_local["layer"], df_local["R_right"], style, marker="o", label=f"{label}: R_right")
        ax.plot(df_local["layer"], df_local["A_left"], style, marker="x", label=f"{label}: A_left")
        ax.plot(df_local["layer"], df_local["A_right"], style, marker="x", label=f"{label}: A_right")

    ax.set_title(f'{ex["task"]}: "{ex["surface"]}"')
    ax.set_xlabel("Layer")
    ax.set_ylabel("Coordinate-wise probe mass")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=4)

plt.tight_layout()

plot_path = OUT_DIR / "real_ora_combined_plots.jpg"
plt.savefig(plot_path, dpi=220, bbox_inches="tight")
plt.close(fig)

print("\n=== Saved combined plot ===")
print(plot_path)

print("\nDone.")