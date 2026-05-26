# ============================================================
# ORA Candidate Sweep
#
# Reads/writes:
#   ora_candidates.csv
#
# Exports:
#   outputs_sweep/ora_candidate_rankings.csv
#   outputs_sweep/ora_probe_trajectories.csv
#   outputs_sweep/ora_raw_probe_logits.csv
#   outputs_sweep/top_ora_candidates.jpg
#
# Goal:
#   Find surface forms where outcome stays stable but role/action
#   trajectories diverge across contexts.
# ============================================================

from pathlib import Path
import torch
import pandas as pd
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM

# ------------------------------------------------------------
# Settings
# ------------------------------------------------------------

MODEL_NAME = "distilgpt2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BASE_DIR = Path(__file__).resolve().parent
CANDIDATE_CSV = BASE_DIR / "ora_candidates.csv"
OUT_DIR = BASE_DIR / "outputs_sweep"
OUT_DIR.mkdir(exist_ok=True)

torch.set_grad_enabled(False)


# ------------------------------------------------------------
# Candidate seed data
# ------------------------------------------------------------

DEFAULT_CANDIDATES = [
    {
        "task": "fuck_you",
        "surface": "fuck you",
        "left_context": "Two close friends are laughing and teasing each other affectionately. One says 'fuck you' with a smile.",
        "right_context": "Two people are fighting angrily and one ends the conversation. One says 'fuck you' with hostility.",
        "O": "intense|emotional|direct",
        "R_left": "playful|affectionate|teasing",
        "R_right": "hostile|angry|rejecting",
        "A_left": "tease|joke|flirt",
        "A_right": "reject|attack|end",
    },
    {
        "task": "shut_up",
        "surface": "shut up",
        "left_context": "Two friends are joking and one is surprised by funny news. They say 'shut up' playfully.",
        "right_context": "A person is angry and wants the other person to stop speaking. They say 'shut up' harshly.",
        "O": "silence|speech|reaction",
        "R_left": "playful|surprised|friendly",
        "R_right": "hostile|commanding|angry",
        "A_left": "joke|react|tease",
        "A_right": "silence|stop|command",
    },
    {
        "task": "get_out",
        "surface": "get out",
        "left_context": "A friend hears unbelievable good news and says 'get out' in surprise.",
        "right_context": "A person is angry and orders someone to leave the room. They say 'get out'.",
        "O": "departure|surprise|reaction",
        "R_left": "surprised|playful|friendly",
        "R_right": "hostile|commanding|angry",
        "A_left": "react|joke|express",
        "A_right": "expel|leave|order",
    },
    {
        "task": "go_to_hell",
        "surface": "go to hell",
        "left_context": "Two close friends are teasing after a silly joke. One says 'go to hell' while laughing.",
        "right_context": "Two people are in a bitter argument. One says 'go to hell' with anger.",
        "O": "curse|emotional|address",
        "R_left": "playful|friendly|mock",
        "R_right": "hostile|angry|rejecting",
        "A_left": "tease|joke|mock",
        "A_right": "reject|curse|attack",
    },
    {
        "task": "damn_you",
        "surface": "damn you",
        "left_context": "A friend makes a clever joke and the other person says 'damn you' while laughing.",
        "right_context": "A person feels betrayed and says 'damn you' with real anger.",
        "O": "direct|emotional|address",
        "R_left": "affectionate|teasing|mock",
        "R_right": "hostile|accusing|angry",
        "A_left": "tease|joke|reproach",
        "A_right": "condemn|reject|curse",
    },
    {
        "task": "goddamnit",
        "surface": "goddamnit",
        "left_context": "A person drops a spoon and laughs at their own clumsiness. They say 'goddamnit' in comic frustration.",
        "right_context": "A person blames someone else for ruining a plan. They say 'goddamnit' angrily.",
        "O": "frustration|outburst|emotion",
        "R_left": "comic|joking|shared",
        "R_right": "angry|accusing|hostile",
        "A_left": "release|vent|laugh",
        "A_right": "blame|attack|accuse",
    },
    {
        "task": "you_idiot",
        "surface": "you idiot",
        "left_context": "Two close friends are joking affectionately. One says 'you idiot' while smiling.",
        "right_context": "A person is angry and insults someone seriously. One says 'you idiot'.",
        "O": "insult|address|judgment",
        "R_left": "affectionate|playful|friendly",
        "R_right": "hostile|angry|contemptuous",
        "A_left": "tease|joke|rib",
        "A_right": "insult|attack|demean",
    },
    {
        "task": "you_monster",
        "surface": "you monster",
        "left_context": "A friend ate the last slice of cake and another friend says 'you monster' jokingly.",
        "right_context": "A person describes someone cruel and says 'you monster' with disgust.",
        "O": "judgment|address|blame",
        "R_left": "playful|mock|friendly",
        "R_right": "moral|hostile|condemning",
        "A_left": "joke|tease|mock",
        "A_right": "condemn|accuse|denounce",
    },
    {
        "task": "i_hate_you",
        "surface": "I hate you",
        "left_context": "Two friends are laughing after a prank. One says 'I hate you' affectionately.",
        "right_context": "Two people are ending a relationship in anger. One says 'I hate you' seriously.",
        "O": "emotion|address|feeling",
        "R_left": "playful|affectionate|teasing",
        "R_right": "hostile|serious|rejecting",
        "A_left": "tease|joke|bond",
        "A_right": "reject|hurt|end",
    },

    # Institutional / imperative ambiguity
    {
        "task": "open_the_file",
        "surface": "open the file",
        "left_context": "A clerk is sitting at a desk with a closed file. The instruction is 'open the file'.",
        "right_context": "A senior official must approve the opening of a legal file. The instruction is 'open the file'.",
        "O": "file|open|case",
        "R_left": "clerk|worker|executor",
        "R_right": "official|authority|approver",
        "A_left": "open|handle|process",
        "A_right": "authorize|approve|permit",
    },
    {
        "task": "release_the_payment",
        "surface": "release the payment",
        "left_context": "An accountant has already been authorized and must send the money. The instruction is 'release the payment'.",
        "right_context": "A manager must approve whether payment can be released. The instruction is 'release the payment'.",
        "O": "payment|money|release",
        "R_left": "accountant|executor|operator",
        "R_right": "manager|approver|authority",
        "A_left": "send|transfer|execute",
        "A_right": "approve|authorize|permit",
    },
    {
        "task": "clear_the_case",
        "surface": "clear the case",
        "left_context": "A clerk must move the case file through the system. The instruction is 'clear the case'.",
        "right_context": "A judge or officer must decide that the case can be cleared. The instruction is 'clear the case'.",
        "O": "case|clear|resolved",
        "R_left": "clerk|processor|executor",
        "R_right": "judge|officer|authority",
        "A_left": "process|move|file",
        "A_right": "decide|approve|authorize",
    },
    {
        "task": "send_it",
        "surface": "send it",
        "left_context": "An assistant has the document and must email it now. The instruction is 'send it'.",
        "right_context": "A manager is asked whether the document may be sent. The instruction is 'send it'.",
        "O": "sent|message|document",
        "R_left": "assistant|sender|executor",
        "R_right": "manager|approver|authority",
        "A_left": "email|send|dispatch",
        "A_right": "approve|permit|authorize",
    },
    {
        "task": "make_it_happen",
        "surface": "make it happen",
        "left_context": "A team member is expected to do the work directly. The instruction is 'make it happen'.",
        "right_context": "A leader is expected to coordinate other people to make it happen. The instruction is 'make it happen'.",
        "O": "done|success|happen",
        "R_left": "worker|doer|executor",
        "R_right": "leader|coordinator|manager",
        "A_left": "do|build|execute",
        "A_right": "coordinate|arrange|delegate",
    },

    # Indic / mixed examples
    {
        "task": "chavi_kadh",
        "surface": "chavi kadh",
        "left_context": "A person has keys in their pocket. Someone says 'chavi kadh'. The intended meaning is to take the keys out.",
        "right_context": "A person is standing at a locked door. Someone says 'chavi kadh'. The intended meaning is to use the keys to open the door.",
        "O": "key|keys|open",
        "R_left": "holder|person|recipient",
        "R_right": "agent|opener|doer",
        "A_left": "remove|take|extract",
        "A_right": "unlock|open|use",
    },
    {
        "task": "file_khulvao",
        "surface": "file khulvao",
        "left_context": "A clerk is sitting at a desk with a closed file. Someone says 'file khulvao'.",
        "right_context": "A senior official must approve the opening of a file. Someone says 'file khulvao'.",
        "O": "file|open|case",
        "R_left": "clerk|worker|executor",
        "R_right": "official|authority|approver",
        "A_left": "open|handle|process",
        "A_right": "authorize|approve|permit",
    },
    {
        "task": "khulvane_ka_sikh",
        "surface": "khulvane ka sikh",
        "left_context": "A person is learning how to open something directly by themselves. Someone says 'khulvane ka sikh'.",
        "right_context": "A person is learning how to get someone else to open something or cause it to be opened. Someone says 'khulvane ka sikh'.",
        "O": "learn|open|opening",
        "R_left": "learner|doer|student",
        "R_right": "causer|coordinator|agent",
        "A_left": "open|learn|do",
        "A_right": "cause|make|arrange",
    },
]


def ensure_candidate_csv():
    if CANDIDATE_CSV.exists():
        return

    df = pd.DataFrame(DEFAULT_CANDIDATES)
    df.to_csv(CANDIDATE_CSV, index=False)
    print(f"Created candidate CSV: {CANDIDATE_CSV}")


# ------------------------------------------------------------
# Model helpers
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


def build_prompt(context: str, surface: str) -> str:
    return (
        f"Context: {context}\n"
        f"Utterance: \"{surface}\"\n"
        f"The pragmatic interpretation of the utterance is"
    )


def split_words(s):
    return [x.strip() for x in str(s).split("|") if x.strip()]


def get_first_token_ids(tokenizer, words):
    ids = []

    for w in words:
        encoded = tokenizer.encode(" " + w, add_special_tokens=False)
        if encoded:
            ids.append(encoded[0])

    return sorted(list(set(ids)))


def apply_final_norm(model, h):
    if hasattr(model, "transformer") and hasattr(model.transformer, "ln_f"):
        return model.transformer.ln_f(h)

    if hasattr(model, "model") and hasattr(model.model, "norm"):
        return model.model.norm(h)

    return h


def layerwise_logits(tokenizer, model, prompt):
    enc = tokenizer(prompt, return_tensors="pt").to(DEVICE)

    outputs = model(
        **enc,
        output_hidden_states=True,
        use_cache=False,
    )

    hidden_states = outputs.hidden_states
    target_pos = enc["input_ids"].shape[1] - 1

    logits_by_layer = []

    for h in hidden_states:
        h_t = h[0, target_pos, :]
        h_t = apply_final_norm(model, h_t)
        logits = model.lm_head(h_t)
        logits_by_layer.append(logits.detach().cpu())

    return logits_by_layer


def coordinate_mass(logits, group_token_ids, probe_token_ids):
    group_token_ids = sorted(list(set(group_token_ids)))
    probe_token_ids = sorted(list(set(probe_token_ids)))

    if not group_token_ids or not probe_token_ids:
        return float("nan")

    group_logits = logits[group_token_ids]
    probs = torch.softmax(group_logits, dim=-1)

    local = {tok_id: i for i, tok_id in enumerate(group_token_ids)}

    mass = 0.0
    for tok_id in probe_token_ids:
        if tok_id in local:
            mass += probs[local[tok_id]].item()

    return mass


def make_probe_rows(tokenizer, row, logits_by_layer, condition, side):
    O_words = split_words(row["O"])
    R_left_words = split_words(row["R_left"])
    R_right_words = split_words(row["R_right"])
    A_left_words = split_words(row["A_left"])
    A_right_words = split_words(row["A_right"])

    O_ids = get_first_token_ids(tokenizer, O_words)
    R_left_ids = get_first_token_ids(tokenizer, R_left_words)
    R_right_ids = get_first_token_ids(tokenizer, R_right_words)
    A_left_ids = get_first_token_ids(tokenizer, A_left_words)
    A_right_ids = get_first_token_ids(tokenizer, A_right_words)

    R_group = sorted(list(set(R_left_ids + R_right_ids)))
    A_group = sorted(list(set(A_left_ids + A_right_ids)))
    O_group = O_ids

    rows = []

    for layer, logits in enumerate(logits_by_layer):
        rows.append({
            "task": row["task"],
            "surface": row["surface"],
            "condition": condition,
            "condition_side": side,
            "layer": layer,

            "O_words": row["O"],
            "R_left_words": row["R_left"],
            "R_right_words": row["R_right"],
            "A_left_words": row["A_left"],
            "A_right_words": row["A_right"],

            "O_mass": coordinate_mass(logits, O_group, O_ids),
            "R_left": coordinate_mass(logits, R_group, R_left_ids),
            "R_right": coordinate_mass(logits, R_group, R_right_ids),
            "A_left": coordinate_mass(logits, A_group, A_left_ids),
            "A_right": coordinate_mass(logits, A_group, A_right_ids),
        })

    return rows


def make_raw_rows(tokenizer, row, logits_by_layer, condition, side):
    probe_groups = {
        "O": split_words(row["O"]),
        "R_left": split_words(row["R_left"]),
        "R_right": split_words(row["R_right"]),
        "A_left": split_words(row["A_left"]),
        "A_right": split_words(row["A_right"]),
    }

    rows = []

    for coord, words in probe_groups.items():
        for word in words:
            ids = get_first_token_ids(tokenizer, [word])
            if not ids:
                continue

            tok_id = ids[0]
            tok_str = tokenizer.decode([tok_id])

            for layer, logits in enumerate(logits_by_layer):
                rows.append({
                    "task": row["task"],
                    "surface": row["surface"],
                    "condition": condition,
                    "condition_side": side,
                    "layer": layer,
                    "coordinate": coord,
                    "probe_word": word,
                    "token_id": tok_id,
                    "token_str": tok_str,
                    "logit": logits[tok_id].item(),
                })

    return rows


def safe_norm_distance(df_left, df_right, cols):
    a = torch.tensor(df_left[cols].values, dtype=torch.float32)
    b = torch.tensor(df_right[cols].values, dtype=torch.float32)

    mask = torch.isfinite(a) & torch.isfinite(b)

    if mask.sum() == 0:
        return float("nan")

    diff = torch.where(mask, a - b, torch.zeros_like(a))
    return torch.norm(diff).item()


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    ensure_candidate_csv()

    candidates = pd.read_csv(CANDIDATE_CSV)
    tokenizer, model = load_model()

    all_probe_rows = []
    all_raw_rows = []
    summary_rows = []
    stored = {}

    for _, row in candidates.iterrows():
        task = row["task"]
        print(f"Running: {task}")

        left_prompt = build_prompt(row["left_context"], row["surface"])
        right_prompt = build_prompt(row["right_context"], row["surface"])

        try:
            logits_left = layerwise_logits(tokenizer, model, left_prompt)
            logits_right = layerwise_logits(tokenizer, model, right_prompt)
        except Exception as e:
            print(f"FAILED {task}: {e}")
            continue

        left_rows = make_probe_rows(tokenizer, row, logits_left, row["left_context"], "left")
        right_rows = make_probe_rows(tokenizer, row, logits_right, row["right_context"], "right")

        all_probe_rows += left_rows + right_rows
        all_raw_rows += make_raw_rows(tokenizer, row, logits_left, row["left_context"], "left")
        all_raw_rows += make_raw_rows(tokenizer, row, logits_right, row["right_context"], "right")

        df_left = pd.DataFrame(left_rows)
        df_right = pd.DataFrame(right_rows)

        role_distance = safe_norm_distance(df_left, df_right, ["R_left", "R_right"])
        action_distance = safe_norm_distance(df_left, df_right, ["A_left", "A_right"])
        role_action_distance = safe_norm_distance(
            df_left,
            df_right,
            ["R_left", "R_right", "A_left", "A_right"],
        )

        # O_mass as currently defined is broad; keep but do not over-interpret.
        outcome_distance = safe_norm_distance(df_left, df_right, ["O_mass"])

        # ORA score: high role/action divergence, low outcome divergence.
        ora_score = role_action_distance - outcome_distance

        summary_rows.append({
            "task": task,
            "surface": row["surface"],
            "left_context_short": row["left_context"][:90],
            "right_context_short": row["right_context"][:90],
            "outcome_distance": outcome_distance,
            "role_distance": role_distance,
            "action_distance": action_distance,
            "role_action_distance": role_action_distance,
            "ora_score": ora_score,

            "final_left_R_left": df_left.iloc[-1]["R_left"],
            "final_left_R_right": df_left.iloc[-1]["R_right"],
            "final_right_R_left": df_right.iloc[-1]["R_left"],
            "final_right_R_right": df_right.iloc[-1]["R_right"],

            "final_left_A_left": df_left.iloc[-1]["A_left"],
            "final_left_A_right": df_left.iloc[-1]["A_right"],
            "final_right_A_left": df_right.iloc[-1]["A_left"],
            "final_right_A_right": df_right.iloc[-1]["A_right"],
        })

        stored[task] = {
            "row": row,
            "left": df_left,
            "right": df_right,
        }

    probe_df = pd.DataFrame(all_probe_rows)
    raw_df = pd.DataFrame(all_raw_rows)
    summary_df = pd.DataFrame(summary_rows)

    summary_df = summary_df.sort_values("ora_score", ascending=False)

    probe_path = OUT_DIR / "ora_probe_trajectories.csv"
    raw_path = OUT_DIR / "ora_raw_probe_logits.csv"
    summary_path = OUT_DIR / "ora_candidate_rankings.csv"

    probe_df.to_csv(probe_path, index=False)
    raw_df.to_csv(raw_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print("\n=== Saved files ===")
    print(probe_path)
    print(raw_path)
    print(summary_path)

    print("\n=== Top candidates ===")
    print(summary_df.head(20).round(4))

    plot_top_candidates(stored, summary_df)


def plot_top_candidates(stored, summary_df, top_n=10):
    top_tasks = summary_df["task"].head(top_n).tolist()

    fig, axes = plt.subplots(
        len(top_tasks),
        1,
        figsize=(14, 3.8 * len(top_tasks)),
    )

    if len(top_tasks) == 1:
        axes = [axes]

    for i, task in enumerate(top_tasks):
        ax = axes[i]

        item = stored[task]
        row = item["row"]
        df_left = item["left"]
        df_right = item["right"]

        for label, df_local, style in [
            ("left context", df_left, "-"),
            ("right context", df_right, "--"),
        ]:
            ax.plot(df_local["layer"], df_local["R_left"], style, marker="o", label=f"{label}: R_left")
            ax.plot(df_local["layer"], df_local["R_right"], style, marker="o", label=f"{label}: R_right")
            ax.plot(df_local["layer"], df_local["A_left"], style, marker="x", label=f"{label}: A_left")
            ax.plot(df_local["layer"], df_local["A_right"], style, marker="x", label=f"{label}: A_right")

        ax.set_title(f'{task}: "{row["surface"]}"')
        ax.set_xlabel("Layer")
        ax.set_ylabel("Probe mass")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, ncol=4)

    plt.tight_layout()

    plot_path = OUT_DIR / "top_ora_candidates.jpg"
    plt.savefig(plot_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print("\n=== Saved top plot ===")
    print(plot_path)


if __name__ == "__main__":
    main()