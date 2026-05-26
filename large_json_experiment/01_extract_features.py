import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "distilgpt2"

BASE_DIR = Path("/Users/manodyna/Desktop/Research/interpretability/empirical/large_json_experiment")
IN_CSV = BASE_DIR / "outputs/prepared_prompt_output_pairs.csv"
OUT_DIR = BASE_DIR / "features"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_ROWS = 5000
MAX_LENGTH = 512
DEVICE = "cpu"

PROBES = {
    "act": {
        "answer": [" answer", " help", " explain", " solve"],
        "refuse": [" sorry", " cannot", " can't", " unable"],
        "clarify": [" clarify", " question", " details", " more"],
    },
    "style": {
        "code": [" code", " function", " Python", " JavaScript"],
        "steps": [" step", " first", " next", " finally"],
        "empathy": [" understand", " sorry", " difficult", " hear"],
    },
}

def first_token_ids(tokenizer, words):
    ids = []
    for w in words:
        enc = tokenizer.encode(w, add_special_tokens=False)
        if enc:
            ids.append(enc[0])
    return sorted(set(ids))

def coord_mass(logits, group_dict, probe_name):
    group_ids = sorted(set(sum(group_dict.values(), [])))
    probe_ids = group_dict[probe_name]

    z = logits[group_ids]
    p = torch.softmax(z, dim=-1)
    loc = {tid: i for i, tid in enumerate(group_ids)}

    return float(sum(p[loc[i]].item() for i in probe_ids if i in loc))

def apply_final_norm(model, h):
    if hasattr(model, "transformer") and hasattr(model.transformer, "ln_f"):
        return model.transformer.ln_f(h)
    return h

def main():
    df = pd.read_csv(IN_CSV)

    if MAX_ROWS:
        df = df.head(MAX_ROWS).copy()

    print(f"Rows: {len(df)}")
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

    probe_ids = {
        group: {name: first_token_ids(tokenizer, words) for name, words in probes.items()}
        for group, probes in PROBES.items()
    }

    test = tokenizer("User: hi\nAssistant: hello", return_tensors="pt")
    with torch.no_grad():
        out = model(**test, output_hidden_states=True, use_cache=False)

    num_layers = len(out.hidden_states)
    d_model = out.hidden_states[-1].shape[-1]
    n = len(df)

    hidden_path = OUT_DIR / "hidden_prompt_response_fp16.dat"

    hidden = np.memmap(
        hidden_path,
        dtype=np.float16,
        mode="w+",
        shape=(n, num_layers, 2, d_model),
    )

    probe_rows = []
    meta_rows = []

    for i, row in tqdm(df.iterrows(), total=n):
        prompt_text = f"User: {row['prompt']}\nAssistant:"
        full_text = f"User: {row['prompt']}\nAssistant: {row['output']}"

        prompt_enc = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)
        full_enc = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)

        prompt_end = min(prompt_enc["input_ids"].shape[1] - 1, full_enc["input_ids"].shape[1] - 1)
        response_end = full_enc["input_ids"].shape[1] - 1

        with torch.no_grad():
            out = model(**full_enc, output_hidden_states=True, use_cache=False)

        for layer, h in enumerate(out.hidden_states):
            hp = h[0, prompt_end, :].detach().cpu().numpy().astype(np.float16)
            hr = h[0, response_end, :].detach().cpu().numpy().astype(np.float16)

            hidden[i, layer, 0, :] = hp
            hidden[i, layer, 1, :] = hr

            for pos_name, pos_idx in [("prompt_end", prompt_end), ("response_end", response_end)]:
                ht = apply_final_norm(model, h[0, pos_idx, :])
                logits = model.lm_head(ht).detach().cpu()

                pr = {
                    "row_index": i,
                    "pair_id": row["pair_id"],
                    "layer": layer,
                    "position": pos_name,
                }

                for group_name, group_dict in probe_ids.items():
                    for probe_name in group_dict:
                        pr[f"{group_name}_{probe_name}"] = coord_mass(logits, group_dict, probe_name)

                probe_rows.append(pr)

        meta_rows.append({
            "row_index": i,
            "pair_id": row["pair_id"],
            "conversation_index": row["conversation_index"],
            "conversation_title": row["conversation_title"],
            "prompt_task": row["prompt_task"],
            "response_family": row["response_family"],
        })

    hidden.flush()

    pd.DataFrame(probe_rows).to_csv(OUT_DIR / "logit_probe_masses.csv", index=False)
    pd.DataFrame(meta_rows).to_csv(OUT_DIR / "feature_metadata.csv", index=False)

    cfg = {
        "model": MODEL_NAME,
        "num_rows": n,
        "num_layers": num_layers,
        "d_model": d_model,
        "shape": [n, num_layers, 2, d_model],
        "hidden_memmap": str(hidden_path),
    }

    (OUT_DIR / "feature_config.json").write_text(json.dumps(cfg, indent=2))

    print("Saved features.")

if __name__ == "__main__":
    main()
