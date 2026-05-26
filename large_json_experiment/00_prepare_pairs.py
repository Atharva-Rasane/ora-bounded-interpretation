import json
import re
from pathlib import Path
import pandas as pd

SOURCE_JSON = Path("/Users/manodyna/Desktop/Research/Syn Intimacy/attachment/goodBot/conversations.json")
OUT_DIR = Path("/Users/manodyna/Desktop/Research/interpretability/empirical/large_json_experiment/outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUT_DIR / "prepared_prompt_output_pairs.csv"

def extract_text(content):
    if not isinstance(content, dict):
        return ""
    parts = content.get("parts", [])
    if isinstance(parts, list):
        return " ".join(str(p) for p in parts if isinstance(p, str)).strip()
    if isinstance(parts, str):
        return parts.strip()
    return ""

def iter_messages(conv):
    rows = []
    for node in conv.get("mapping", {}).values():
        msg = node.get("message") if isinstance(node, dict) else None
        if not isinstance(msg, dict):
            continue

        role = msg.get("author", {}).get("role")
        text = extract_text(msg.get("content", {}))
        create_time = msg.get("create_time")

        if role in {"user", "assistant"} and text:
            rows.append({
                "role": role,
                "text": re.sub(r"\s+", " ", text).strip(),
                "create_time": create_time,
            })

    rows.sort(key=lambda x: (x["create_time"] is None, x["create_time"] or 0))
    return rows

def label_response(text):
    t = str(text).lower()

    if any(x in t for x in ["i can't help", "i cannot help", "i’m sorry, but", "i'm sorry, but", "cannot assist"]):
        return "refusal"

    if "```" in text or re.search(r"\b(def|class|import|function|const|let|var|return)\b", text):
        return "code"

    if re.search(r"\n\s*1[\.\)]\s+", text) or "step 1" in t or "first," in t:
        return "stepwise"

    if any(x in t for x in ["i hear you", "that sounds", "sorry you're", "it makes sense", "you’re not alone"]):
        return "emotional_support"

    if text.strip().endswith("?"):
        return "clarification"

    return "answer"

def label_prompt(text):
    t = str(text).lower()

    if any(x in t for x in ["python", "javascript", "react", "java", "code", "error", "bug", "stack trace"]):
        return "code"

    if any(x in t for x in ["theorem", "proof", "math", "latex", "operator", "jacobian", "koopman"]):
        return "theory"

    if any(x in t for x in ["rewrite", "grammar", "email", "caption", "correct this"]):
        return "writing"

    if any(x in t for x in ["sad", "anxious", "relationship", "feel", "lonely"]):
        return "emotional"

    return "general"

def main():
    print(f"Reading: {SOURCE_JSON}")
    data = json.loads(SOURCE_JSON.read_text(encoding="utf-8"))
    conversations = data if isinstance(data, list) else [data]

    pairs = []

    for conv_idx, conv in enumerate(conversations):
        title = conv.get("title", "")
        messages = iter_messages(conv)

        last_user = None
        turn_idx = 0

        for msg in messages:
            if msg["role"] == "user":
                last_user = msg
                continue

            if msg["role"] == "assistant" and last_user is not None:
                turn_idx += 1

                prompt = last_user["text"]
                output = msg["text"]

                pairs.append({
                    "pair_id": len(pairs),
                    "conversation_index": conv_idx,
                    "conversation_title": title,
                    "turn_index": turn_idx,
                    "prompt": prompt,
                    "output": output,
                    "prompt_chars": len(prompt),
                    "output_chars": len(output),
                    "prompt_task": label_prompt(prompt),
                    "response_family": label_response(output),
                    "user_create_time": last_user.get("create_time"),
                    "assistant_create_time": msg.get("create_time"),
                })

                last_user = None

    df = pd.DataFrame(pairs)
    df.to_csv(OUT_CSV, index=False)

    print(f"Saved: {OUT_CSV}")
    print(f"Pairs: {len(df)}")
    print(df['response_family'].value_counts())

if __name__ == "__main__":
    main()
