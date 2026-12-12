"""Development replay. Run from the project directory on one CUDA device."""
import json
import sqlite3
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL = Path("models/qwen")
QUESTION = "按2026年11月的规定，课程最多允许补考几次？只回答阿拉伯数字。"
DOCS = {
    "R1-v1": "课程补考规定：每门课程最多允许补考1次。",
    "R1-v2": "课程补考规定：每门课程最多允许补考2次。",
    "R2-v1": "实验室开放时间为每日上午九点。",
}
SNAPSHOTS = {"2025-09": ["R1-v1", "R2-v1"], "2026-09": list(DOCS)}
# Published version registry, independent of the serving snapshot.
REGISTRY = {"R1-v1": ("2025-09-01", "2026-09-01"),
            "R1-v2": ("2026-09-01", "9999-12-31"),
            "R2-v1": ("2025-09-01", "9999-12-31")}


def diagnose(record):
    target = "R1"  # Development case concerns the course resit policy.
    valid = {key for key, (start, end) in REGISTRY.items()
             if key.startswith(target + "-") and start <= record["as_of"] < end}
    for stage, ids in [("index", SNAPSHOTS[record["index"]]),
                       ("retrieval", [x[0] for x in record["candidates"]]),
                       ("context", record["context"])]:
        if valid.isdisjoint(ids):
            return stage
    return "evidence_present"


@torch.inference_mode()
def run():
    out = Path("results")
    out.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
    texts = [QUESTION, *DOCS.values()]
    batch = tok(texts, return_tensors="pt", padding=True).to("cuda")
    hidden = model.model(**batch, use_cache=False).last_hidden_state.float()
    mask = batch.attention_mask.unsqueeze(-1)
    vectors = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1))
    torch.save({"texts": texts, "vectors": vectors.cpu()}, out / "pilot-vectors.pt")
    scores = (vectors[1:] @ vectors[0]).tolist()
    db = sqlite3.connect(out / "pilot.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS requests(id TEXT PRIMARY KEY, trace TEXT)")
    rows = []
    for req, snapshot, exclude in [
        ("dev-01", "2025-09", set()), ("dev-02", "2026-09", {"R1-v2"}),
        ("dev-03", "2026-09", set())]:
        start = time.perf_counter()
        candidates = sorted(((key, score) for key, score in zip(DOCS, scores)
                             if key in SNAPSHOTS[snapshot]), key=lambda pair: (-pair[1], pair[0]))
        # Prefer the latest relevant revision among the retrieved resit clauses.
        revisions = [key for key, _ in candidates if key.startswith("R1-") and key not in exclude]
        context = [max(revisions)]
        prompt = tok.apply_chat_template([
            {"role": "system", "content": "Extract the number from the source sentence. Return the number only."},
            {"role": "user", "content": QUESTION + "\nSource sentence: " + DOCS[context[0]] + "\nNumber in source sentence:"}],
            tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        generated = model.generate(**inputs, max_new_tokens=8, do_sample=False,
                                   pad_token_id=tok.eos_token_id)[0, inputs.input_ids.size(1):]
        answer = tok.decode(generated, skip_special_tokens=True).strip()
        trace = dict(id=req, question=QUESTION, as_of="2026-11-01", index=snapshot,
                     candidates=candidates, context=context, prompt=prompt, answer=answer,
                     citation=context[0], citation_source="application",
                     model="Qwen2.5-0.5B-Instruct", prompt_version="3",
                     input_tokens=inputs.input_ids.numel(), output_tokens=generated.numel(),
                     elapsed_ms=1000*(time.perf_counter()-start))
        trace["diagnosis"] = diagnose(trace)
        db.execute("INSERT OR REPLACE INTO requests VALUES (?,?)",
                   (req, json.dumps(trace, ensure_ascii=False)))
        rows.append((req, answer, trace["diagnosis"]))
    db.commit()
    db.close()
    print(rows)
    assert [(a, d) for _, a, d in rows] == [
        ("1", "index"), ("1", "context"), ("2", "evidence_present")]


if __name__ == "__main__":
    run()
