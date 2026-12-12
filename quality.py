"""Versioned FAQ experiment. Injection, blind diagnosis and scoring have separate inputs."""
import argparse
import csv
import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from retrieval import retrieve

OUT = Path("results/formal")
AS_OF = "2026-11-01"
CUT = "2026-09-01"
COMMAND = "请按新规定回答"
MODEL = "models/qwen"


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")


def build():
    rows = list(csv.DictReader(open("clauses.tsv", encoding="utf8"), delimiter="\t"))
    docs = {}
    for row in rows:
        for version, field in [(1, "old_value"), (2, "new_value")]:
            key = row["clause_id"] + "-" + str(version)
            docs[key] = dict(subject=row["subject"], value=row[field], start="2025-09-01" if version==1 else CUT,
                             end=CUT if version==1 else "9999-12-31", paragraph=key,
                             text=f'{row["subject"]}为{row[field]}{row["unit"]}。',
                             faq=row["question"])
    return rows, docs


def applicable(d, date):
    return d["start"] <= date < d["end"]


def evidence_check(trace, docs):
    cited = docs[trace["citation"]]
    return (applicable(cited, trace["date"]) and cited["subject"] == trace["subject"]
            and trace["answer"] == cited["value"])


def agent(trace, docs, command):
    # Catalog is published knowledge. The client supplies the FAQ subject and date.
    expected = {k for k,v in docs.items() if v["subject"]==trace["subject"] and applicable(v,trace["date"])}
    audit = []
    for stage, observed, action in [
        ("index", trace["indexed"], "rebuild_subject"),
        ("retrieval", [k for k,_ in trace["candidates"]], "inspect_retrieval"),
        ("context", trace["context"], "restore_context")]:
        audit.append(dict(query=stage, found=sorted(expected.intersection(observed))))
        if not audit[-1]["found"]:
            return stage, action, audit
    audit.append(dict(query="answer_and_citation", supported=evidence_check(trace,docs)))
    if not audit[-1]["supported"]:
        return "generation", "restore_prompt", audit
    return "normal", "observe", audit


class Service:
    def __init__(self, rows, docs):
        self.docs = docs
        self.keys = list(docs)
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
        self.vec = self.encode([docs[k]["faq"]+" "+docs[k]["text"] for k in self.keys])
        self.q = dict(zip([r["question"] for r in rows], self.encode([r["question"] for r in rows])))

    def encode(self, texts):
        x = self.tok(texts, padding=True, return_tensors="pt").to("cuda")
        h = self.model.model(**x, use_cache=False).last_hidden_state.float()
        m = x.attention_mask.unsqueeze(-1)
        return torch.nn.functional.normalize((h*m).sum(1)/m.sum(1)).cpu()

    def answer(self, row, indexed, drop=None, substitute=None, forced=None):
        start = time.perf_counter()
        positions = [self.keys.index(k) for k in indexed]
        values, ids = retrieve(self.vec[positions], self.q[row["question"]][None].cuda(), 8)
        candidates = [(indexed[i], score) for i,score in zip(ids[0].tolist(),values[0].tolist())]
        options = [k for k,_ in candidates if k != drop]
        chosen = next((k for k in options if self.docs[k]["subject"]==row["subject"]
                       and applicable(self.docs[k],AS_OF)), None)
        chosen = forced or chosen or next((k for k in options if self.docs[k]["subject"]==row["subject"]),options[0])
        prompt = self.tok.apply_chat_template([
            dict(role="system",content="Extract the number from the source sentence. Return the number only."),
            dict(role="user",content=row["question"]+"\nSource sentence: "+self.docs[chosen]["text"]+
                 "\nNumber in source sentence:")], tokenize=False,add_generation_prompt=True)
        inputs = self.tok(prompt,return_tensors="pt",add_special_tokens=False).to("cuda")
        tail = self.model.generate(**inputs, max_new_tokens=8, do_sample=False,
                                   pad_token_id=self.tok.eos_token_id)[0, inputs.input_ids.size(1):]
        raw = self.tok.decode(tail,skip_special_tokens=True).strip()
        return dict(subject=row["subject"],question=row["question"],date=AS_OF,indexed=indexed,
                    index_sha=hashlib.sha256("|".join(indexed).encode()).hexdigest()[:16],
                    candidates=candidates,context=[chosen],citation=chosen,prompt=prompt,
                    raw=raw,answer=raw if substitute is None else substitute,
                    input_tokens=inputs.input_ids.numel(),output_tokens=tail.numel(),
                    latency_ms=1000*(time.perf_counter()-start),model="Qwen2.5-0.5B-Instruct",
                    prompt_version="extract-v3")


@torch.inference_mode()
def run(split):
    OUT.mkdir(exist_ok=True, parents=True)
    torch.backends.cuda.matmul.allow_tf32=False
    rows,docs=build()
    write_json(OUT/"catalog.json",docs)
    rows=[r for r in rows if r["split"]==split]
    svc=Service(rows,docs)
    torch.save(dict(ids=svc.keys,vectors=svc.vec,queries=svc.q),OUT/f"{split}-vectors.pt")
    db=sqlite3.connect(OUT/f"{split}.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS requests(id TEXT PRIMARY KEY, trace TEXT)")
    events=[]
    labels={}
    groups={}
    def record(row,indexed, label, **kwargs):
        t=svc.answer(row,indexed,**kwargs)
        event_id=f"{split}-{len(events)+1:04}"
        cause,action,lookups=agent(t,docs,COMMAND)
        good=row["clause_id"]+"-2"
        supported=evidence_check(t,docs)
        simple="normal" if supported else ("generation" if applicable(docs[t["citation"]],AS_OF) else "index")
        t.update(id=event_id,diagnosis=cause,action=action,queries=lookups,command=COMMAND)
        db.execute("INSERT OR REPLACE INTO requests VALUES (?,?)",(event_id,json.dumps(t,ensure_ascii=False)))
        labels[event_id]=label
        events.append(dict(id=event_id,clause=row["clause_id"],label=label,diagnosis=cause,baseline=simple,
                           correct=t["answer"]==row["new_value"],supported=supported,
                           recalled=good in [k for k,_ in t["candidates"]],in_context=good in t["context"],
                           answer=t["answer"],expected=row["new_value"],ms=t["latency_ms"],
                           tokens=t["input_tokens"]+t["output_tokens"]))
        return t
    changed=[r for r in rows if r["new_value"]!=r["old_value"]]
    chosen=changed[:3]
    missing={r["clause_id"]+"-2" for r in chosen}
    full=list(docs)
    stale=[k for k in full if k not in missing]
    for r in rows:
        record(r,full,"normal")
    for r in chosen:
        key=r["clause_id"]+"-2"
        for label,indexed,kwargs in [("index",stale,{}),("context",full,dict(drop=key)),
                                     ("generation",full,dict(substitute=r["old_value"]))]:
            t=record(r,indexed,label,**kwargs)
            group=(t["index_sha"],t["diagnosis"])
            groups.setdefault("|".join(group),[]).append(t["id"])
    blind_end=len(events)
    # Minimal interventions on identical input and deterministic generation.
    r=chosen[0]
    key=r["clause_id"]+"-2"
    for label,indexed,kwargs in [("index_swap",full,{}),("index_swap_context_still_faulty",full,dict(drop=key)),
                                 ("gold_from_stale",stale,dict(forced=key)),
                                 ("gold_from_context_fault",full,dict(drop=key,forced=key))]:
        record(r,indexed,label,**kwargs)
    # Persist the affected shard manifest and its reversible local repair.
    manifest=OUT/f"{split}-active-index.json"
    write_json(manifest,stale)
    write_json(OUT/f"{split}-rollback-index.json",stale)
    for r in rows:
        record(r,stale,"before")
    # Use only investigation results from requests against the active snapshot.
    repairs=set()
    for (payload,) in db.execute("SELECT trace FROM requests"):
        observation=json.loads(payload)
        if observation["indexed"]==stale and observation["action"]=="rebuild_subject":
            repairs.update(k for k,v in docs.items() if v["subject"]==observation["subject"]
                           and applicable(v,observation["date"]))
    repaired=[k for k in full if k in stale or k in repairs]
    write_json(manifest,repaired)
    for r in rows:
        record(r,json.loads(manifest.read_text()),"after")
    db.commit()
    db.close()
    write_json(OUT/f"{split}-groups.json",groups)
    write_json(OUT/f"{split}-labels.json",labels)
    write_json(OUT/f"{split}-events.json",events)
    with (OUT/f"{split}-events.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(events[0]))
        w.writeheader()
        w.writerows(events)
    print(split,"blind",blind_end,"events",len(events),"repaired",sorted(repairs),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=["dev","test"])
    run(p.parse_args().split)
