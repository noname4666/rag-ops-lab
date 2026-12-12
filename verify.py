"""Independent read-only checks of published evidence. Requires only Python stdlib."""
import csv
import hashlib
import json
import sqlite3
from pathlib import Path

ROOT=Path("results/formal")


def load(name):
    return json.loads((ROOT/name).read_text(encoding="utf8"))


def verify():
    for line in (ROOT/"frozen.sha256").read_text().splitlines():
        digest,name=line.split(None,1)
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest, name
    docs=load("catalog.json")
    rows=list(csv.DictReader(open("clauses.tsv",encoding="utf8"),delimiter="\t"))
    assert len({r["clause_id"] for r in rows})==24 and len(docs)==48
    for split in ("dev","test"):
        group=[r for r in rows if r["split"]==split]
        mapping={r["clause_id"]:r for r in group}
        assert len(group)==12 and sum(r["old_value"]!=r["new_value"] for r in group)==8
        for r in group:
            keys=[r["clause_id"]+suffix for suffix in ("-1","-2")]
            for date,suffix in [("2026-08-31","-1"),("2026-09-01","-2")]:
                assert [k for k in keys if docs[k]["start"]<=date<docs[k]["end"]]==[r["clause_id"]+suffix]
        db=sqlite3.connect(f"file:{ROOT}/{split}.sqlite?mode=ro",uri=True)
        assert db.execute("pragma integrity_check").fetchone()==("ok",)
        traces={k:json.loads(v) for k,v in db.execute("select id,trace from requests")}
        db.close()
        events=load(split+"-events.json")
        labels=load(split+"-labels.json")
        assert len(events)==len(traces)==len(labels)==49
        for e in events:
            t=traces[e["id"]]
            r=mapping[e["clause"]]
            ids=[key for key,score in t["candidates"]]
            key=r["clause_id"]+"-2"
            assert len(ids)==len(set(ids))==5 and set(ids)<=set(t["indexed"])
            assert labels[e["id"]]==e["label"] and t["answer"]==e["answer"]
            assert e["recalled"]==(key in ids) and e["in_context"]==(key in t["context"])
            assert e["correct"]==(t["answer"]==r["new_value"])
            assert e["supported"]==(e["correct"] and t["citation"]==key)
            assert docs[t["context"][0]]["text"] in t["prompt"]
            assert t["input_tokens"]+t["output_tokens"]==e["tokens"]
        active=set(load(split+"-active-index.json"))
        previous=set(load(split+"-rollback-index.json"))
        assert previous<active and len(active-previous)==3
    for b in load("benchmark.json"):
        if b["status"]=="measured":
            assert len(b["elapsed_ms"])==20 and b["peak_bytes"]<2**30
            assert b["matching_gpu_rows"]==b["batch"] and b["max_rank_score_gap"]<1e-5
        else:
            assert b["matrix_bytes"]>2**30
    print("PASS: frozen inputs, 48 paragraphs, date boundaries, 98 traces, reversible manifests, GPU metrics")


if __name__=="__main__":
    verify()
