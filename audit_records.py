"""Export the question annotations and per-document repair history from frozen records."""
import csv
import json
import sqlite3
from pathlib import Path

out = Path("results/formal")
catalog = json.loads((out / "catalog.json").read_text(encoding="utf8"))
with open("clauses.tsv", encoding="utf8") as f:
    questions = list(csv.DictReader(f, delimiter="\t"))


def save(name, rows):
    with (out / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


annotations = []
history = []
for split in ("dev", "test"):
    events = json.loads((out / f"{split}-events.json").read_text(encoding="utf8"))
    with sqlite3.connect(f"file:{out}/{split}.sqlite?mode=ro", uri=True) as db:
        traces = {i: json.loads(t) for i, t in db.execute("select id,trace from requests")}
    for q in (q for q in questions if q["split"] == split):
        doc = q["clause_id"]
        group = [e for e in events if e["clause"] == doc]
        before, after = [next(e for e in group if e["label"] == label) for label in ("before", "after")]
        old, new = catalog[doc+"-1"], catalog[doc+"-2"]
        date = traces[after["id"]]["date"]
        assert new["start"] <= date < new["end"] and new["value"] == q["new_value"]
        annotations.append(dict(split=split, document_id=doc, question=q["question"], as_of=date,
                                accepted_answer=q["new_value"], unit=q["unit"], support_id=new["paragraph"],
                                old_text=old["text"], new_text=new["text"]))
        row = dict(split=split, document_id=doc, question=q["question"], effective_paragraph=new["paragraph"])
        for label, event in (("before",before), ("after",after)):
            trace = traces[event["id"]]
            row.update({label+"_"+k:v for k,v in dict(request=event["id"],snapshot=trace["index_sha"],
                       answer=event["answer"],citation=trace["citation"],correct=event["correct"],
                       ms=event["ms"],tokens=event["tokens"]).items()})
        row["local_update"] = new["paragraph"] not in traces[before["id"]]["indexed"] and new["paragraph"] in traces[after["id"]]["indexed"]
        history.append(row)
assert len(annotations) == len(history) == 24
save("question-annotations.csv", annotations)
save("document-repair-history.csv", history)
