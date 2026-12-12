"""Display recorded evidence for the report's screenshot locations."""
import argparse
import json
import sqlite3
from pathlib import Path

root = Path("results/formal")
p = argparse.ArgumentParser()
p.add_argument("section", choices=["gpu", "incident", "recovery"])
section = p.parse_args().section
if section == "gpu":
    print("docs     batch   block    peak MiB    P95 ms    queries/s")
    for r in json.loads((root/"benchmark.json").read_text()):
        if r["batch"] == 512:
            metrics = (f"{r['peak_bytes']/2**20:9.1f} {r['p95_ms']:9.1f} {r['qps']:10.1f}"
                       if r["status"] == "measured" else f"matrix {r['matrix_bytes']/2**30:.3f} GiB > 1 GiB")
            print(f"{r['n']:7} {r['batch']:6} {r['block']:8} {metrics}")
elif section == "incident":
    with sqlite3.connect(f"file:{root}/test.sqlite?mode=ro", uri=True) as db:
        for ident, data in db.execute("SELECT id,trace FROM requests WHERE id BETWEEN 'test-0013' AND 'test-0015' ORDER BY id"):
            t = json.loads(data)
            print(ident, t["question"], t["date"], "snapshot", t["index_sha"])
            for query in t["queries"]:
                print(" ", query)
            print(" context", t["context"], "raw", t["raw"], "answer", t["answer"], "citation", t["citation"], "cause", t["diagnosis"])
else:
    print("Recorded operation sequence (results/formal/operations.log)")
    for line in (root/"operations.log").read_text().splitlines():
        if line == "replay":
            break
        if line in ("start", "ask", "repair", "rollback") or line.startswith(("12 [","14 [","rebuild_subject")):
            print(line)
