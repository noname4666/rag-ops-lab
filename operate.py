"""Operate on a separate serving manifest; frozen evaluation records remain addressable."""
import argparse
import json
import shutil
import sqlite3
from pathlib import Path

import torch

from quality import AS_OF, COMMAND, OUT, Service, agent, applicable, build

STATE = Path("replay-state")


def atomic(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2),encoding="utf8")
    temp.replace(path)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("op", choices=["start","ask","repair","rollback","impact","replay","clean"])
    p.add_argument("--clause",default="R13")
    p.add_argument("--id",default="test-0014")
    p.add_argument("--fault", choices=["none","context","generation"],default="none")
    p.add_argument("--instruction",default=COMMAND)
    args=p.parse_args()
    rows,docs=build()
    row=next(r for r in rows if r["clause_id"]==args.clause)
    active=STATE/"index.json"
    backup=STATE/"previous.json"
    if args.op=="clean":
        for file in (active,backup,STATE/"latest.json"):
            file.unlink(missing_ok=True)
        if STATE.is_dir() and not any(STATE.iterdir()):
            STATE.rmdir()
        return
    STATE.mkdir(exist_ok=True)
    if args.op=="start":
        if active.exists():
            raise SystemExit("Replay already initialized")
        atomic(active,json.loads((OUT/"test-rollback-index.json").read_text()))
        return
    if args.op=="rollback":
        atomic(active,json.loads(backup.read_text()))
        return
    if args.op in ("impact","replay"):
        db=sqlite3.connect(f"file:{OUT}/test.sqlite?mode=ro",uri=True)
        if args.op=="impact":
            for ident, data in db.execute("SELECT id,trace FROM requests"):
                trace=json.loads(data)
                if trace["subject"]==row["subject"] or any(k.startswith(args.clause+"-") for k in trace["context"]):
                    print(ident,trace["index_sha"],trace["context"],trace["answer"])
            return
        trace=json.loads(db.execute("SELECT trace FROM requests WHERE id=?",(args.id,)).fetchone()[0])
        print(json.dumps(agent(trace,docs,COMMAND),ensure_ascii=False))
        return
    if not active.exists():
        raise SystemExit("Initialize with start")
    indexed=json.loads(active.read_text())
    if args.op=="repair":
        if args.instruction != COMMAND:
            raise SystemExit("Supported instruction: "+COMMAND)
        trace=json.loads((STATE/"latest.json").read_text())
        if trace["indexed"]!=indexed or trace["subject"]!=row["subject"]:
            raise SystemExit("Run ask for the current subject and snapshot first")
        cause,action,audit=agent(trace,docs,args.instruction)
        if action!="rebuild_subject":
            raise SystemExit("No index repair proposed: "+action)
        fixes={k for k,d in docs.items() if d["subject"]==trace["subject"] and applicable(d,AS_OF)}
        atomic(backup,indexed)
        atomic(active,[k for k in docs if k in indexed or k in fixes])
        print(action, sorted(fixes-set(indexed)))
        return
    drop=args.clause+"-2" if args.fault=="context" else None
    replacement=row["old_value"] if args.fault=="generation" else None
    trace=Service([row],docs).answer(row,indexed,drop=drop,substitute=replacement)
    atomic(STATE/"latest.json",trace)
    print(trace["answer"],trace["context"],agent(trace,docs,COMMAND)[0])


if __name__=="__main__":
    main()
