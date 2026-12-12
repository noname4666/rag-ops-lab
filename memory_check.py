"""Sample process VRAM in a separate single-condition replay using nvidia-smi."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

OUT=Path("results/formal")


def worker():
    import numpy as np
    import torch
    from benchmark import D, LIMIT, measured
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(LIMIT/torch.cuda.get_device_properties(0).total_memory)
    docs=torch.from_numpy(np.memmap(OUT/"corpus.f32",dtype="float32",mode="c",shape=(1000003,D)))
    q=docs[1111:1623].cuda()
    for i in range(3):
        measured(docs,q,32768)


def monitor():
    p=subprocess.Popen([sys.executable,__file__,"worker"])
    samples=[]
    while p.poll() is None:
        rows=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader,nounits"],text=True)
        for row in rows.splitlines():
            fields=row.split(",")
            if fields[0].strip()==str(p.pid):
                samples.append(int(fields[1]))
        time.sleep(.05)
    if p.returncode or not samples:
        raise RuntimeError((p.returncode,samples))
    result={"documents":1000003,"batch":512,"block":32768,"samples":len(samples),
            "max_observed_process_mib":max(samples),"source":"nvidia-smi sample maximum"}
    (OUT/"process-memory.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    worker() if len(sys.argv)>1 else monitor()
