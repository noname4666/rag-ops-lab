"""Budgeted exact GPU retrieval over a deterministic, generated text corpus."""
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from retrieval import select

OUT = Path("results/formal")
LIMIT = 1024**3
D = 128


def encode_corpus():
    subjects = [r["subject"] for r in csv.DictReader(open("clauses.tsv"), delimiter="\t")]
    dest = OUT / "corpus.f32"
    mmap = np.memmap(dest, dtype="float32", mode="w+", shape=(1000003, D))
    for start in range(0, len(mmap), 2048):
        # Each row is a versioned synthetic text record with a unique document number.
        texts = [f"{subjects[i % len(subjects)]} 第{i:07d}号 第{i%7+1}版" for i in
                 range(start, min(start+2048, len(mmap)))]
        packed = np.array([list(t.encode("utf8").ljust(96, b'\0')) for t in texts], dtype=np.uint8)
        ids = torch.from_numpy(packed).cuda().long()
        grams = (ids[:, :-2]*65599 + ids[:, 1:-1]*257 + ids[:, 2:]) % D
        vec = torch.zeros(len(texts), D, device="cuda")
        vec.scatter_add_(1, grams, (ids[:, 2:] != 0).float())
        mmap[start:start+len(texts)] = torch.nn.functional.normalize(vec).cpu().numpy()
    mmap.flush()
    np.save(OUT/"benchmark-queries.npy", np.array(mmap[1111:1623]))
    return torch.from_numpy(mmap)


def measured(docs, q, size):
    best = None
    times = [0., 0., 0.]
    total = time.perf_counter()
    for start in range(0, len(docs), size):
        t = time.perf_counter()
        x = docs[start:start+size].cuda()
        torch.cuda.synchronize()
        times[0] += time.perf_counter()-t
        t = time.perf_counter()
        scores = q @ x.T
        ids = torch.arange(start, start+len(x), device="cuda").expand_as(scores)
        local = select(scores, ids, 5)
        torch.cuda.synchronize()
        times[1] += time.perf_counter()-t
        t = time.perf_counter()
        if best is None:
            best = local
        else:
            best = select(torch.cat([best[0], local[0]], 1), torch.cat([best[1], local[1]], 1), 5)
        torch.cuda.synchronize()
        times[2] += time.perf_counter()-t
        del x, scores, ids
    return best, times, time.perf_counter()-total


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(LIMIT / torch.cuda.get_device_properties(0).total_memory)
    docs = encode_corpus()
    rows = []
    for n in (100003, 1000003):
        for b in (32, 512):
            q = docs[1111:1111+b].cuda()
            ref = None
            # Independent CPU FP64, eight queries over the entire corpus.
            cpu = q[:8].cpu().double()
            parts = [cpu @ x.double().T for x in docs[:n].split(8192)]
            full = torch.cat(parts, dim=1)
            for size in (n, 8192, 32768):
                row = dict(n=n, batch=b, block=size, matrix_bytes=b*n*4, vector_bytes=n*D*4)
                rows.append(row)
                if (D+b)*size*4 >= LIMIT:
                    row["status"] = "estimate_only"
                    continue
                peaks, runs, stages = [], [], []
                for rep in range(21):
                    torch.cuda.reset_peak_memory_stats()
                    (scores, ids), segments, elapsed = measured(docs[:n], q, size)
                    if rep:
                        runs.append(elapsed)
                        stages.append(segments)
                        peaks.append(torch.cuda.max_memory_allocated())
                # FP64 near-ties can reorder FP32 ranks; compare score threshold and report ID agreement.
                exact = full.argsort(dim=1, descending=True, stable=True)[:, :5]
                got = ids[:8].cpu()
                score_error = (full.gather(1, got)-scores[:8].cpu()).abs().max().item()
                gap = (full.gather(1, exact)-full.gather(1, got)).abs().max().item()
                assert gap < 1e-5 and score_error < 1e-5 and max(peaks) < LIMIT
                if ref is None:
                    ref = ids.cpu()
                row.update(status="measured", cpu_exact_id_rows=int((exact==got).all(1).sum()),
                           cpu_rows=8, max_score_error=score_error, max_rank_score_gap=gap,
                           matching_gpu_rows=int((ids.cpu()==ref).all(1).sum()),
                           qps=b*len(runs)/sum(runs), p95_ms=1000*sorted(runs)[18],
                           peak_bytes=max(peaks), stages_ms=(np.mean(stages,axis=0)*1000).tolist(),
                           elapsed_ms=[x*1000 for x in runs])
                print(n,b,size,row["p95_ms"],flush=True)
            (OUT/"benchmark.json").write_text(json.dumps(rows, indent=2))
    print("benchmark complete",flush=True)


if __name__ == "__main__":
    main()
