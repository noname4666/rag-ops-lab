"""Exact cosine search over unit vectors. Ties prefer the lower corpus row ID."""
import json
import math
import time
from pathlib import Path

import torch


def select(scores, ids, k):
    count = min(k, scores.shape[1])
    values, positions = scores.topk(min(count + 1, scores.shape[1]), sorted=True)
    boundary_ties = (values[:, count] == values[:, count-1]).nonzero().flatten().tolist() if values.shape[1] > count else []
    positions = positions[:, :count].contiguous()
    for row in boundary_ties:
        threshold = values[row, count-1]
        above = (scores[row] > threshold).nonzero().flatten()
        tied = (scores[row] == threshold).nonzero().flatten()
        tie_ids = ids[row, tied]
        chosen = tie_ids.topk(count-len(above), largest=False).indices
        positions[row] = torch.cat([above, tied[chosen]])
    chosen_ids = ids.gather(1, positions)
    chosen_scores = scores.gather(1, positions)
    by_id = chosen_ids.argsort(dim=1)
    order = by_id.gather(1, chosen_scores.gather(1, by_id).argsort(dim=1, descending=True, stable=True))
    return chosen_scores.gather(1, order), chosen_ids.gather(1, order)


def retrieve(cpu_docs, queries, chunk, k=5):
    best = None
    for start in range(0, len(cpu_docs), chunk):
        docs = cpu_docs[start:start+chunk].to(queries.device)
        scores = queries @ docs.T
        ids = torch.arange(start, start + len(docs), device=queries.device).expand_as(scores)
        local = select(scores, ids, k)
        if best is None:
            best = local
        else:
            best = select(torch.cat((best[0], local[0]), 1), torch.cat((best[1], local[1]), 1), k)
        del docs, scores, ids
    return best


def main():
    torch.manual_seed(20261203)
    torch.backends.cuda.matmul.allow_tf32 = False
    docs = torch.nn.functional.normalize(torch.randn(100003, 128))
    docs[:12] = docs[0].clone()
    queries = docs[:32].cuda()
    ref = queries.cpu() @ docs[:131].T
    ids = ref.argsort(dim=1, descending=True, stable=True)[:, :5]
    for size in (8, 64, 131):
        vals, got = retrieve(docs[:131], queries, size)
        assert got.cpu().equal(ids) and torch.allclose(vals.cpu(), ref.gather(1, ids), atol=1e-5)
    rows = []
    for batch in (32, 512):
        queries = docs[100:100+batch].cuda()
        reference = None
        for size in (len(docs), 8192, 32768):
            timings = []
            for repeat in range(21):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                values, indices = retrieve(docs, queries, size)
                torch.cuda.synchronize()
                if repeat:
                    timings.append(time.perf_counter()-start)
            if reference is None:
                reference = indices.cpu()
            assert reference.equal(indices.cpu())
            rows.append(dict(batch=batch, block=size, documents=len(docs), repeats=len(timings),
                             queries_per_second=batch*len(timings)/sum(timings),
                             p95_ms=1000*sorted(timings)[math.ceil(.95*len(timings))-1],
                             peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))
    Path("results").mkdir(exist_ok=True)
    Path("results/retrieval-pilot.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
