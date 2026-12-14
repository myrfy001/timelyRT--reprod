"""Schedule: Tensor-Parallel microbatch overlap (NB=2, staggered by II)."""

import timely
from timely import timeof

TP = 2
CHUNK_SIZE = 512


@timely.flow(chunk_align="tile_m", eviction="lifo", lead=1, max_concurrency=64, prefix_caching=True)
def serve_tp(req, state):
    toks = timely.req_prompt(req)
    for t in range(req.max_tok):
        y = timely.submit(model, toks, state, chunk=True).at(t)
        toks = timely.sample(y, wait=False)
        timely.emit(req, toks).at(timeof(toks))


@timely.schedule
def tp_overlap(X, w, K, V, *, NB=2, II=1):
    D = timely.domain(NB, at=lambda b: timely.T + b * II)
    for b in D:
        a = timely.all_reduce(attn(timely.load(X[b]).at(D[b]), w, K, V), group="tp")
        timely.store(X[b], timely.all_reduce(ffn(a, w), group="tp"))
