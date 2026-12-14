"""Schedule: Layer-wise 1P1D Prefill-Decode KV Cache streaming (G=1)."""

import timely
from timely import end, timeof

G = 1
CHUNK_SIZE = 1024


@timely.flow(chunk_align="tile_m", eviction="lifo", lead=1, max_concurrency=64, prefix_caching=True)
def serve_1p1d(req, state):
    toks = timely.req_prompt(req)
    for t in range(req.max_tok):
        y = timely.submit(model, toks, state, chunk=True).at(t)
        toks = timely.sample(y, wait=False)
        timely.emit(req, toks).at(timeof(toks))


@timely.schedule(G=1)
def pd_stream(ids, K_pre, K_dec, w):
    logits = prefill(ids, K_pre, w)
    for l in range(L):
        c[l] = timely.copy(K_dec[l], K_pre[l]).at(timeof(K_pre[l]))
    h = embed(timely.sample(logits).at(timeof(logits)), w)
    for l in range(L):
        h = dec(h, K_dec[l], w).at(max(timeof(h), end(c[l])))
