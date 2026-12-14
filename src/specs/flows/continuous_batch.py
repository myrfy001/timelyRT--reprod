"""Inference flow: Continuous batching, tile-aligned chunked prefill, LEAD=1 lookahead."""

import timely
from timely import timeof

CHUNK_SIZE = 1024


@timely.flow(chunk_align="tile_m", eviction="lifo", lead=1, max_concurrency=64, prefix_caching=True)
def serve(req, state):
    toks = timely.req_prompt(req)
    for t in range(req.max_tok):
        y = timely.submit(model, toks, state, chunk=True).at(t)
        toks = timely.sample(y, wait=False)
        timely.emit(req, toks).at(timeof(toks))
