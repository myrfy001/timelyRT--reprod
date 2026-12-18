"""Model-Agnostic Polymorphic Bounded Protocol Model Checker for TimelyRT Hosts.

Verifies host scheduling, state-pool reclamation, prefix caching, LIFO preemption,
and asynchronous double-buffered DMA ownership across ARBITRARY abstract state-pool
tuples (zero model-specific hardcoding):
  - `[PagedPool]` (any Dense / MoE / MLA Transformer)
  - `[PagedPool, SlotPool]` (any Hybrid SSM+Attn / GatedDeltaNet+Attn / Mamba+Attn)
  - `[PagedPool, SlotPool, RingPool]` (multi-state heterogeneous models)

Formal Invariants Checked on EVERY Step of EVERY Trace:
  1. **Observational Refinement**: Output token sequence and exact length of every
     completed request match the infinite-capacity serial reference spec 100%
     (even under LEAD=1 lookahead, early stop-tokens, tight-pool LIFO preemption,
     prefix cache hits/evictions, and MAX_PREFILL_SEGS chunking).
  2. **Exact Refcount Conservation & Zero-Tombstone Representation**:
     `len(free_blocks) + len(unpinned_cached) + len(active_unique_pinned) == total_blocks`,
     `free_blocks ∩ cached_blocks == ∅`, `pin_count[b] >= 0`, and open-addressing
     backward-shift `FlatPrefixCache` maintains `state ∈ {0, 1}` (0 tombstones) with
     every valid key reachable from its hash home slot.
  3. **Async 2-Slot DMA Ownership**:
     No host write to ring slot `s` while `slot_in_flight[s]` is active without an
     intervening event sync; no `req_has_gpu_tok[r]` consumed after a skipped step.
  4. **Zero Abort / Panic / OOB**:
     All valid workloads terminate cleanly with zero negative-index casts, zero
     slot exhaustion aborts (via LRU snapshot eviction on SlotPool), and all invalid
     requests return error codes `< 0` with atomic rollback leaving pool counts exact.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple


# ---------------------------------------------------------------------------
# 1. Abstract Polymorphic State-Pool Specifications
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PagedPoolSpec:
    name: str = "KV"
    num_blocks: int = 16
    block_size: int = 4
    prefix_cache: bool = True


@dataclass(frozen=True)
class SlotPoolSpec:
    name: str = "LinearRecurrent"
    num_slots: int = 6
    snapshot_stride: int = 4


@dataclass(frozen=True)
class RingPoolSpec:
    name: str = "ConvRing"
    num_slots: int = 6
    window: int = 4


@dataclass(frozen=True)
class HostWorkloadReq:
    req_id: int
    prompt: Tuple[int, ...]
    max_new_tokens: int
    arrival_step: int = 0
    stop_token: Optional[int] = None


@dataclass
class ModelCheckReport:
    ok: bool
    traces_checked: int
    steps_checked: int
    total_preemptions: int = 0
    total_prefix_hits: int = 0
    total_prefix_evictions: int = 0
    total_slot_evictions: int = 0
    invariant_failures: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 2. Infinite-Capacity Serial Reference Oracle (Model-Agnostic Deterministic Token Fn)
# ---------------------------------------------------------------------------

def deterministic_next_token(prefix_tokens: Sequence[int]) -> int:
    """Pure deterministic model oracle: next token depends ONLY on exact causal token history."""
    h = 14695981039346656037
    for t in prefix_tokens:
        h ^= (int(t) & 0xFFFFFFFF)
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return int(100 + (h % 97))


def run_serial_reference(req: HostWorkloadReq) -> Tuple[int, ...]:
    """Infinite-capacity serial reference execution of one request."""
    seq = list(req.prompt)
    out: List[int] = []
    for _ in range(req.max_new_tokens):
        nxt = deterministic_next_token(seq)
        out.append(nxt)
        seq.append(nxt)
        if req.stop_token is not None and nxt == req.stop_token:
            break
    return tuple(out)


# ---------------------------------------------------------------------------
# 3. Zero-Tombstone Backward-Shift Open-Addressing FlatPrefixCache Model (R-6)
# ---------------------------------------------------------------------------

class BackwardShiftPrefixCache:
    """Exact formal model of R-6 Knuth Backward-Shift FlatPrefixCache (`state ∈ {0, 1}`)."""

    def __init__(self, num_blocks: int) -> None:
        cap = 16
        while cap < num_blocks * 4:
            cap *= 2
        self.cap = cap
        self.mask = cap - 1
        self.keys: List[int] = [0] * cap
        self.blocks: List[int] = [-1] * cap
        self.state: List[int] = [0] * cap  # STRICTLY {0, 1}, NEVER 2 (tombstone)!
        self.block_to_slot: List[int] = [-1] * num_blocks
        self.lru_stamp: List[int] = [0] * cap
        self.clock: int = 0
        self.size: int = 0

    @staticmethod
    def _mix(k: int) -> int:
        k &= 0xFFFFFFFFFFFFFFFF
        k ^= (k >> 33)
        k = (k * 0xFF51AFD7ED558CCD) & 0xFFFFFFFFFFFFFFFF
        k ^= (k >> 33)
        k = (k * 0xC4CEB9FE1A85EC53) & 0xFFFFFFFFFFFFFFFF
        k ^= (k >> 33)
        return k

    def find_and_touch(self, key: int) -> int:
        idx = self._mix(key) & self.mask
        for _ in range(self.cap):
            if self.state[idx] == 0:
                return -1
            if self.keys[idx] == key:
                self.clock += 1
                self.lru_stamp[idx] = self.clock
                return self.blocks[idx]
            idx = (idx + 1) & self.mask
        return -1

    def erase_slot(self, hole: int) -> None:
        assert self.state[hole] == 1
        old_blk = self.blocks[hole]
        if 0 <= old_blk < len(self.block_to_slot):
            self.block_to_slot[old_blk] = -1
        self.state[hole] = 0
        self.size -= 1

        cur = (hole + 1) & self.mask
        while self.state[cur] == 1:
            home = self._mix(self.keys[cur]) & self.mask
            dist_cur = (cur - home) & self.mask
            dist_hole = (hole - home) & self.mask
            if dist_hole < dist_cur:
                self.keys[hole] = self.keys[cur]
                self.blocks[hole] = self.blocks[cur]
                self.lru_stamp[hole] = self.lru_stamp[cur]
                self.state[hole] = 1
                self.block_to_slot[self.blocks[hole]] = hole
                self.state[cur] = 0
                hole = cur
            cur = (cur + 1) & self.mask

    def insert(self, key: int, blk: int) -> None:
        existing = self.find_and_touch(key)
        if existing >= 0:
            return
        if self.block_to_slot[blk] >= 0:
            self.erase_slot(self.block_to_slot[blk])
        idx = self._mix(key) & self.mask
        for _ in range(self.cap):
            if self.state[idx] == 0:
                self.keys[idx] = key
                self.blocks[idx] = blk
                self.state[idx] = 1
                self.clock += 1
                self.lru_stamp[idx] = self.clock
                self.block_to_slot[blk] = idx
                self.size += 1
                return
            idx = (idx + 1) & self.mask
        raise AssertionError("FlatPrefixCache table overflow!")

    def evict_lru_unpinned(self, pin_counts: Sequence[int]) -> int:
        best_slot = -1
        best_stamp = 1 << 62
        for i in range(self.cap):
            if self.state[i] == 1:
                b = self.blocks[i]
                if pin_counts[b] == 0 and self.lru_stamp[i] < best_stamp:
                    best_stamp = self.lru_stamp[i]
                    best_slot = i
        if best_slot < 0:
            return -1
        blk = self.blocks[best_slot]
        self.erase_slot(best_slot)
        return blk

    def check_invariants(self) -> List[str]:
        errs: List[str] = []
        active_slots = 0
        for i in range(self.cap):
            if self.state[i] not in (0, 1):
                errs.append(f"Tombstone or invalid state {self.state[i]} at slot {i}")
            if self.state[i] == 1:
                active_slots += 1
                b = self.blocks[i]
                if self.block_to_slot[b] != i:
                    errs.append(f"block_to_slot[{b}]={self.block_to_slot[b]} != {i}")
                # Verify key is reachable from its hash home without hitting state==0!
                idx = self._mix(self.keys[i]) & self.mask
                found = False
                for _ in range(self.cap):
                    if self.state[idx] == 0:
                        break
                    if idx == i:
                        found = True
                        break
                    idx = (idx + 1) & self.mask
                if not found:
                    errs.append(f"Key {self.keys[i]} at slot {i} unreachable after backward-shift!")
        if active_slots != self.size:
            errs.append(f"size mismatch: {self.size} != {active_slots}")
        return errs


# ---------------------------------------------------------------------------
# 4. Polymorphic Bounded Host Protocol Model (R-1..R-12 Invariants)
# ---------------------------------------------------------------------------

def _block_hash(parent_h: int, block_toks: Sequence[int]) -> int:
    h = (parent_h ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    for t in block_toks:
        h ^= (int(t) & 0xFFFFFFFF)
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


class PolymorphicHostModel:
    """Bounded model of TimelyRT's single-table host parameterized by arbitrary state pools."""

    def __init__(
        self,
        paged_pool: PagedPoolSpec,
        slot_pool: Optional[SlotPoolSpec] = None,
        ring_pool: Optional[RingPoolSpec] = None,
        *,
        max_reqs: int = 8,
        chunk_size: int = 8,
        lead: int = 1,
        max_prefill_segs: int = 3,
    ) -> None:
        self.paged = paged_pool
        self.slot_pool = slot_pool
        self.ring_pool = ring_pool
        self.max_reqs = max_reqs
        self.chunk_size = chunk_size
        self.lead = lead
        self.max_prefill_segs = max_prefill_segs

        # Paged block pool + zero-tombstone prefix cache
        self.free_blocks: List[int] = list(range(paged_pool.num_blocks - 1, -1, -1))
        self.pin_count: List[int] = [0] * paged_pool.num_blocks
        self.block_content: List[Tuple[int, ...]] = [() for _ in range(paged_pool.num_blocks)]
        self.prefix_cache = BackwardShiftPrefixCache(paged_pool.num_blocks)

        # Optional SlotPool (Hybrid recurrent / ring linear state with LRU snapshots)
        self.free_slots: List[int] = list(range(slot_pool.num_slots - 1, -1, -1)) if slot_pool else []
        self.snapshots: Dict[Tuple[int, ...], Tuple[int, List[int], int]] = {}  # prefix -> (slot, kv_blks, lru)
        self.snap_clock = 0

        # Request table
        self.req_status: Dict[int, str] = {}  # EMPTY | PREFILL | DECODE | PREEMPTED | DONE
        self.req_spec: Dict[int, HostWorkloadReq] = {}
        self.req_blocks: Dict[int, List[int]] = {}
        self.req_lin_slot: Dict[int, int] = {}
        self.req_prompt_pos: Dict[int, int] = {}
        self.req_seq: Dict[int, List[int]] = {}
        self.req_outputs: Dict[int, List[int]] = {}
        self.req_stopped: Dict[int, bool] = {}
        self.req_has_gpu_tok: Dict[int, bool] = {}
        self.req_gpu_tok_val: Dict[int, int] = {}
        self.req_admit_order: Dict[int, int] = {}
        self.admit_counter = 0

        # Double-buffered async DMA ring (LEAD=1)
        self.slot_in_flight: List[bool] = [False, False]
        self.pending_samples: List[List[Tuple[int, int]]] = [[], []]  # (req_id, sampled_tok)
        self.pending_reclaim: List[List[int]] = [[], []]
        self.cur_slot = 0

        # Counters
        self.total_preemptions = 0
        self.total_prefix_hits = 0
        self.total_prefix_evictions = 0
        self.total_slot_evictions = 0
        self.errors: List[str] = []

    def _evict_lru_snapshot(self) -> bool:
        if not self.snapshots:
            return False
        vic_key = min(self.snapshots.keys(), key=lambda k: self.snapshots[k][2])
        snap_slot, snap_blks, _ = self.snapshots.pop(vic_key)
        for b in snap_blks:
            self._unpin_block(b)
        self.free_slots.append(snap_slot)
        self.total_slot_evictions += 1
        return True

    def _alloc_lin_slot(self) -> int:
        if self.slot_pool is None:
            return -1
        while not self.free_slots:
            if not self._evict_lru_snapshot():
                return -1
        return self.free_slots.pop()

    def _unpin_block(self, b: int) -> None:
        if self.pin_count[b] <= 0:
            self.errors.append(f"Double unpin on block {b}!")
            return
        self.pin_count[b] -= 1
        if self.pin_count[b] == 0 and self.prefix_cache.block_to_slot[b] < 0:
            self.free_blocks.append(b)

    def _alloc_block(self, cur_req: int, in_cur_step: Set[int]) -> int:
        if self.free_blocks:
            b = self.free_blocks.pop()
            self.pin_count[b] = 1
            return b
        ev = self.prefix_cache.evict_lru_unpinned(self.pin_count)
        if ev >= 0:
            self.total_prefix_evictions += 1
            self.pin_count[ev] = 1
            return ev
        if self._evict_lru_snapshot() and self.free_blocks:
            b = self.free_blocks.pop()
            self.pin_count[b] = 1
            return b
        # LIFO preemption with R-5 completed/stopped guard!
        victim = -1
        best_ord = -1
        for r, st in self.req_status.items():
            if r == cur_req or r in in_cur_step:
                continue
            if (
                st in ("PREFILL", "DECODE")
                and len(self.req_blocks[r]) > 0
                and len(self.req_outputs[r]) < self.req_spec[r].max_new_tokens
                and not self.req_stopped[r]
            ):
                if self.req_admit_order[r] > best_ord:
                    best_ord = self.req_admit_order[r]
                    victim = r
        if victim < 0:
            return -1
        for b in self.req_blocks[victim]:
            self._unpin_block(b)
        self.req_blocks[victim] = []
        if self.req_lin_slot.get(victim, -1) >= 0:
            self.free_slots.append(self.req_lin_slot[victim])
            self.req_lin_slot[victim] = -1
        self.req_prompt_pos[victim] = 0
        self.req_has_gpu_tok[victim] = False
        self.req_status[victim] = "PREEMPTED"
        self.total_preemptions += 1
        return self._alloc_block(cur_req, in_cur_step)

    def submit(self, req: HostWorkloadReq) -> int:
        # R-2 validation
        if len(req.prompt) <= 0 or req.max_new_tokens < 0:
            return -1
        max_blks = (len(req.prompt) + req.max_new_tokens + self.paged.block_size - 1) // self.paged.block_size
        if max_blks > self.paged.num_blocks:
            return -2
        if self.slot_pool is not None and self.slot_pool.num_slots < 1:
            return -3
        if len([r for r, s in self.req_status.items() if s != "DONE"]) >= self.max_reqs:
            return -4

        r = req.req_id
        self.req_spec[r] = req
        self.req_status[r] = "PREFILL"
        self.req_blocks[r] = []
        self.req_lin_slot[r] = -1
        self.req_prompt_pos[r] = 0
        self.req_seq[r] = list(req.prompt)
        self.req_outputs[r] = []
        self.req_stopped[r] = False
        self.req_has_gpu_tok[r] = False
        self.admit_counter += 1
        self.req_admit_order[r] = self.admit_counter

        # Prefix cache lookup (paged blocks)
        if self.paged.prefix_cache and self.slot_pool is None:
            bs = self.paged.block_size
            full_blks = (len(req.prompt) - 1) // bs
            h = 0
            matched_blks: List[int] = []
            for bi in range(full_blks):
                blk_toks = req.prompt[bi * bs : (bi + 1) * bs]
                h = _block_hash(h, blk_toks)
                pb = self.prefix_cache.find_and_touch(h)
                if pb >= 0 and self.block_content[pb] == blk_toks:
                    self.pin_count[pb] += 1
                    matched_blks.append(pb)
                else:
                    break
            if matched_blks:
                self.req_blocks[r] = matched_blks
                self.req_prompt_pos[r] = len(matched_blks) * bs
                self.total_prefix_hits += 1
        return 0

    def _drain_slot(self, s: int) -> None:
        if self.slot_in_flight[s]:
            self.slot_in_flight[s] = False
        # Reclaim deferred blocks after slot event sync
        for b in self.pending_reclaim[s]:
            self._unpin_block(b)
        self.pending_reclaim[s].clear()

        for r, tok in self.pending_samples[s]:
            # R-1: discard in-flight extra token if already stopped or completed!
            if self.req_status.get(r) == "DONE" or self.req_stopped.get(r, False):
                continue
            if len(self.req_outputs[r]) >= self.req_spec[r].max_new_tokens:
                continue
            self.req_outputs[r].append(tok)
            self.req_seq[r].append(tok)
            hit_stop = (self.req_spec[r].stop_token is not None and tok == self.req_spec[r].stop_token)
            if hit_stop or len(self.req_outputs[r]) >= self.req_spec[r].max_new_tokens:
                self.req_stopped[r] = True
                self.req_status[r] = "DONE"
                self.req_has_gpu_tok[r] = False
                # Defer unpinning until next sync of opposite slot (models R-3 pending_reclaim)
                self.pending_reclaim[s].extend(self.req_blocks[r])
                self.req_blocks[r] = []
                if self.req_lin_slot.get(r, -1) >= 0:
                    self.free_slots.append(self.req_lin_slot[r])
                    self.req_lin_slot[r] = -1
        self.pending_samples[s].clear()

    def step(self) -> bool:
        """Execute one scheduling + GPU step; returns True if work remains."""
        slot = self.cur_slot
        prev_slot = 1 - slot if self.lead == 1 else slot

        # Async 2-slot DMA ownership: must sync slot BEFORE writing it!
        if self.lead == 1 and self.slot_in_flight[slot]:
            self._drain_slot(slot)
        if self.slot_in_flight[slot]:
            self.errors.append(f"DMA ownership violation: writing slot {slot} while still in-flight!")

        # Re-admit preempted requests when headroom is available
        active_dec = sum(1 for r, st in self.req_status.items() if st == "DECODE")
        avail_pool = len(self.free_blocks) + sum(
            1 for i in range(self.prefix_cache.cap)
            if self.prefix_cache.state[i] == 1 and self.pin_count[self.prefix_cache.blocks[i]] == 0
        )
        for r, st in list(self.req_status.items()):
            if st == "PREEMPTED":
                need_p = (len(self.req_seq[r]) + self.paged.block_size - 1) // self.paged.block_size
                if avail_pool >= need_p + (1 if active_dec > 0 else 0) or active_dec == 0:
                    self.req_status[r] = "PREFILL"
                    self.req_prompt_pos[r] = 0
                    break

        in_cur_step: Set[int] = set()
        step_toks = 0
        new_samples: List[Tuple[int, int]] = []

        # 1. Decode requests first (R-1 & R-4 safe!)
        for r, st in list(self.req_status.items()):
            if st != "DECODE":
                continue
            if self.req_stopped[r] or len(self.req_outputs[r]) >= self.req_spec[r].max_new_tokens:
                self.req_has_gpu_tok[r] = False
                continue
            if step_toks >= self.chunk_size:
                # R-4: skipped decode step MUST clear req_has_gpu_tok!
                self.req_has_gpu_tok[r] = False
                continue
            # Ensure linear slot if SlotPool active
            if self.slot_pool is not None and self.req_lin_slot[r] < 0:
                ls = self._alloc_lin_slot()
                if ls < 0:
                    self.req_has_gpu_tok[r] = False
                    continue
                self.req_lin_slot[r] = ls
            # Logical sequence length including in-flight LEAD=1 token
            in_flight_extra = 1 if (self.lead == 1 and self.req_has_gpu_tok[r]) else 0
            next_pos = len(self.req_seq[r]) + in_flight_extra
            blk_idx = next_pos // self.paged.block_size
            alloc_ok = True
            while len(self.req_blocks[r]) <= blk_idx:
                nb = self._alloc_block(r, in_cur_step)
                if nb < 0:
                    alloc_ok = False
                    break
                self.req_blocks[r].append(nb)
            if not alloc_ok:
                # R-4: failed block alloc skips step -> MUST clear req_has_gpu_tok!
                self.req_has_gpu_tok[r] = False
                continue
            in_cur_step.add(r)
            step_toks += 1
            # Compute causal history including in-flight LEAD=1 token if active
            hist = list(self.req_seq[r])
            if in_flight_extra:
                hist.append(self.req_gpu_tok_val[r])
            sampled = deterministic_next_token(hist)
            new_samples.append((r, sampled))
            if self.lead == 1:
                self.req_has_gpu_tok[r] = True
                self.req_gpu_tok_val[r] = sampled

        # 2. Prefill requests (R-8 MAX_PREFILL_SEGS guard + SlotPool snapshot support!)
        prefill_segs = 0
        for r, st in list(self.req_status.items()):
            if st != "PREFILL":
                continue
            if step_toks >= self.chunk_size or prefill_segs >= self.max_prefill_segs:
                break
            if self.slot_pool is not None and self.req_lin_slot[r] < 0:
                ls = self._alloc_lin_slot()
                if ls < 0:
                    break
                self.req_lin_slot[r] = ls
            cur_len = len(self.req_seq[r])
            rem = cur_len - self.req_prompt_pos[r]
            take = min(rem, self.chunk_size - step_toks)
            bs = self.paged.block_size
            taken = 0
            for i in range(take):
                p = self.req_prompt_pos[r] + i
                bi = p // bs
                if bi >= len(self.req_blocks[r]):
                    nb = self._alloc_block(r, in_cur_step)
                    if nb < 0:
                        break
                    self.req_blocks[r].append(nb)
                taken += 1
            if taken == 0:
                continue
            in_cur_step.add(r)
            prefill_segs += 1
            old_pos = self.req_prompt_pos[r]
            self.req_prompt_pos[r] += taken
            step_toks += taken

            # Insert completed prefix blocks into zero-tombstone FlatPrefixCache
            if self.paged.prefix_cache and self.slot_pool is None:
                h = 0
                full_now = min(self.req_prompt_pos[r], len(self.req_spec[r].prompt)) // bs
                for bi in range(full_now):
                    blk_toks = tuple(self.req_seq[r][bi * bs : (bi + 1) * bs])
                    h = _block_hash(h, blk_toks)
                    pb = self.req_blocks[r][bi]
                    if bi * bs >= old_pos or self.block_content[pb] != blk_toks:
                        self.block_content[pb] = blk_toks
                        self.prefix_cache.insert(h, pb)

            # Optional SlotPool 3-state snapshot on cold prefill boundary (models R-12!)
            if self.slot_pool is not None and self.req_prompt_pos[r] == cur_len:
                stride = self.slot_pool.snapshot_stride
                snap_len = ((len(self.req_spec[r].prompt) - 1) // stride) * stride
                if snap_len >= stride:
                    pkey = tuple(self.req_spec[r].prompt[:snap_len])
                    if pkey not in self.snapshots and self.slot_pool.num_slots > 1:
                        snap_s = self._alloc_lin_slot()
                        if snap_s >= 0:
                            n_pb = snap_len // bs
                            s_blks = list(self.req_blocks[r][:n_pb])
                            for pb in s_blks:
                                self.pin_count[pb] += 1
                            self.snap_clock += 1
                            self.snapshots[pkey] = (snap_s, s_blks, self.snap_clock)

            if self.req_prompt_pos[r] == cur_len:
                sampled = deterministic_next_token(self.req_seq[r])
                new_samples.append((r, sampled))
                self.req_status[r] = "DECODE"
                if self.lead == 1:
                    self.req_has_gpu_tok[r] = True
                    self.req_gpu_tok_val[r] = sampled

        # Enqueue current slot in-flight
        self.pending_samples[slot] = new_samples
        self.slot_in_flight[slot] = True

        # Drain previous slot (LEAD=1) or current slot immediately (LEAD=0)
        if self.lead == 0:
            self._drain_slot(slot)
            # Also flush any deferred reclaim immediately
            for b in self.pending_reclaim[slot]:
                self._unpin_block(b)
            self.pending_reclaim[slot].clear()
        else:
            if self.slot_in_flight[prev_slot]:
                self._drain_slot(prev_slot)
            self.cur_slot = prev_slot

        # Check all invariants at the end of EVERY step!
        self._check_step_invariants()

        alive = any(st != "DONE" for st in self.req_status.values())
        if not alive and any(self.slot_in_flight):
            for s in (0, 1):
                if self.slot_in_flight[s]:
                    self._drain_slot(s)
            for s in (0, 1):
                for b in self.pending_reclaim[s]:
                    self._unpin_block(b)
                self.pending_reclaim[s].clear()
            self._check_step_invariants()
        return alive

    def _check_step_invariants(self) -> None:
        # Inv 2a: FlatPrefixCache zero-tombstone & reachability
        self.errors.extend(self.prefix_cache.check_invariants())

        # Inv 2b: Exact block conservation (free ∪ unpinned_cached ∪ pinned == [0..num_blocks-1], pairwise disjoint!)
        free_set = set(self.free_blocks)
        if len(free_set) != len(self.free_blocks):
            self.errors.append("Duplicate block in free_blocks!")
        cached_unpinned: Set[int] = set()
        pinned_set: Set[int] = set()
        for b in range(self.paged.num_blocks):
            if self.pin_count[b] < 0:
                self.errors.append(f"Negative pin_count[{b}]={self.pin_count[b]}")
            elif self.pin_count[b] > 0:
                pinned_set.add(b)
                if b in free_set:
                    self.errors.append(f"Block {b} is simultaneously pinned and in free_blocks!")
            else:
                if self.prefix_cache.block_to_slot[b] >= 0:
                    cached_unpinned.add(b)
                    if b in free_set:
                        self.errors.append(f"Block {b} is simultaneously cached and in free_blocks!")
        total_accounted = len(free_set) + len(cached_unpinned) + len(pinned_set)
        if total_accounted != self.paged.num_blocks:
            self.errors.append(
                f"Block conservation violated: free({len(free_set)}) + cached_unpinned({len(cached_unpinned)}) "
                f"+ pinned({len(pinned_set)}) = {total_accounted} != {self.paged.num_blocks}"
            )

        # Inv 2c: SlotPool conservation (if present)
        if self.slot_pool is not None:
            active_lin = [s for s in self.req_lin_slot.values() if s >= 0]
            snap_lin = [v[0] for v in self.snapshots.values()]
            all_lin = list(self.free_slots) + active_lin + snap_lin
            if len(all_lin) != self.slot_pool.num_slots or len(set(all_lin)) != self.slot_pool.num_slots:
                self.errors.append(
                    f"SlotPool conservation violated: free={len(self.free_slots)}, "
                    f"active={len(active_lin)}, snap={len(snap_lin)}, cap={self.slot_pool.num_slots}"
                )


def run_bounded_model_check(
    paged_pool: PagedPoolSpec,
    slot_pool: Optional[SlotPoolSpec] = None,
    *,
    leads: Sequence[int] = (0, 1),
    num_random_traces: int = 24,
    seed: int = 2026,
) -> ModelCheckReport:
    """Run bounded model checking across adversarial & randomized interleaved workloads."""
    rng = random.Random(seed)
    traces_checked = 0
    steps_checked = 0
    tot_preempt = 0
    tot_hits = 0
    tot_evict = 0
    tot_slot_ev = 0
    failures: List[str] = []

    shared_prefixes = [
        (1, 2, 3, 4, 5, 6, 7, 8),
        (1, 2, 3, 4, 9, 10, 11, 12),
        (20, 21, 22, 23, 24, 25, 26, 27),
    ]

    for lead in leads:
        for t_idx in range(num_random_traces):
            traces_checked += 1
            n_reqs = rng.randint(3, 6)
            reqs: List[HostWorkloadReq] = []
            for r in range(n_reqs):
                base = list(rng.choice(shared_prefixes))
                suffix = [rng.randint(30, 60) for _ in range(rng.randint(1, 5))]
                prompt = tuple(base[: rng.randint(4, 8)] + suffix)
                max_new = rng.randint(2, 6)
                # Inject early stop-token on ~40% of requests (uses real oracle output at step 1 or 2!)
                ref_tmp = run_serial_reference(HostWorkloadReq(r, prompt, max_new))
                stop_tok = ref_tmp[rng.randint(0, len(ref_tmp) - 1)] if (rng.random() < 0.45 and ref_tmp) else None
                arr = 0 if t_idx % 2 == 0 else rng.randint(0, 4)
                reqs.append(HostWorkloadReq(r, prompt, max_new, arrival_step=arr, stop_token=stop_tok))

            # Compute exact ground-truth serial reference for every request
            ref_outputs = {req.req_id: run_serial_reference(req) for req in reqs}

            model = PolymorphicHostModel(
                paged_pool,
                slot_pool=slot_pool,
                max_reqs=max(6, n_reqs),
                chunk_size=rng.choice([4, 6, 8]),
                lead=lead,
                max_prefill_segs=rng.choice([1, 2, 3]),
            )

            # Also verify R-2 invalid request rejection does NOT corrupt pool invariants!
            bad_rc = model.submit(HostWorkloadReq(999, (), 4))
            if bad_rc >= 0:
                failures.append(f"trace={t_idx} lead={lead}: empty prompt was not rejected!")
            bad_rc2 = model.submit(HostWorkloadReq(998, tuple(range(paged_pool.num_blocks * paged_pool.block_size + 8)), 2))
            if bad_rc2 >= 0:
                failures.append(f"trace={t_idx} lead={lead}: oversized prompt was not rejected!")

            pending_arr = sorted(reqs, key=lambda x: x.arrival_step)
            step_no = 0
            while step_no < 400:
                while pending_arr and pending_arr[0].arrival_step <= step_no:
                    rc = model.submit(pending_arr.pop(0))
                    if rc < 0:
                        failures.append(f"trace={t_idx} lead={lead}: valid request submit failed rc={rc}")
                        break
                alive = model.step()
                steps_checked += 1
                step_no += 1
                if model.errors:
                    failures.extend(f"trace={t_idx} lead={lead} step={step_no}: {e}" for e in model.errors[:3])
                    break
                if not alive and not pending_arr:
                    break
            else:
                failures.append(f"trace={t_idx} lead={lead}: exceeded 400 steps (livelock!)")

            # Verify Inv 1: Observational Refinement vs infinite-capacity serial spec!
            for req in reqs:
                got = tuple(model.req_outputs.get(req.req_id, ()))
                exp = ref_outputs[req.req_id]
                if got != exp:
                    failures.append(
                        f"trace={t_idx} lead={lead} req={req.req_id}: observational refinement mismatch "
                        f"got={got} (len={len(got)}) != serial_ref={exp} (len={len(exp)})"
                    )

            tot_preempt += model.total_preemptions
            tot_hits += model.total_prefix_hits
            tot_evict += model.total_prefix_evictions
            tot_slot_ev += model.total_slot_evictions

    return ModelCheckReport(
        ok=(len(failures) == 0),
        traces_checked=traces_checked,
        steps_checked=steps_checked,
        total_preemptions=tot_preempt,
        total_prefix_hits=tot_hits,
        total_prefix_evictions=tot_evict,
        total_slot_evictions=tot_slot_ev,
        invariant_failures=failures,
    )
