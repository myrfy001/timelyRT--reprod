#ifndef TIMELY_FFI_H
#define TIMELY_FFI_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TimelyEngineHandle TimelyEngineHandle;

typedef struct TimelyStepMetrics {
    double cpu_prep_us;
    double gpu_step_us;
    double gpu_bubble_us;
    int32_t active_tokens;
    int32_t active_reqs;
    int32_t used_nb;
    int32_t h2d_copies;
    int32_t preemptions_delta;
    int32_t prefix_evictions_delta;
    uint64_t step_heap_allocs;
} TimelyStepMetrics;

typedef struct TimelyMemStats {
    uint64_t total_hbm_bytes;
    uint64_t weights_bytes;
    uint64_t working_mem_bytes;
    uint64_t kv_pool_bytes;
    int32_t kv_capacity_tokens;
    int32_t num_kv_blocks;
    /* Real physical HBM deltas measured via hipMemGetInfo (Table 3) */
    uint64_t phys_weights_bytes;
    uint64_t phys_working_mem_bytes;
    uint64_t phys_kv_pool_bytes;
    int32_t total_preemptions;
    int32_t total_prefix_evictions;
} TimelyMemStats;

TimelyEngineHandle* timely_engine_create(
    const char* model_dir,
    int32_t device_id,
    int32_t max_reqs,
    int32_t max_seq_len,
    int32_t chunk_size,
    int32_t lead_steps,
    int32_t use_hip_graph,
    double hbm_cap_gb
);

void timely_engine_destroy(TimelyEngineHandle* eng);

int32_t timely_engine_get_mem_stats(TimelyEngineHandle* eng, TimelyMemStats* out);

/* Clear all unpinned prefix-cache entries (for strict Cold-Start vs Prefix-Warm benchmarks) */
void timely_engine_clear_prefix_cache(TimelyEngineHandle* eng);

/* Configure optional per-step stop-token / multi-token stop sequence (pass stop_len=0 to disable) */
void timely_engine_set_stop_seq(
    TimelyEngineHandle* eng,
    int32_t eos_token_id,
    const int32_t* stop_seq_ids,
    int32_t stop_seq_len
);

/* Configure true zero-alloc UTF-8 substring stop-string checker (Audit #2, Fig. 13d).
 * Loads pre-decoded token_id -> UTF-8 bytes table ONCE outside steady-state stepping. */
void timely_engine_set_stop_utf8(
    TimelyEngineHandle* eng,
    int32_t eos_token_id,
    int32_t vocab_size,
    const uint8_t* vocab_bytes,
    const int32_t* vocab_offsets, /* length vocab_size + 1 */
    const uint8_t* stop_utf8,
    int32_t stop_utf8_len
);

/* Return cumulative heap allocations observed inside steady-state timely_engine_step */
uint64_t timely_engine_get_step_alloc_count(TimelyEngineHandle* eng);

/* Return exact attribution of steady-state operator new calls (TimelyRT host vs DTK libamdhip64 vs DTK libhipblaslt) */
void timely_engine_get_alloc_breakdown(
    TimelyEngineHandle* eng,
    uint64_t* out_total,
    uint64_t* out_host_sched,
    uint64_t* out_vendor_hip,
    uint64_t* out_vendor_blas,
    uint64_t* out_lt_calls,
    uint64_t* out_fallback_calls
);

/* Submit a single request prompt; returns internal slot_id or -1 if queue full */
int32_t timely_engine_submit(
    TimelyEngineHandle* eng,
    const int32_t* prompt_ids,
    int32_t prompt_len,
    int32_t max_new_tokens
);

/* Run one steady-state continuous-batching step (strictly zero dynamic allocations!).
 * Returns number of newly emitted tokens written into (out_req_ids, out_tok_ids). */
int32_t timely_engine_step(
    TimelyEngineHandle* eng,
    int32_t* out_req_ids,
    int32_t* out_tok_ids,
    int32_t max_out,
    TimelyStepMetrics* metrics
);

/* Fine-grained GPU step executor for independent Rust / Python Host runtimes (Section 5.4 / 7.5).
 * Host runtime (Rust/Python) owns request table, KV block allocator, prefix cache, LRU eviction,
 * LIFO preemption, stop-string checking, and LEAD=0/1 ring rotation; this call ONLY uploads the
 * host-packed metadata and launches the compiled GPU forward pass. */
int32_t timely_gpu_exec_step(
    TimelyEngineHandle* eng,
    int32_t slot,
    int32_t prev_slot,
    const int32_t* tok_ids,
    const int32_t* positions,
    const int32_t* slot_mapping,
    const int32_t* token_req_idx,
    const uint8_t* token_use_prev,
    int32_t num_tokens,
    const int32_t* sample_rows,
    const int32_t* sample_reqs,
    int32_t num_samples,
    int32_t all_decode,
    const int32_t* block_tables,
    int32_t block_tables_dirty,
    int32_t* out_sampled_compact, /* receives prev_slot tokens when lead>=1, or slot tokens when lead==0 */
    int32_t prev_num_samples,
    int32_t drain_only,
    double* out_gpu_step_us,
    double* out_gpu_bubble_us
);

/* Convenience greedy generation for single or batched prompts */
int32_t timely_engine_generate_batch(
    TimelyEngineHandle* eng,
    const int32_t* flat_prompts,
    const int32_t* prompt_offsets,
    int32_t num_reqs,
    int32_t max_new_tokens,
    int32_t* out_tokens, /* [num_reqs * max_new_tokens] */
    double* out_ttft_ms,
    double* out_tpot_ms,
    double* out_total_ms,
    double* out_avg_cpu_prep_us,
    double* out_avg_gpu_bubble_us
);

#ifdef __cplusplus
}
#endif

#endif /* TIMELY_FFI_H */
