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
} TimelyStepMetrics;

typedef struct TimelyMemStats {
    uint64_t total_hbm_bytes;
    uint64_t weights_bytes;
    uint64_t working_mem_bytes;
    uint64_t kv_pool_bytes;
    int32_t kv_capacity_tokens;
    int32_t num_kv_blocks;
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

/* Submit a single request prompt; returns internal slot_id or -1 if queue full */
int32_t timely_engine_submit(
    TimelyEngineHandle* eng,
    const int32_t* prompt_ids,
    int32_t prompt_len,
    int32_t max_new_tokens
);

/* Run one steady-state continuous-batching step (zero dynamic allocations!).
 * Returns number of newly emitted tokens written into (out_req_ids, out_tok_ids). */
int32_t timely_engine_step(
    TimelyEngineHandle* eng,
    int32_t* out_req_ids,
    int32_t* out_tok_ids,
    int32_t max_out,
    TimelyStepMetrics* metrics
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
