# llama.cpp C API Reference - Advanced Features

Part 6 of 6 | [Core](api-core.md) | [Model Info](api-model-info.md) | [Context](api-context.md) | [Inference](api-inference.md) | [Sampling](api-sampling.md) | **Advanced**

This file covers:
- LoRA Adapters - Load and apply LoRA adapters, control vectors
- Performance & Utilities - Performance measurement, logging, system info
- Training - Fine-tuning and training functions
- Important Constants - Key constants and enums
- Key Data Structures - Core struct definitions
- C++ RAII Wrappers - `llama-cpp.h` smart-pointer typedefs

For complete API navigation, see [api-core.md](api-core.md).

---

## LoRA Adapters

### llama_adapter_lora_init
```c
struct llama_adapter_lora * llama_adapter_lora_init(
    struct llama_model * model,
    const char * path_lora);
```
Load a LoRA adapter from file. The adapter is valid as long as the associated model is not freed. Can be loaded before or after context creation.

### llama_adapter_lora_init_from_file_ptr
```c
struct llama_adapter_lora * llama_adapter_lora_init_from_file_ptr(
    struct llama_model * model,
    FILE * file);
```
**New in b11120.** Load a LoRA adapter from an open `FILE` pointer, reading from its current position (so the adapter GGUF can be embedded in a larger file). Same lifetime rules as `llama_adapter_lora_init`. Returns NULL on failure.

### llama_adapter_lora_free
```c
void llama_adapter_lora_free(struct llama_adapter_lora * adapter);
```
Manually free a LoRA adapter. Loaded adapters that are not manually freed will be freed when the associated model is deleted.

### llama_adapter_meta_val_str
```c
int32_t llama_adapter_meta_val_str(
    const struct llama_adapter_lora * adapter,
    const char * key,
    char * buf,
    size_t buf_size);
```
Get adapter metadata value as a string by key.

### llama_adapter_meta_count
```c
int32_t llama_adapter_meta_count(const struct llama_adapter_lora * adapter);
```
Get the number of metadata key/value pairs.

### llama_adapter_meta_key_by_index
```c
int32_t llama_adapter_meta_key_by_index(
    const struct llama_adapter_lora * adapter,
    int32_t i,
    char * buf,
    size_t buf_size);
```
Get metadata key name by index.

### llama_adapter_meta_val_str_by_index
```c
int32_t llama_adapter_meta_val_str_by_index(
    const struct llama_adapter_lora * adapter,
    int32_t i,
    char * buf,
    size_t buf_size);
```
Get metadata value as a string by index.

### llama_adapter_get_alora_n_invocation_tokens
```c
uint64_t llama_adapter_get_alora_n_invocation_tokens(
    const struct llama_adapter_lora * adapter);
```
Get the number of invocation tokens if this is an A-LoRA adapter.

### llama_adapter_get_alora_invocation_tokens
```c
const llama_token * llama_adapter_get_alora_invocation_tokens(
    const struct llama_adapter_lora * adapter);
```
Get the invocation tokens if this is an A-LoRA adapter.

### llama_set_adapters_lora
```c
int32_t llama_set_adapters_lora(
    struct llama_context * ctx,
    struct llama_adapter_lora ** adapters,
    size_t n_adapters,
    float * scales);
```
Set multiple LoRA adapters to the context with individual scaling factors. Replaces any currently active adapters.

**Parameters:**
- `ctx`: Context
- `adapters`: Array of LoRA adapter pointers
- `n_adapters`: Number of adapters in the array
- `scales`: Array of scaling factors (one per adapter)

**Returns:** 0 on success, non-zero on failure

**Note:** Pass `n_adapters = 0` to clear all adapters from the context.

### llama_set_adapter_cvec
```c
int32_t llama_set_adapter_cvec(
    struct llama_context * ctx,
    const float * data,
    size_t len,
    int32_t n_embd,
    int32_t il_start,
    int32_t il_end);
```
Apply a loaded control vector to the context. If `data` is NULL, clear the currently loaded vector.

**Parameters:**
- `ctx`: Context
- `data`: Control vector data (n_embd x n_layers buffer starting from layer 1), or NULL to clear
- `len`: Length of data
- `n_embd`: Size of a single layer's control
- `il_start`: Start layer (inclusive)
- `il_end`: End layer (inclusive)

**Returns:** 0 on success, non-zero on failure

---

## Performance & Utilities

### System Information

```c
const char * llama_print_system_info(void);
```
Get system information as a string.

```c
int64_t llama_time_us(void);
```
Get current time in microseconds.

```c
size_t llama_max_devices(void);
```
Get the maximum number of devices.

```c
size_t llama_max_parallel_sequences(void);
```
Get the maximum number of parallel sequences.

```c
size_t llama_max_tensor_buft_overrides(void);
```
Get the maximum number of tensor buffer type overrides.

```c
bool llama_supports_mmap(void);
```
Check if mmap is supported.

```c
bool llama_supports_mlock(void);
```
Check if mlock is supported.

```c
bool llama_supports_gpu_offload(void);
```
Check if GPU offload is supported.

```c
bool llama_supports_rpc(void);
```
Check if RPC is supported.

### Performance Measurement

```c
struct llama_perf_context_data llama_perf_context(
    const struct llama_context * ctx);
```
Get performance data for the context.

```c
void llama_perf_context_print(const struct llama_context * ctx);
```
Print performance statistics for the context.

```c
void llama_perf_context_reset(struct llama_context * ctx);
```
Reset performance counters for the context.

```c
struct llama_perf_sampler_data llama_perf_sampler(
    const struct llama_sampler * chain);
```
Get performance data for the sampler chain. **Note:** Only works with samplers constructed via `llama_sampler_chain_init()`.

```c
void llama_perf_sampler_print(const struct llama_sampler * chain);
```
Print performance statistics for the sampler.

```c
void llama_perf_sampler_reset(struct llama_sampler * chain);
```
Reset performance counters for the sampler.

### Performance Data Structs

```c
struct llama_perf_context_data {
    double t_start_ms;    // absolute start time
    double t_load_ms;     // time needed for loading the model
    double t_p_eval_ms;   // time needed for processing the prompt
    double t_eval_ms;     // time needed for generating tokens
    int32_t n_p_eval;     // number of prompt tokens
    int32_t n_eval;       // number of generated tokens
    int32_t n_reused;     // number of times a ggml compute graph had been reused
    int32_t n_reallocs_same; // graph reallocations during inference with an unchanged graph size (b11895+)
    int32_t n_reallocs_diff; // graph reallocations during inference with a changed graph size (b11895+)
};

struct llama_perf_sampler_data {
    double t_sample_ms;   // time needed for sampling in ms
    int32_t n_sample;     // number of sampled tokens
};
```

### Logging

```c
void llama_log_get(ggml_log_callback * log_callback, void ** user_data);
```
Get the current log callback and user data.

```c
void llama_log_set(ggml_log_callback log_callback, void * user_data);
```
Set callback for all future logging events. If NULL, everything is output on stderr. **Note:** Logger state is global, so these functions are NOT thread-safe.

### Model Split Utilities

```c
int32_t llama_split_path(
    char * split_path,
    size_t maxlen,
    const char * path_prefix,
    int32_t split_no,
    int32_t split_count);
```
Build a split GGUF file path for a chunk.

**Example:**
```c
char split_path[256];
llama_split_path(split_path, 256, "/models/ggml-model-q4_0", 2, 4);
// Result: "/models/ggml-model-q4_0-00002-of-00004.gguf"
```

```c
int32_t llama_split_prefix(
    char * split_prefix,
    size_t maxlen,
    const char * split_path,
    int32_t split_no,
    int32_t split_count);
```
Extract the path prefix from a split path if and only if split_no and split_count match.

### Flash Attention

```c
const char * llama_flash_attn_type_name(enum llama_flash_attn_type flash_attn_type);
```
Get the name of a flash attention type.

---

## Training

### llama_opt_param_filter_all
```c
bool llama_opt_param_filter_all(
    const struct ggml_tensor * tensor,
    void * userdata);
```
Parameter filter that always returns true (all tensors contain trainable parameters).

### llama_opt_init
```c
void llama_opt_init(
    struct llama_context * lctx,
    struct llama_model * model,
    struct llama_opt_params lopt_params);
```
Initialize optimization/training for a model.

**Parameters:**
- `lctx`: Context
- `model`: Model to train
- `lopt_params`: Optimization parameters

### llama_opt_epoch
```c
void llama_opt_epoch(
    struct llama_context * lctx,
    ggml_opt_dataset_t dataset,
    ggml_opt_result_t result_train,
    ggml_opt_result_t result_eval,
    int64_t idata_split,
    ggml_opt_epoch_callback callback_train,
    ggml_opt_epoch_callback callback_eval);
```
Run a training epoch.

**Parameters:**
- `lctx`: Context
- `dataset`: Training dataset
- `result_train`: Training results
- `result_eval`: Evaluation results
- `idata_split`: Data split index
- `callback_train`: Training callback
- `callback_eval`: Evaluation callback

---

## Important Constants

```c
#define LLAMA_DEFAULT_SEED 0xFFFFFFFF
#define LLAMA_TOKEN_NULL -1

#define LLAMA_FILE_MAGIC_GGLA 0x67676c61u // 'ggla'
#define LLAMA_FILE_MAGIC_GGSN 0x6767736eu // 'ggsn'
#define LLAMA_FILE_MAGIC_GGSQ 0x67677371u // 'ggsq'

#define LLAMA_SESSION_MAGIC   LLAMA_FILE_MAGIC_GGSN
#define LLAMA_SESSION_VERSION 11

#define LLAMA_STATE_SEQ_MAGIC   LLAMA_FILE_MAGIC_GGSQ
#define LLAMA_STATE_SEQ_VERSION 4

// State sequence flags
#define LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY 1  // work only with partial states (SWA KV cache or recurrent cache)
```

**Breaking change (b11526):** `LLAMA_SESSION_VERSION` bumped 10 → 11 and `LLAMA_STATE_SEQ_VERSION` 3 → 4 — the KV-cache state now saves exact rotation metadata so restoring a mismatched KV cache rotation works. Files from earlier builds are rejected on load; regenerate them.

**Earlier breaking change (b10665):** `LLAMA_SESSION_VERSION` was bumped 9 → 10 and `LLAMA_STATE_SEQ_VERSION` 2 → 3 (recurrent-state rollback support in `ggml_ssm_scan` changed the serialized layout). Session and sequence-state files written by earlier builds are rejected on load — `llama_state_load_file()` / `llama_state_seq_load_file()` will fail on them. Regenerate any cached prompt/session files after upgrading.

## Key Data Structures

### llama_batch_ext (opaque)
Input for `llama_process()`. Built with `llama_batch_ext_init(ctx)` + `_add_token()`/`_add_embd()` + `_set_pos()` + `_set_output_logits()` — see [api-inference.md](api-inference.md#batch-operations). The public `struct llama_batch` (fields `n_tokens`/`token`/`embd`/`pos`/`n_seq_id`/`seq_id`/`logits`) is **[DEPRECATED] since b13151**, together with every function that takes or returns it.

### llama_model_params
Model loading parameters (get defaults via `llama_model_default_params()`):
- `devices`: NULL-terminated list of devices for offloading
- `n_gpu_layers`: Number of layers to store in VRAM (-1 = all layers)
- `split_mode`: How to split the model across GPUs
- `load_mode`: How to load the model (`enum llama_load_mode`: `LLAMA_LOAD_MODE_AUTO`/`NONE`/`MMAP`/`MLOCK`/`MMAP_MLOCK`/`DIRECT_IO`; replaces the removed `use_mmap`/`use_direct_io`/`use_mlock` booleans — see [api-core.md](api-core.md#load-mode)). Default: `LLAMA_LOAD_MODE_AUTO` (auto-detects based on device capabilities, e.g. avoids mmap on iGPUs).
- `lazy_mode`: On-demand reading of rows for tensors marked by the arch (`enum llama_lazy_mode`: `LLAMA_LAZY_MODE_OFF`/`AUTO`/`ON`; requires an mmap load mode — see [api-core.md](api-core.md#lazy-tensor-reading)) (b10665+, renamed from `tensor_read_lazy`/`llama_tensor_read_lazy` in b10868)
- `vocab_only`: Only load vocabulary, no weights
- `check_tensors`: Validate model tensor data
- `use_extra_bufts`: Use extra buffer types (for weight repacking)
- `no_host`: Bypass host buffer allowing extra buffers to be used
- `no_alloc`: Only load metadata and simulate memory allocations
- `load_mtp`: Whether to load MTP layers

### llama_context_params
Context parameters (get defaults via `llama_context_default_params()`):
- `n_ctx`: Text context size (0 = from model)
- `n_batch`: Logical maximum batch size
- `n_ubatch`: Physical maximum batch size
- `n_seq_max`: Max number of sequences
- `n_outputs_max`: Max outputs in a ubatch (0 = n_batch); cap to save output VRAM (b9704+)
- `n_outputs_max_per_seq`: Max outputs per sequence (0 = `n_outputs_max`); relevant to backend (multi-output) sampling (b10416+)
- `n_threads`: Threads for generation
- `n_threads_batch`: Threads for batch processing
- `embeddings`: Extract embeddings (together with logits, except when the pooling type is not NONE — pooled-embedding contexts skip the LM head as of b11895)
- `offload_kqv`: Offload the KQV ops (including the KV cache) to GPU
- `no_perf`: Whether to measure performance timings
- `rope_scaling_type`: RoPE scaling type
- `pooling_type`: Pooling type
- `attention_type`: Attention type
- `flash_attn_type`: Flash attention configuration
- `op_offload`: Offload host tensor operations to device
- `moe_cache_size`: [EXPERIMENTAL] Device cache (bytes) for MoE experts kept in host memory, 0 = disabled (b11526+)
- `moe_cache_cpu_share`: [EXPERIMENTAL] Share of MoE-cache misses computed on CPU instead of uploaded, 0 = all uploaded (b13151+)
- `swa_full`: Use full-size SWA cache
- `kv_unified`: Use a unified buffer across input sequences
- `samplers`: [EXPERIMENTAL] Backend sampler chain configuration
- `n_samplers`: Number of backend sampler configurations
- `ctx_other`: [EXPERIMENTAL] Source/target/parent context for sharing results or `llama_memory` between two contexts (e.g. MTP) (b9704+); read back with `llama_get_ctx_other()` (b13151+)
- (`defrag_thold` was removed in b13151)

### llama_token_data / llama_token_data_array
Used for sampling:
- `llama_token_data`: Contains token ID, logit, and probability
- `llama_token_data_array`: Array of token data with selection index and sorted flag

## C++ RAII Wrappers (llama-cpp.h)

C++-only header with `std::unique_ptr` typedefs whose deleters call the matching free function:

```cpp
#include "llama-cpp.h"

typedef std::unique_ptr<llama_model, llama_model_deleter> llama_model_ptr;                  // llama_model_free
typedef std::unique_ptr<llama_context, llama_context_deleter> llama_context_ptr;            // llama_free
typedef std::unique_ptr<llama_sampler, llama_sampler_deleter> llama_sampler_ptr;            // llama_sampler_free
typedef std::unique_ptr<llama_adapter_lora, llama_adapter_lora_deleter> llama_adapter_lora_ptr; // llama_adapter_lora_free
typedef std::unique_ptr<llama_batch_ext, llama_batch_ext_deleter> llama_batch_ext_ptr;      // llama_batch_ext_free (b11284+)
```

**Usage:** `llama_batch_ext_ptr batch(llama_batch_ext_init(ctx)); llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());` — declare the context pointer before objects that depend on it so destruction order is correct.
