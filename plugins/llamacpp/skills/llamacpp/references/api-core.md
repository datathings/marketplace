# llama.cpp C API Reference - Core Functions

Part 1 of 6 | **Core** | [Model Info](api-model-info.md) | [Context](api-context.md) | [Inference](api-inference.md) | [Sampling](api-sampling.md) | [Advanced](api-advanced.md)

This is the core API reference covering initialization, parameters, and model loading. The complete API is split across 6 files for efficient targeted loading.

**Other API sections:**
- [api-model-info.md](api-model-info.md) - Model properties, architecture detection
- [api-context.md](api-context.md) - Context, memory (KV cache), state management
- [api-inference.md](api-inference.md) - Batch operations, inference, tokenization, chat templates
- [api-sampling.md](api-sampling.md) - All 25+ sampling strategies
- [api-advanced.md](api-advanced.md) - LoRA, performance, training, constants, structures

## Table of Contents

1. [Initialization & Backend](#initialization--backend)
2. [Parameter Helpers](#parameter-helpers)
3. [Model Loading & Management](#model-loading--management)
4. [Model Properties & Metadata](#model-properties--metadata)
5. [Context Management](#context-management)
6. [Memory (KV Cache) Management](#memory-kv-cache-management)
7. [State & Session Management](#state--session-management)
8. [Batch Operations](#batch-operations)
9. [Inference & Decoding](#inference--decoding)
10. [Vocabulary & Tokenization](#vocabulary--tokenization)
11. [Chat Templates](#chat-templates)
12. [Sampling](#sampling)
13. [LoRA Adapters](#lora-adapters)
14. [Performance & Utilities](#performance--utilities)
15. [Training](#training)

## Quick Reference

### Most Common Functions

**Model & Context:**
- `llama_backend_init()` - Initialize backend
- `llama_model_load_from_file()` - Load GGUF model
- `llama_init_from_model()` - Create inference context
- `llama_model_free()`, `llama_free()` - Cleanup

**Tokenization:**
- `llama_tokenize()` - Text -> tokens
- `llama_detokenize()` - Tokens -> text
- `llama_token_to_piece()` - Single token -> text

**Inference:**
- `llama_batch_ext_init()` + `llama_batch_ext_add_token()` + `llama_batch_ext_set_pos()` - Build a batch
- `llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)` - Process it (replaces deprecated `llama_decode()`, b13151)
- `llama_get_logits_ith()` - Get token probabilities
- `llama_get_embeddings_ith()` - Extract embeddings

**Sampling:**
- `llama_sampler_chain_init()` - Create sampler
- `llama_sampler_sample()` - Sample next token
- `llama_vocab_is_eog()` - Check for end-of-generation

**Memory Management:**
- `llama_memory_clear()` - Clear KV cache
- `llama_memory_seq_rm()` - Remove sequence
- `llama_memory_seq_cp()` - Copy sequence

See categories below for complete function listings.

---

## Initialization & Backend

### llama_backend_init
```c
void llama_backend_init(void);
```
Initialize the llama + ggml backend. Call once at the start of the program.

**Usage:**
```c
llama_backend_init();
```

### llama_backend_free
```c
void llama_backend_free(void);
```
Free backend resources. Call once at the end of the program. Currently only used for MPI.

### llama_numa_init
```c
void llama_numa_init(enum ggml_numa_strategy numa);
```
Optional: enable NUMA optimizations. The header marks it "TODO: deprecate and make part of `llama_backend_init()`" (b11284) — still active and not deprecated, but expect it to be folded into `llama_backend_init()` in the future.

**Parameters:**
- `numa`: NUMA strategy to use (from ggml)

### llama_attach_threadpool
```c
void llama_attach_threadpool(
    struct llama_context * ctx,
    ggml_threadpool_t threadpool,
    ggml_threadpool_t threadpool_batch);
```
Optional: Attach a custom threadpool. An auto threadpool is created in ggml if not passed explicitly.

**Parameters:**
- `ctx`: Context to attach threadpool to
- `threadpool`: Threadpool for single-token generation
- `threadpool_batch`: Threadpool for batch processing

### llama_detach_threadpool
```c
void llama_detach_threadpool(struct llama_context * ctx);
```
Detach threadpool from context.

### llama_version
```c
const char * llama_version(void);
```
Get the llama.cpp library version string (from the CMake-generated semantic version).

---

## Parameter Helpers

### llama_model_default_params
```c
struct llama_model_params llama_model_default_params(void);
```
Get default model parameters. Always use this to initialize `llama_model_params` before modifying specific fields.

**Usage:**
```c
struct llama_model_params params = llama_model_default_params();
params.n_gpu_layers = 32;  // Override specific fields
```

### llama_context_default_params
```c
struct llama_context_params llama_context_default_params(void);
```
Get default context parameters. Always use this to initialize `llama_context_params`.

**Usage:**
```c
struct llama_context_params params = llama_context_default_params();
params.n_ctx = 4096;
params.n_batch = 512;
```

### llama_sampler_chain_default_params
```c
struct llama_sampler_chain_params llama_sampler_chain_default_params(void);
```
Get default sampler chain parameters.

### llama_model_quantize_default_params
```c
struct llama_model_quantize_params llama_model_quantize_default_params(void);
```
Get default quantization parameters.

---

## Model Loading & Management

### llama_model_load_from_file
```c
struct llama_model * llama_model_load_from_file(
    const char * path_model,
    struct llama_model_params params);
```
Load a model from a file. If the file is split into multiple parts, the file name must follow this pattern: `<name>-%05d-of-%05d.gguf`. Returns NULL on failure.

**Parameters:**
- `path_model`: Path to the GGUF model file
- `params`: Model loading parameters (get from `llama_model_default_params()`)

**Usage:**
```c
struct llama_model_params params = llama_model_default_params();
params.n_gpu_layers = 32;
struct llama_model * model = llama_model_load_from_file("model.gguf", params);
if (!model) {
    // Handle error
}
```

### llama_model_load_from_file_ptr
```c
struct llama_model * llama_model_load_from_file_ptr(
    FILE * file,
    struct llama_model_params params);
```
Load a model from an open `FILE` pointer. Returns NULL on failure. The GGUF is read from the file's **current position**, so it can be embedded in a larger file (b11120+: the GGUF data section is aligned relative to the GGUF start, not the file). For mmap, the data section's absolute file offset must be aligned to the CPU tensor alignment (32 bytes).

**Parameters:**
- `file`: Open FILE pointer to the GGUF model
- `params`: Model loading parameters (get from `llama_model_default_params()`)

### llama_model_load_from_splits
```c
struct llama_model * llama_model_load_from_splits(
    const char ** paths,
    size_t n_paths,
    struct llama_model_params params);
```
Load a model from multiple split files (supports custom naming schemes). The paths must be in the correct order.

**Parameters:**
- `paths`: Array of paths to split files
- `n_paths`: Number of split files
- `params`: Model loading parameters

### llama_model_init_from_user
```c
typedef void (*llama_model_set_tensor_data_t)(struct ggml_tensor * tensor, void * userdata);

struct llama_model * llama_model_init_from_user(
    struct gguf_context * metadata,
    llama_model_set_tensor_data_t set_tensor_data,
    void * set_tensor_data_ud,
    struct llama_model_params params);
```
Create a new model from GGUF metadata and a callback function that sets tensor data. Tensors are created as `GGML_TYPE_F32` by default.

**Parameters:**
- `metadata`: GGUF context containing model metadata
- `set_tensor_data`: Callback to initialize tensor data
- `set_tensor_data_ud`: Userdata passed to the callback
- `params`: Model loading parameters

### llama_model_save_to_file
```c
void llama_model_save_to_file(
    const struct llama_model * model,
    const char * path_model);
```
Save a model to a file.

### llama_model_free
```c
void llama_model_free(struct llama_model * model);
```
Free a loaded model. Always call this when done with a model.

**Usage:**
```c
llama_model_free(model);
```

### Load Mode

```c
enum llama_load_mode {
    LLAMA_LOAD_MODE_AUTO       = -1, // auto-detect based on device capabilities
    LLAMA_LOAD_MODE_NONE       =  0, // no special loading mode
    LLAMA_LOAD_MODE_MMAP       =  1, // memory map the model
    LLAMA_LOAD_MODE_MLOCK      =  2, // force system to keep model in RAM rather than swapping or compressing
    LLAMA_LOAD_MODE_MMAP_MLOCK =  3, // mmap + force system to keep model in RAM rather than swapping or compressing
    LLAMA_LOAD_MODE_DIRECT_IO  =  4, // use direct I/O if available
};
```
Controls how the model file is loaded into memory. Set via `llama_model_params.load_mode` (replaces the removed `use_mmap`, `use_direct_io`, and `use_mlock` boolean fields). `LLAMA_LOAD_MODE_AUTO` (the default) picks a mode based on device capabilities — e.g. it avoids mmap on iGPUs, where mmap'd weights can hurt performance.

### llama_load_mode_name
```c
const char * llama_load_mode_name(enum llama_load_mode load_mode);
```
Get the human-readable name of a load mode.

### llama_load_mode_from_str
```c
enum llama_load_mode llama_load_mode_from_str(const char * str);
```
Parse a load mode from its string name.

**Usage:**
```c
struct llama_model_params params = llama_model_default_params();
params.load_mode = LLAMA_LOAD_MODE_MMAP;
struct llama_model * model = llama_model_load_from_file("model.gguf", params);
```

### Lazy Tensor Reading

```c
enum llama_lazy_mode {
    LLAMA_LAZY_MODE_OFF  = 0, // always read the whole tensor up front
    LLAMA_LAZY_MODE_AUTO = 1, // lazy only for marked tensors larger than 4 GiB (requires mmap)
    LLAMA_LAZY_MODE_ON   = 2, // read the rows of tensors marked by the arch on demand (requires mmap)
};
```
Added in b10665 (as `llama_tensor_read_lazy`); renamed to `llama_lazy_mode` in b10868. Set via `llama_model_params.lazy_mode`. When enabled, rows of tensors the architecture marks as lazily readable are faulted in on demand instead of being read in full at load time — this cuts resident memory and load latency for models with very large sparsely-used tensors (e.g. huge token-embedding matrices). `AUTO` and `ON` both **require an mmap-based load mode**; with a non-mmap `load_mode` the setting has no effect.

**Usage:**
```c
struct llama_model_params params = llama_model_default_params();
params.load_mode = LLAMA_LOAD_MODE_MMAP;
params.lazy_mode = LLAMA_LAZY_MODE_AUTO;  // lazy for marked tensors > 4 GiB
struct llama_model * model = llama_model_load_from_file("model.gguf", params);
```

### llama_model_quantize
```c
uint32_t llama_model_quantize(
    const char * fname_inp,
    const char * fname_out,
    const llama_model_quantize_params * params);
```
Quantize a model. Returns 0 on success.

**Parameters:**
- `fname_inp`: Input model file path
- `fname_out`: Output model file path
- `params`: Quantization parameters

### Quantization Structures

```c
struct llama_model_tensor_override {
    const char * pattern;
    enum ggml_type type;
};

struct llama_model_imatrix_data {
    const char * name;
    const float * data;
    size_t size;
};

typedef struct llama_model_quantize_params {
    int32_t nthread;                                            // number of threads (<=0 = auto)
    enum llama_ftype ftype;                                     // quantize to this llama_ftype
    enum ggml_type output_tensor_type;                          // output tensor type
    enum ggml_type token_embedding_type;                        // token embeddings tensor type
    bool allow_requantize;                                      // allow quantizing non-f32/f16 tensors
    bool quantize_output_tensor;                                // quantize output.weight
    bool only_copy;                                             // only copy tensors
    bool pure;                                                  // quantize all tensors to the default type
    bool keep_split;                                            // quantize to the same number of shards
    bool dry_run;                                               // calculate final size without quantizing
    const struct llama_model_imatrix_data * imatrix;            // importance matrix data
    const struct llama_model_kv_override * kv_overrides;        // kv overrides
    const struct llama_model_tensor_override * tt_overrides;    // tensor type overrides
    const int32_t * prune_layers;                               // layer indices to prune
    size_t max_buf_size;                                        // max bytes of tensor rows kept in memory at once, 0 = default (8 GiB)
    // --- b13151+: automatic per-tensor type selection to hit a size target ---
    const struct llama_model_imatrix_data * activations;        // activations data (from imatrix)
    const struct llama_model_imatrix_data * statistics;         // statistics data (from imatrix)
    const char * const * stats_schema;                          // statistics schema names
    float target_bpw;                                           // target bits per weight (default -1 = off)
    int64_t target_size;                                        // target file size in bytes (default -1 = off)
    const char * state_file;                                    // bpw search state/checkpoint file (resumable)
    const enum ggml_type * target_exclude;                      // GGML types excluded from the search
    ggml_abort_callback abort_callback;                         // return true to abort quantization
    void * abort_callback_data;                                 // user data for abort_callback
} llama_model_quantize_params;
```

**Note:** The quantization params struct uses properly typed pointers instead of `void *`. The `tensor_types` field was renamed to `tt_overrides`.

**`max_buf_size` (b10665+):** caps how many bytes of tensor rows the quantizer keeps resident at once. `0` selects the default of 8 GiB. Lower it to quantize very large models on memory-constrained machines; the quantizer then streams rows in smaller chunks.

**Target-size quantization (b13151+):** set `target_bpw` (bits per weight) or `target_size` (output bytes) and the quantizer picks per-tensor quant types that reach the target at lowest estimated error (uses `imatrix`/`activations`/`statistics` when provided). Both default to `-1` (disabled). `state_file` persists search progress so an interrupted run can resume; `target_exclude` lists `ggml_type`s the search must not pick; `abort_callback` lets you cancel. Always start from `llama_model_quantize_default_params()` — the struct grew 9 fields.

### Enum Values

```c
// New quantization types
LLAMA_FTYPE_MOSTLY_MXFP4_MOE = 38  // MXFP4 MOE quantization (except 1d tensors)
LLAMA_FTYPE_MOSTLY_NVFP4     = 39  // NVFP4 quantization (except 1d tensors)
LLAMA_FTYPE_MOSTLY_Q1_0      = 40  // Q1_0 quantization (except 1d tensors)
LLAMA_FTYPE_MOSTLY_Q2_0      = 41  // Q2_0 quantization (except 1d tensors), CPU backend
LLAMA_FTYPE_MOSTLY_F8_E4M3   = 42  // OCP FP8 E4M3 (except 1d tensors) (b13151+)

// New split mode
LLAMA_SPLIT_MODE_TENSOR = 3    // Backend-agnostic tensor parallelism

// Context type (b9246+) - selects inference mode
enum llama_context_type {
    LLAMA_CONTEXT_TYPE_DEFAULT = 0,   // standard inference
    LLAMA_CONTEXT_TYPE_MTP     = 1,   // Multi-Token Prediction (speculative decoding, EXPERIMENTAL)
};
```

---
