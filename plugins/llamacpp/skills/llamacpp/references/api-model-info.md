# llama.cpp C API Reference - Model Properties

Part 2 of 6 | [Core](api-core.md) | **Model Info** | [Context](api-context.md) | [Inference](api-inference.md) | [Sampling](api-sampling.md) | [Advanced](api-advanced.md)

This file covers:
- Model Properties & Metadata - Query model architecture and metadata

For complete API navigation, see [api-core.md](api-core.md).

---

## Model Properties & Metadata

### llama_model_get_vocab
```c
const struct llama_vocab * llama_model_get_vocab(const struct llama_model * model);
```
Get the model's vocabulary.

### llama_model_rope_type
```c
enum llama_rope_type llama_model_rope_type(const struct llama_model * model);
```
Get the model's RoPE type.

### llama_model_n_ctx_train
```c
int32_t llama_model_n_ctx_train(const struct llama_model * model);
```
Get the context size the model was trained with.

### llama_model_n_embd
```c
int32_t llama_model_n_embd(const struct llama_model * model);
```
Get the embedding dimension.

### llama_model_n_embd_inp
```c
int32_t llama_model_n_embd_inp(const struct llama_model * model);
```
Get the input embedding dimension.

### llama_model_n_embd_out
```c
int32_t llama_model_n_embd_out(const struct llama_model * model);
```
Get the output embedding dimension.

### llama_model_n_layer
```c
int32_t llama_model_n_layer(const struct llama_model * model);
```
Get the number of effective layers in the model (excludes NextN/MTP layers).

### llama_model_n_layer_nextn
```c
int32_t llama_model_n_layer_nextn(const struct llama_model * model);
```
Get the number of NextN (Multi-Token Prediction / MTP) layers. These are the speculative next-token prediction layers used by MTP-capable architectures such as DeepSeek V3/V4, GLM, Qwen3.5-MoE, and Step3.5. Returns 0 for models without MTP layers. The total layer count is `llama_model_n_layer()` + this value.

### llama_model_n_head
```c
int32_t llama_model_n_head(const struct llama_model * model);
```
Get the number of attention heads.

### llama_model_n_head_kv
```c
int32_t llama_model_n_head_kv(const struct llama_model * model);
```
Get the number of KV heads (for grouped-query attention).

### llama_model_n_swa
```c
int32_t llama_model_n_swa(const struct llama_model * model);
```
Get the sliding window attention size.

### llama_model_n_layer_swa
```c
int32_t llama_model_n_layer_swa(const struct llama_model * model);
```
**New in b13151.** Number of layers that use sliding-window attention (0 for models without SWA). Compare with `llama_model_n_layer()` to see how many layers are full-attention.

### llama_model_rope_freq_scale_train
```c
float llama_model_rope_freq_scale_train(const struct llama_model * model);
```
Get the model's RoPE frequency scaling factor.

### llama_model_n_cls_out
```c
uint32_t llama_model_n_cls_out(const struct llama_model * model);
```
Get the number of classifier outputs (only valid for classifier models). Undefined behavior for non-classifier models.

### llama_model_cls_label
```c
const char * llama_model_cls_label(const struct llama_model * model, uint32_t i);
```
Get the label of a classifier output by index. Returns NULL if no label provided.

### Metadata Enum: llama_model_meta_key

The `llama_model_meta_key` enum defines well-known sampling metadata keys that can be stored in the model's GGUF metadata. Use with `llama_model_meta_key_str()` to get the string name.

```c
enum llama_model_meta_key {
    LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE,
    LLAMA_MODEL_META_KEY_SAMPLING_TOP_K,
    LLAMA_MODEL_META_KEY_SAMPLING_TOP_P,
    LLAMA_MODEL_META_KEY_SAMPLING_MIN_P,
    LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY,
    LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD,
    LLAMA_MODEL_META_KEY_SAMPLING_TEMP,
    LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N,
    LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT,
    LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT,
    LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU,
    LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA,
};
```

These keys allow models to embed recommended sampling parameters in their metadata.

### llama_model_meta_val_str
```c
int32_t llama_model_meta_val_str(
    const struct llama_model * model,
    const char * key,
    char * buf,
    size_t buf_size);
```
Get metadata value as a string by key name. Returns the length of the string on success, or -1 on failure. The output string is always null-terminated.

### llama_model_meta_count
```c
int32_t llama_model_meta_count(const struct llama_model * model);
```
Get the number of metadata key/value pairs.

### llama_model_meta_key_str
```c
const char * llama_model_meta_key_str(enum llama_model_meta_key key);
```
Get sampling metadata key name for a well-known key. Returns NULL if the key is invalid.

### llama_model_meta_key_by_index
```c
int32_t llama_model_meta_key_by_index(
    const struct llama_model * model,
    int32_t i,
    char * buf,
    size_t buf_size);
```
Get metadata key name by index.

### llama_model_meta_val_str_by_index
```c
int32_t llama_model_meta_val_str_by_index(
    const struct llama_model * model,
    int32_t i,
    char * buf,
    size_t buf_size);
```
Get metadata value as a string by index.

### llama_model_meta_arr_n / llama_model_meta_arr_str
```c
int32_t      llama_model_meta_arr_n  (const struct llama_model * model, const char * key);
const char * llama_model_meta_arr_str(const struct llama_model * model, const char * key, int32_t i);
```
**New in b13151.** Read GGUF metadata *arrays of strings*. `_arr_n` returns the element count, or `-1` if there is no such array; `_arr_str` returns element `i` (owned by the model — do not free) or NULL if not found / out of range. Currently only the keys `tokenizer.tts_dicts` and `tokenizer.tts_dict.*` (TTS G2P dictionaries, e.g. Kokoro) are supported.

### llama_model_desc
```c
int32_t llama_model_desc(
    const struct llama_model * model,
    char * buf,
    size_t buf_size);
```
Get a string describing the model type.

### llama_model_ftype
```c
enum llama_ftype llama_model_ftype(const struct llama_model * model);
```
Get the model file type (quantization), e.g. `LLAMA_FTYPE_MOSTLY_Q8_0`. Added in b9870.

### llama_ftype_name
```c
const char * llama_ftype_name(enum llama_ftype ftype);
```
Get the model file type (quantization) as a human-readable string, e.g. `"Q8_0"` or `"Q4_K - Medium"`. Pair with `llama_model_ftype()` to display a loaded model's quantization. Added in b9870.

### llama_model_size
```c
uint64_t llama_model_size(const struct llama_model * model);
```
Get the total size of all tensors in the model in bytes.

### llama_model_n_params
```c
uint64_t llama_model_n_params(const struct llama_model * model);
```
Get the total number of parameters in the model.

### llama_model_has_encoder
```c
bool llama_model_has_encoder(const struct llama_model * model);
```
Returns true if the model contains an encoder: process input with `llama_process(ctx, LLAMA_PROCESS_TYPE_ENCODE, batch)` first.

### llama_model_has_decoder
```c
bool llama_model_has_decoder(const struct llama_model * model);
```
Returns true if the model contains a decoder (processed with `llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)`).

### llama_model_decoder_start_token
```c
llama_token llama_model_decoder_start_token(const struct llama_model * model);
```
For encoder-decoder models, returns the token ID that must be provided to the decoder to start generating. Returns -1 for other models.

### llama_model_is_recurrent
```c
bool llama_model_is_recurrent(const struct llama_model * model);
```
Returns true if the model is recurrent (like Mamba, RWKV, etc.).

### llama_model_is_hybrid
```c
bool llama_model_is_hybrid(const struct llama_model * model);
```
Returns true if the model is hybrid (like Jamba, Granite, etc.).

### llama_model_is_diffusion
```c
bool llama_model_is_diffusion(const struct llama_model * model);
```
Returns true if the model is diffusion-based (like LLaDA, Dream, etc.).

### llama_model_chat_template
```c
const char * llama_model_chat_template(
    const struct llama_model * model,
    const char * name);
```
Get the default chat template. Returns NULL if not available. If `name` is NULL, returns the default chat template.

---

## Speculative Draft Model Queries (b13151+)

Queries for NextN / DFlash speculative-decoding draft models. All `[EXPERIMENTAL]`-grade: mainly used by llama.cpp's own speculative driver.

```c
enum llama_dflash_variant {
    LLAMA_DFLASH_VARIANT_NONE     = -1, // not a DFlash draft model
    LLAMA_DFLASH_VARIANT_DFLASH   = 0,
    LLAMA_DFLASH_VARIANT_DFLASH2  = 1,
    LLAMA_DFLASH_VARIANT_DSPARK   = 2,
    LLAMA_DFLASH_VARIANT_LILICORR = 3,
};
```

### llama_model_dflash_variant
```c
enum llama_dflash_variant llama_model_dflash_variant(const struct llama_model * model);
```
The DFlash variant the loader picked from the draft model's head; `LLAMA_DFLASH_VARIANT_NONE` for non-DFlash models.

### llama_model_dflash_selector_top_k
```c
int32_t llama_model_dflash_selector_top_k(const struct llama_model * model);
```
DFlash2 selector: number of candidate tokens the draft keeps per block position (the packed lattice also holds the `top_k x top_k` pairwise transition scores). `0` if the model has no selector head.

### llama_model_target_layer_ids / llama_model_target_layer_ids_n
```c
const int32_t * llama_model_target_layer_ids  (const struct llama_model * model);
uint32_t        llama_model_target_layer_ids_n(const struct llama_model * model);
```
Called on the *draft* model (EAGLE3 / DFlash): indices (and count) of the target-model layers whose hidden states the draft consumes. On the target context enable each id `< llama_model_n_layer(target)` with `llama_set_embeddings_layer_inp(ctx_tgt, id, true)`; an id equal to `n_layer` means the final hidden state — enable it with `llama_set_embeddings_nextn()` (see [api-inference.md](api-inference.md#nextn--speculative-decoding-api-b13151)).

---

