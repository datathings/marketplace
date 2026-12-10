# llama.cpp C API Reference - Inference & Tokenization

Part 4 of 6 | [Core](api-core.md) | [Model Info](api-model-info.md) | [Context](api-context.md) | **Inference** | [Sampling](api-sampling.md) | [Advanced](api-advanced.md)

This file covers:
- Batch Operations - Extended batch API (`llama_batch_ext` + `llama_process`), migration from deprecated `llama_batch`
- NextN / speculative decoding hooks (b13151+)
- Inference & Decoding - Run inference, get logits and embeddings
- Vocabulary & Tokenization - Tokenize text, convert tokens
- Chat Templates - Format chat conversations

For complete API navigation, see [api-core.md](api-core.md).

---

## Batch Operations

**b13151:** the extended batch API below is the only non-deprecated way to run inference. `struct llama_batch`, `llama_batch_get_one()`, `llama_batch_init()`, `llama_batch_free()`, `llama_decode()` and `llama_encode()` are `DEPRECATED` (compiler warnings; still functional — `llama_decode()` converts to `llama_batch_ext` internally). See [Migrating from llama_batch](#migrating-from-llama_batch-b13151).

### Extended Batch API

An opaque, context-bound batch builder, processed with `llama_process()`. Supports multiple positions per token (M-RoPE) and mixed token/embedding entries.

```c
enum llama_process_type {
    LLAMA_PROCESS_TYPE_ENCODE,
    LLAMA_PROCESS_TYPE_DECODE,
};

struct llama_batch_ext;   // opaque

struct llama_embd {
    const float * data;
    size_t n_rows; // number of embedding rows in data
    size_t n_embd; // size of one row
};
```

#### llama_batch_ext_init / llama_batch_ext_free / llama_batch_ext_clear
```c
struct llama_batch_ext * llama_batch_ext_init (struct llama_context * ctx);
void                     llama_batch_ext_free (struct llama_batch_ext * batch);
void                     llama_batch_ext_clear(struct llama_batch_ext * batch);
```
Create a batch bound to `ctx` (capacity = `llama_n_batch(ctx)` tokens, valid seq ids = `[0, llama_n_seq_max(ctx))`), free it, or empty it for reuse. C++: use `llama_batch_ext_ptr` from `llama-cpp.h`.

#### llama_batch_ext_add / llama_batch_ext_add_token / llama_batch_ext_add_embd
```c
int32_t llama_batch_ext_add      (struct llama_batch_ext * batch, llama_seq_id seq_id);
int32_t llama_batch_ext_add_token(struct llama_batch_ext * batch, llama_seq_id seq_id, llama_token id);
int32_t llama_batch_ext_add_embd (struct llama_batch_ext * batch, llama_seq_id seq_id, struct llama_embd embd);
```
Append an entry for `seq_id`. `_add` uses defaults (`id = LLAMA_TOKEN_NULL`, `embd = nullptr`); `_add_token`/`_add_embd` set a token ID or an input embedding.

- **Position is NOT set** — the caller must call `llama_batch_ext_set_pos()` for every entry.
- **Returns:** the batch index (`>= 0`) used by the `_set_*` functions and by `llama_get_logits_ith()` / `llama_sampler_sample()`. On error: `-1` batch is full, `-2` token is invalid (`id == LLAMA_TOKEN_NULL` or invalid embd), `-3` invalid sequence id.

#### llama_batch_ext_add_embd_row
```c
int32_t llama_batch_ext_add_embd_row(struct llama_batch_ext * batch, llama_seq_id seq_id, int32_t row);
```
**New in b13151 (speculative / DFlash).** Add an entry whose embedding is row `row` of the layer-input *device* buffer of `ctx_other` (no host copy). All entries of the batch must be of this kind; set `n_pos_per_embd` positions with `llama_batch_ext_set_pos()`. Check `llama_supports_embd_row(ctx)` first. Returns the batch index or the `llama_batch_ext_add()` error codes.

#### llama_batch_ext_add_seq
```c
bool llama_batch_ext_add_seq(
    struct llama_batch_ext * batch,
    int32_t idx,
    llama_seq_id seq_id);
```
Add the entry at `idx` to another sequence (position stays the same). Call **before** the other `_set_*()` functions.

#### llama_batch_ext_set_embd_token / llama_batch_ext_set_embd_state
```c
bool llama_batch_ext_set_embd_token(struct llama_batch_ext * batch, int32_t idx, struct llama_embd embd);
bool llama_batch_ext_set_embd_state(struct llama_batch_ext * batch, int32_t idx, struct llama_embd embd);
```
`_set_embd_token`: set the token embedding of entry `idx` (after `_add_token()` to have both an ID and an embedding). `_set_embd_state`: set an extra hidden "state" embedding carried over from a previous stage (e.g. MTP: N layers of the target model; Qwen3 VL deepstack: N layers of the vision encoder; LiliCorr: context embeddings for the transformers). Returns `false` if the context does not take a state embedding (MTP and LiliCorr contexts do).

#### llama_batch_ext_set_embd_state_row
```c
bool llama_batch_ext_set_embd_state_row(struct llama_batch_ext * batch, int32_t idx, int32_t row);
```
**New in b13151.** Device-side variant of `_set_embd_state`: the state of entry `idx` is row `row` of the `h_nextn` device buffer of the context registered with `llama_set_ctx_state_src()`. All entries of a batch have a state row, or none.

#### llama_batch_ext_set_output_embd / llama_batch_ext_set_output_logits
```c
bool llama_batch_ext_set_output_embd  (struct llama_batch_ext * batch, int32_t idx, bool value);
bool llama_batch_ext_set_output_logits(struct llama_batch_ext * batch, int32_t idx, bool value);
```
Request outputs for entry `idx`. For now the two are equivalent (both set the same output flag). Outputs are off unless requested (embedding contexts, `embeddings = true`, output every token regardless).

#### llama_batch_ext_set_pos
```c
bool llama_batch_ext_set_pos(
    struct llama_batch_ext * batch,
    int32_t idx,
    const llama_pos * pos);
```
Set the position of entry `idx` (pass a pointer, e.g. `&pos`). For M-RoPE models, embedding entries need `n_pos_per_embd` positions per token (pass an array) in the order `[t, y, x, z]` — `t` is also the KV cache position; text tokens need a single position. Returns `false` on invalid `idx` or NULL `pos`.

#### llama_process
```c
int32_t llama_process(
    struct llama_context * ctx,
    enum llama_process_type type,
    struct llama_batch_ext * batch);
```
Run the batch through the encoder (`LLAMA_PROCESS_TYPE_ENCODE`) or decoder (`LLAMA_PROCESS_TYPE_DECODE`).

- **ENCODE** (encoder-decoder models, e.g. T5): does not use the KV cache; stores the encoder output for the decoder's cross-attention. `0` = success, `< 0` = error (memory state restored).
- **DECODE** (requires a context with memory):
  - `0`: Success
  - `1`: Could not find a KV slot (reduce batch size or increase context)
  - `2`: Aborted (processed ubatches remain in memory)
  - `-1`: Invalid input batch
  - `< -1`: Fatal error (processed ubatches remain in memory)

**Reading outputs:** batch_ext-specific `get_embeddings()`/`get_logits()` are still a TODO in the header. Use the context getters with the **batch index** returned by `_add_token()` — `llama_get_logits_ith(ctx, idx)`, `llama_get_embeddings_ith(ctx, idx)`, `llama_sampler_sample(smpl, ctx, idx)` (`-1` = last output also works). See [workflows.md](workflows.md#0-batch-helper-used-by-all-examples).

**Usage:**
```c
struct llama_batch_ext * batch = llama_batch_ext_init(ctx);
int32_t idx = -1;
for (int32_t i = 0; i < n_tokens; i++) {
    idx = llama_batch_ext_add_token(batch, /*seq_id*/ 0, tokens[i]);
    llama_pos pos = n_past + i;                 // caller tracks positions
    llama_batch_ext_set_pos(batch, idx, &pos);
}
llama_batch_ext_set_output_logits(batch, idx, true);  // logits for the last token only
if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) { /* handle */ }
n_past += n_tokens;
float * logits = llama_get_logits_ith(ctx, idx);
llama_batch_ext_free(batch);
```

### Migrating from llama_batch (b13151)

| Deprecated | Replacement |
|---|---|
| `llama_batch_get_one(tokens, n)` | `llama_batch_ext_clear()` + loop of `llama_batch_ext_add_token(b, 0, tok)` + `llama_batch_ext_set_pos(b, idx, &pos)`; set output on the last entry |
| `llama_batch_init(n, embd, n_seq_max)` | `llama_batch_ext_init(ctx)` (capacity `n_batch`, seq ids `< n_seq_max` from the context) |
| `llama_batch_free(batch)` | `llama_batch_ext_free(batch)` |
| writing `batch.token/pos/seq_id/logits[i]` | `_add_token()` / `_set_pos()` / `_add_seq()` / `_set_output_logits()` |
| `batch.embd` | `llama_batch_ext_add_embd(b, seq, (struct llama_embd){ data, n_rows, n_embd })` |
| `llama_decode(ctx, batch)` | `llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)` (same return codes) |
| `llama_encode(ctx, batch)` | `llama_process(ctx, LLAMA_PROCESS_TYPE_ENCODE, batch)` |

Gotchas: `llama_batch_get_one()` tracked positions automatically — with `llama_batch_ext` **you must keep `n_past` yourself**. Output index `i` passed to `llama_get_logits_ith()` is the batch index returned by `_add_*()`.

---

## Inference & Decoding

### llama_set_n_threads
```c
void llama_set_n_threads(
    struct llama_context * ctx,
    int32_t n_threads,
    int32_t n_threads_batch);
```
Set the number of threads used for decoding.

**Parameters:**
- `ctx`: Context
- `n_threads`: Number of threads for generation (single token)
- `n_threads_batch`: Number of threads for batch processing (multiple tokens)

### llama_n_threads
```c
int32_t llama_n_threads(struct llama_context * ctx);
```
Get the number of threads used for generation of a single token.

### llama_n_threads_batch
```c
int32_t llama_n_threads_batch(struct llama_context * ctx);
```
Get the number of threads used for batch processing.

### llama_set_embeddings
```c
void llama_set_embeddings(struct llama_context * ctx, bool embeddings);
```
Set whether the context outputs embeddings or not.

### llama_set_causal_attn
```c
void llama_set_causal_attn(struct llama_context * ctx, bool causal_attn);
```
Set whether to use causal attention or not. If set to true, the model will only attend to past tokens.

### llama_get_causal_attn
```c
bool llama_get_causal_attn(const struct llama_context * ctx);
```
**New in b11284.** Returns whether the context is currently using causal attention.

### llama_set_abort_callback
```c
void llama_set_abort_callback(
    struct llama_context * ctx,
    ggml_abort_callback abort_callback,
    void * abort_callback_data);
```
Set abort callback. If it returns true, execution will be aborted (currently only works with CPU execution).

### llama_synchronize
```c
void llama_synchronize(struct llama_context * ctx);
```
Wait until all computations are finished. Automatically done when obtaining results, not usually necessary to call explicitly.

### llama_get_logits
```c
float * llama_get_logits(struct llama_context * ctx);
```
Get token logits from the last `llama_process()` call. Logits of entries with output requested (`llama_batch_ext_set_output_logits()`) are stored contiguously. Prefer `llama_get_logits_ith()` (the header plans to deprecate this one).

**Returns:** Pointer to logits array. Shape: `[n_outputs, n_vocab]`

### llama_get_logits_ith
```c
float * llama_get_logits_ith(struct llama_context * ctx, int32_t i);
```
Get logits for the i-th token. Negative indices access logits in reverse order (-1 is the last token). Returns NULL for invalid IDs.

**Usage:**
```c
float * logits = llama_get_logits_ith(ctx, -1);  // Get logits for last token
```

### llama_get_embeddings
```c
float * llama_get_embeddings(struct llama_context * ctx);
```
Get all output token embeddings. Returns NULL when `pooling_type == LLAMA_POOLING_TYPE_NONE` with generative models. Prefer `llama_get_embeddings_ith()` (the header plans to deprecate this one).

**Returns:** Pointer to embeddings array. Shape: `[n_outputs * n_embd]`

### llama_get_embeddings_ith
```c
float * llama_get_embeddings_ith(struct llama_context * ctx, int32_t i);
```
Get embeddings for the i-th token. Negative indices can be used (-1 is last). Returns NULL for invalid IDs.

**Returns:** Shape: `[n_embd]`

### llama_get_embeddings_seq
```c
float * llama_get_embeddings_seq(
    struct llama_context * ctx,
    llama_seq_id seq_id);
```
Get embeddings for a sequence ID. Returns NULL if `pooling_type` is `LLAMA_POOLING_TYPE_NONE`. For `LLAMA_POOLING_TYPE_RANK`, returns `float[n_cls_out]` with rank(s).

**Returns:** Shape: `[n_embd]` or `[n_cls_out]` for ranking models

### NextN / Speculative Decoding API (b13151+)

Promoted from the internal `llama-ext.h` in b13151. Low-level hooks used by llama.cpp's MTP / EAGLE3 / DFlash speculative drivers (`common/speculative.cpp`); most applications never need them. "nextn" embeddings = the final hidden state (`h_nextn`) fed to a NextN/MTP head or draft model.

```c
// Output nextn embeddings: masked=true -> only entries with output set; false -> every token
void    llama_set_embeddings_nextn     (struct llama_context * ctx, bool value, bool masked);
float * llama_get_embeddings_nextn     (struct llama_context * ctx);            // like llama_get_embeddings()
float * llama_get_embeddings_nextn_ith (struct llama_context * ctx, int32_t i); // like llama_get_embeddings_ith()

// Which appended NextN block the MTP graph runs (il = n_layer + offset); chain multiple heads. Default 0
void    llama_set_nextn_layer_offset   (struct llama_context * ctx, int32_t offset);

// Input embeddings of a given layer (e.g. target layers for EAGLE3/DFlash, see llama_model_target_layer_ids())
void    llama_set_embeddings_layer_inp (struct llama_context * ctx, uint32_t lid, bool value);
float * llama_get_embeddings_layer_inp (struct llama_context * ctx, uint32_t lid);
// Keep enabled layer inputs on device: buffer [n_layer_inp*n_embd, n_batch], row r = batch index r
void    llama_set_embeddings_layer_inp_dev(struct llama_context * ctx, bool value);
// Whether llama_process() accepts llama_batch_ext_add_embd_row() entries (DFlash/DSpark decoder ctx)
bool    llama_supports_embd_row        (const struct llama_context * ctx);

// Keep unmasked h_nextn rows on device: [n_embd_out, n_batch + n_seq_max]; row n_batch+s is free for seq s.
// Returns false if unusable (rows then go to host memory)
bool    llama_set_embeddings_nextn_dev (struct llama_context * ctx, bool value);
// Copy device h_nextn rows to/from host, ordered after the last decode and its readers
bool    llama_get_embeddings_nextn_rows(struct llama_context * ctx, int64_t row0, int64_t n_rows, float * out);
bool    llama_set_embeddings_nextn_rows(struct llama_context * ctx, int64_t row0, int64_t n_rows, const float * data);

// Read batch state rows (llama_batch_ext_set_embd_state_row) from ctx_src's h_nextn device buffer.
// Returns whether decode accepts batches with state rows
bool    llama_set_ctx_state_src        (struct llama_context * ctx, struct llama_context * ctx_src);
// The paired context (llama_context_params.ctx_other), e.g. the target of a draft ctx; may be NULL
struct llama_context * llama_get_ctx_other(struct llama_context * ctx);
```

**Typical EAGLE3 wiring:** for each `id` in `llama_model_target_layer_ids(model_dft)`: `id < n_layer(target)` → `llama_set_embeddings_layer_inp(ctx_tgt, id, true)`, `id == n_layer` → `llama_set_embeddings_nextn(ctx_tgt, true, false)`; on the draft context `llama_set_embeddings_nextn(ctx_dft, true, true)`.

---

## Vocabulary & Tokenization

### llama_vocab_type
```c
enum llama_vocab_type llama_vocab_type(const struct llama_vocab * vocab);
```
Get the vocabulary type (SPM, BPE, WPM, UGM, RWKV, PLAMO2, TEST, PLAMO3). `LLAMA_VOCAB_TYPE_TEST = 7` (b11120+) is a dummy tokenizer for testing only (rolling hash of fixed-size chunks → tokens, tokens → hex). `LLAMA_VOCAB_TYPE_PLAMO3 = 8` (b11526+) is the PLaMo-3 tokenizer (pre-segmentation + dynamic programming).

### llama_vocab_n_tokens
```c
int32_t llama_vocab_n_tokens(const struct llama_vocab * vocab);
```
Get the number of tokens in the vocabulary.

### llama_vocab_get_text
```c
const char * llama_vocab_get_text(
    const struct llama_vocab * vocab,
    llama_token token);
```
Get the text representation of a token.

### llama_vocab_get_score
```c
float llama_vocab_get_score(
    const struct llama_vocab * vocab,
    llama_token token);
```
Get the score of a token.

### llama_vocab_get_attr
```c
enum llama_token_attr llama_vocab_get_attr(
    const struct llama_vocab * vocab,
    llama_token token);
```
Get the attributes of a token (bitfield of `llama_token_attr`).

### llama_vocab_is_eog
```c
bool llama_vocab_is_eog(
    const struct llama_vocab * vocab,
    llama_token token);
```
Check if the token is an end-of-generation token (EOS, EOT, etc.).

### llama_vocab_is_control
```c
bool llama_vocab_is_control(
    const struct llama_vocab * vocab,
    llama_token token);
```
Check if the token is a control token or a renderable token.

### Special Token Functions

Get special token IDs:

```c
llama_token llama_vocab_bos(const struct llama_vocab * vocab);   // beginning-of-sentence
llama_token llama_vocab_eos(const struct llama_vocab * vocab);   // end-of-sentence
llama_token llama_vocab_eot(const struct llama_vocab * vocab);   // end-of-turn
llama_token llama_vocab_sep(const struct llama_vocab * vocab);   // sentence separator
llama_token llama_vocab_nl(const struct llama_vocab * vocab);    // next-line
llama_token llama_vocab_pad(const struct llama_vocab * vocab);   // padding
llama_token llama_vocab_mask(const struct llama_vocab * vocab);  // mask
```

Check if special tokens should be added:

```c
bool llama_vocab_get_add_bos(const struct llama_vocab * vocab);
bool llama_vocab_get_add_eos(const struct llama_vocab * vocab);
bool llama_vocab_get_add_sep(const struct llama_vocab * vocab);
```

### llama_vocab_get_suppress_tokens
```c
const llama_token * llama_vocab_get_suppress_tokens(
    const struct llama_vocab * vocab,
    int32_t * n_suppress_tokens);
```
Get the model-specific suppress tokens (gguf key: `tokenizer.ggml.suppress_tokens`). Returns a pointer to the token array and writes the token count to `n_suppress_tokens`.

Fill-in-the-middle tokens:

```c
llama_token llama_vocab_fim_pre(const struct llama_vocab * vocab);
llama_token llama_vocab_fim_suf(const struct llama_vocab * vocab);
llama_token llama_vocab_fim_mid(const struct llama_vocab * vocab);
llama_token llama_vocab_fim_pad(const struct llama_vocab * vocab);
llama_token llama_vocab_fim_rep(const struct llama_vocab * vocab);
llama_token llama_vocab_fim_sep(const struct llama_vocab * vocab);
```

### llama_tokenize
```c
int32_t llama_tokenize(
    const struct llama_vocab * vocab,
    const char * text,
    int32_t text_len,
    llama_token * tokens,
    int32_t n_tokens_max,
    bool add_special,
    bool parse_special);
```
Convert text into tokens.

**Parameters:**
- `vocab`: Vocabulary
- `text`: Text to tokenize
- `text_len`: Length of text
- `tokens`: Output buffer (must be large enough)
- `n_tokens_max`: Maximum number of tokens
- `add_special`: Allow adding BOS and EOS tokens if model is configured to do so
- `parse_special`: Allow tokenizing special/control tokens (otherwise treated as plaintext)

**Returns:**
- Positive: Number of tokens (no more than `n_tokens_max`)
- Negative: Number of tokens that would have been returned (buffer too small)
- `INT32_MIN`: Overflow

**Usage:**
```c
const char * text = "Hello, world!";
llama_token tokens[128];
int n = llama_tokenize(vocab, text, strlen(text), tokens, 128, true, false);
if (n < 0) {
    // Buffer too small, need -n tokens
}
```

### llama_token_to_piece
```c
int32_t llama_token_to_piece(
    const struct llama_vocab * vocab,
    llama_token token,
    char * buf,
    int32_t length,
    int32_t lstrip,
    bool special);
```
Convert a token ID to text. Does not write null terminator.

**Parameters:**
- `vocab`: Vocabulary
- `token`: Token ID
- `buf`: Output buffer
- `length`: Buffer length
- `lstrip`: Number of leading spaces to skip (useful when encoding/decoding multiple tokens)
- `special`: If true, special tokens are rendered

### llama_detokenize
```c
int32_t llama_detokenize(
    const struct llama_vocab * vocab,
    const llama_token * tokens,
    int32_t n_tokens,
    char * text,
    int32_t text_len_max,
    bool remove_special,
    bool unparse_special);
```
Convert tokens back into text.

**Parameters:**
- `vocab`: Vocabulary
- `tokens`: Array of tokens
- `n_tokens`: Number of tokens
- `text`: Output buffer
- `text_len_max`: Maximum text length
- `remove_special`: Remove BOS and EOS tokens if model is configured to do so
- `unparse_special`: If true, special tokens are rendered

**Returns:**
- Positive: Number of chars/bytes (no more than `text_len_max`)
- Negative: Number of chars/bytes that would have been returned (buffer too small)
- `INT32_MIN`: Overflow — the detokenized size exceeds `int32_t` (b13151 fix; previously the length silently overflowed)

---

## Chat Templates

### llama_chat_apply_template
```c
int32_t llama_chat_apply_template(
    const char * tmpl,
    const struct llama_chat_message * chat,
    size_t n_msg,
    bool add_ass,
    char * buf,
    int32_t length);
```
Apply chat template to format a conversation. Does not use a Jinja parser - only supports a pre-defined list of templates.

**Parameters:**
- `tmpl`: Jinja template (NULL to use model's default)
- `chat`: Array of chat messages
- `n_msg`: Number of messages
- `add_ass`: Whether to end prompt with assistant message start token(s)
- `buf`: Output buffer (recommended size: 2 * total characters of all messages)
- `length`: Buffer size

**Returns:** Total number of bytes of the formatted prompt

**Usage:**
```c
llama_chat_message messages[] = {
    {"system", "You are a helpful assistant."},
    {"user", "Hello!"}
};
char buf[1024];
int len = llama_chat_apply_template(NULL, messages, 2, true, buf, 1024);
```

### llama_chat_builtin_templates
```c
int32_t llama_chat_builtin_templates(const char ** output, size_t len);
```
Get list of built-in chat templates.

---

