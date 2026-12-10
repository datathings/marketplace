---
name: llamacpp
description: "Complete llama.cpp C/C++ API reference covering model loading, inference, text generation, embeddings, chat, tokenization, sampling, batching, KV cache, LoRA adapters, and state management. Triggers on: llama.cpp questions, LLM inference code, GGUF models, local AI/ML inference, C/C++ LLM integration, \"how do I use llama.cpp\", API function lookups, implementation questions, troubleshooting llama.cpp issues, and any llama-cpp or ggerganov/llama.cpp mentions."
---

# llama.cpp C API Guide

Comprehensive reference for the llama.cpp C API, documenting all non-deprecated functions and common usage patterns.

## Overview

llama.cpp is a C/C++ implementation for LLM inference with minimal dependencies and state-of-the-art performance. This skill provides:

- **Complete API Reference**: All non-deprecated functions organized by category
- **Common Workflows**: Working examples for typical use cases
- **Best Practices**: Patterns for efficient and correct API usage

## Quick Start

See **[references/workflows.md](references/workflows.md)** for complete working examples. Basic workflow:

1. `llama_backend_init()` - Initialize backend
2. `llama_model_load_from_file()` - Load model
3. `llama_init_from_model()` - Create context
4. `llama_tokenize()` - Convert text to tokens
5. `llama_batch_ext_init()` + `llama_batch_ext_add_token()`/`_set_pos()` → `llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)` - Process tokens (caller tracks positions)
6. `llama_sampler_sample()` - Sample next token
7. Cleanup in reverse order

## When to Use This Skill

Use this skill when:

1. **API Lookup**: You need to find a specific function (e.g., "How do I load a model?", "What function creates a context?")
2. **Code Generation**: You're writing C code that uses llama.cpp
3. **Workflow Guidance**: You need to understand the steps for a task (e.g., text generation, embeddings, chat)
4. **Advanced Features**: You're working with batches, sequences, LoRA adapters, state management, or custom sampling
5. **Migration**: You're updating code from deprecated functions to current API

## Core Concepts

### Key Objects

- **`llama_model`**: Loaded model weights and architecture
- **`llama_context`**: Inference state (KV cache, compute buffers)
- **`llama_batch_ext`**: Opaque batch builder bound to a context, processed by `llama_process()` (the old `llama_batch` struct is deprecated since b13151)
- **`llama_sampler`**: Token sampling configuration
- **`llama_vocab`**: Vocabulary and tokenizer
- **`llama_memory_t`**: KV cache memory handle

### Typical Flow

1. **Initialize**: `llama_backend_init()`
2. **Load Model**: `llama_model_load_from_file()`
3. **Create Context**: `llama_init_from_model()`
4. **Tokenize**: `llama_tokenize()`
5. **Process**: `llama_process()` with `LLAMA_PROCESS_TYPE_ENCODE` or `LLAMA_PROCESS_TYPE_DECODE`
6. **Sample**: `llama_sampler_sample()`
7. **Generate**: Repeat steps 5-6
8. **Cleanup**: Free in reverse order

## API Reference

For detailed API documentation, the complete API is split across 6 files for efficient targeted loading. Start with **[references/api-core.md](references/api-core.md)** which links to all other sections.

**API Files:**

- **[api-core.md](references/api-core.md)** (386 lines) - Initialization, parameters, model loading, quantization structs (incl. target-size quantization)
- **[api-model-info.md](references/api-model-info.md)** (289 lines) - Model properties, architecture detection, metadata (incl. string arrays), draft-model queries
- **[api-context.md](references/api-context.md)** (427 lines) - Context, memory (KV cache), state management
- **[api-inference.md](references/api-inference.md)** (520 lines) - `llama_batch_ext` + `llama_process`, migration table, outputs, NextN hooks, tokenization, chat
- **[api-sampling.md](references/api-sampling.md)** (526 lines) - All 20+ sampling strategies (incl. adaptive-p) + backend sampling API
- **[api-advanced.md](references/api-advanced.md)** (426 lines) - LoRA adapters, performance, training, constants, C++ RAII wrappers

**Total:** 236 active functions (b13151) across 6 organized files — counted as unique `LLAMA_API` function names in `llama.h` minus `DEPRECATED(...)` ones (same method yields 219 at b11895)

### Quick Function Lookup

Most common: `llama_backend_init()`, `llama_model_load_from_file()`, `llama_init_from_model()`, `llama_tokenize()`, `llama_process()`, `llama_sampler_sample()`, `llama_vocab_is_eog()`, `llama_memory_clear()`

Batch: `llama_batch_ext_init()`, `llama_batch_ext_clear()`, `llama_batch_ext_add_token()`, `llama_batch_ext_set_pos()`, `llama_batch_ext_set_output_logits()`, `llama_batch_ext_free()` → [api-inference.md](references/api-inference.md#batch-operations)

Outputs: `llama_get_logits_ith(ctx, idx)`, `llama_get_embeddings_ith()`, `llama_get_embeddings_seq()` (`idx` = batch index from `_add_token()`)

Metadata/model info (b13151): `llama_model_n_layer_swa()`, `llama_model_meta_arr_n()`, `llama_model_meta_arr_str()`; speculative: `llama_model_dflash_variant()`, `llama_set_embeddings_nextn()`, `llama_get_ctx_other()`

See **[references/api-core.md](references/api-core.md)** for the full API index linking to all function signatures.

## Common Workflows

See **[references/workflows.md](references/workflows.md)** for 16 complete working examples: basic text generation, chat, embeddings, batch processing, multi-sequence, LoRA, state save/load, custom sampling (XTC/DRY), encoder-decoder models, model detection, memory management patterns, streaming, and the extended batch API (`llama_process`). All use the `batch_fill()` helper from section 0.


## Best Practices

See **[references/workflows.md](references/workflows.md)** for detailed best practices. Key points:

- Always use default parameter functions (`llama_model_default_params()`, etc.)
- Check return values for errors
- Free resources in reverse order of creation
- Handle dynamic buffer sizes for tokenization
- Query actual context size after creation (`llama_n_ctx()`)
- Check for end-of-generation with `llama_vocab_is_eog()`

## Common Patterns

End-of-generation check (`llama_vocab_is_eog()`), logits retrieval (`llama_get_logits_ith()`), batch creation (`llama_batch_ext_init()` + `batch_fill()` helper, tracking `n_past`), tokenization buffer handling. See **[references/workflows.md](references/workflows.md)** for complete code examples.

## Troubleshooting

### Common Issues

**Model loading fails:**
- Verify file path and GGUF format validity
- Check available RAM/VRAM for model size
- Reduce `n_gpu_layers` if GPU memory insufficient

**Tokenization returns negative value:**
- Buffer too small; reallocate with `-n` size and retry
- See tokenization pattern in [Common Patterns](#common-patterns)

**`llama_process()` returns non-zero:**
- `1` = no KV slot (context full), `2` = aborted, `-1` = invalid batch, `< -1` = fatal
- Every entry needs `llama_batch_ext_set_pos()`; positions must continue from `n_past` (no auto-tracking)
- `_add_token()` returned `-1` (more than `llama_n_batch(ctx)` tokens — chunk the prompt) or `-3` (seq id ≥ `n_seq_max`)
- Check context capacity (`llama_n_ctx()`)

**Deprecation warnings on `llama_decode`/`llama_batch_*`:** migrate per the [table](references/api-inference.md#migrating-from-llama_batch-b13151).

**Silent failures / no output:**
- Check if `llama_vocab_is_eog()` immediately returns true
- Verify sampler initialization
- Enable logging: `llama_log_set()`

**Performance issues:**
- Increase `n_threads` for CPU
- Set `n_gpu_layers` for GPU offloading
- Use larger `n_batch` for prompts
- See [Performance & Utilities](references/api-advanced.md#performance--utilities)

**Sliding Window Attention (SWA) issues:**
- If using Mistral-style models with SWA, set `ctx_params.swa_full = true` to access beyond attention window
- Check: `llama_model_n_swa(model)` to detect SWA size and configuration needs
- Symptoms: Token positions beyond window size causing decode errors

**Per-sequence state errors:**
- Ensure sequence ID matches when loading: `llama_state_seq_load_file(ctx, "file", dest_seq_id, ...)`
- Verify token buffer is large enough for loaded tokens
- Check sequence wasn't cleared or removed before loading state

**Model type detection:**
- Use `llama_model_has_encoder()` before assuming decoder-only architecture
- For recurrent models (Mamba/RWKV), KV cache behavior differs from standard transformers
- Encoder-decoder models: `llama_process(..., LLAMA_PROCESS_TYPE_ENCODE, ...)` then `..._DECODE` starting from `llama_model_decoder_start_token()`

For advanced issues: https://github.com/ggerganov/llama.cpp/discussions

## Resources

- **API Reference** (6 files, 2,574 lines total) - Complete API reference split by category for targeted loading:
  - [api-core.md](references/api-core.md) - Initialization, parameters, model loading, quantization structs
  - [api-model-info.md](references/api-model-info.md) - Model properties, architecture detection, metadata enums
  - [api-context.md](references/api-context.md) - Context, memory, state management
  - [api-inference.md](references/api-inference.md) - `llama_batch_ext` + `llama_process`, batch migration, NextN/speculative hooks, tokenization, chat
  - [api-sampling.md](references/api-sampling.md) - All 20+ sampling strategies (incl. adaptive-p) + backend sampling API
  - [api-advanced.md](references/api-advanced.md) - LoRA, performance, training, constants, C++ RAII (`llama-cpp.h`)
- **[references/workflows.md](references/workflows.md)** (1,773 lines) - 16 complete working examples: basic workflows (text generation, chat, embeddings, batching, sequences), intermediate (LoRA, state, sampling, encoder-decoder, memory), advanced features (XTC/DRY, per-sequence state, model detection), production applications (interactive chat, streaming), and the extended batch API.

## What's New in b13151

**b13151** (since b11895): +22 functions, 36 removed, 5 deprecated (236 active).

**BREAKING:**
- **Old batch API deprecated** (compiler warnings, still works): `struct llama_batch`, `llama_batch_get_one()`, `llama_batch_init()`, `llama_batch_free()`, `llama_decode()`, `llama_encode()`. Use `llama_batch_ext_init(ctx)` + `_add_token()` + `_set_pos()` + `_set_output_logits()` and `llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE|ENCODE, batch)`. **You now track positions (`n_past`) yourself**; output index = batch index from `_add_token()`. See the [migration table](references/api-inference.md#migrating-from-llama_batch-b13151).
- **Removed** (were deprecated): `llama_load_model_from_file`, `llama_free_model`, `llama_new_context_with_model`, `llama_n_ctx_train`, `llama_n_embd`, `llama_n_layer`, `llama_n_head`, `llama_n_vocab`, `llama_get_state_size`, `llama_copy_state_data`, `llama_set_state_data`, `llama_load_session_file`, `llama_save_session_file`, all 20 `llama_token_*()`/`llama_add_bos_token`/`llama_add_eos_token` vocab aliases, `llama_vocab_cls`, `llama_sampler_init_grammar_lazy`, `llama_set_warmup`. Field `llama_context_params.defrag_thold` removed.

**New:**
- `llama_model_n_layer_swa()`; `llama_model_meta_arr_n()` / `llama_model_meta_arr_str()` (GGUF string arrays, currently `tokenizer.tts_dicts` / `tokenizer.tts_dict.*`).
- Speculative/DFlash: `enum llama_dflash_variant`, `llama_model_dflash_variant()`, `llama_model_dflash_selector_top_k()`, `llama_model_target_layer_ids[_n]()`; NextN hooks promoted from `llama-ext.h` — `llama_set/get_embeddings_nextn[_ith/_dev/_rows]`, `llama_set_nextn_layer_offset`, `llama_set/get_embeddings_layer_inp[_dev]`, `llama_supports_embd_row`, `llama_set_ctx_state_src`, `llama_get_ctx_other`, `llama_batch_ext_add_embd_row`, `llama_batch_ext_set_embd_state_row`. See [api-inference.md](references/api-inference.md#nextn--speculative-decoding-api-b13151).
- `LLAMA_FTYPE_MOSTLY_F8_E4M3 = 42`; `llama_context_params.moe_cache_cpu_share`; quantize params gain `target_bpw` / `target_size` auto type selection (+ `activations`, `statistics`, `stats_schema`, `state_file`, `target_exclude`, `abort_callback[_data]`).
- `llama_detokenize()` returns `INT32_MIN` on int32 overflow.

**Previously (b11895 / b11526):** no function changes. `LLAMA_SESSION_VERSION` 11 / `LLAMA_STATE_SEQ_VERSION` 4 (older session files rejected); `moe_cache_size`, `LLAMA_VOCAB_TYPE_PLAMO3`, `LLAMA_DRY_MAX_SEQ_BREAKERS`; pooled-embedding contexts skip the LM head.

## Key Differences from Deprecated/Removed API

If you're updating old code:

- `llama_batch_get_one()`/`llama_batch_init()`/`llama_decode()`/`llama_encode()` → `llama_batch_ext_*()` + `llama_process()` (track positions yourself)
- Removed in b13151 → use: `llama_model_load_from_file()`, `llama_model_free()`, `llama_init_from_model()`, `llama_model_n_*()`, `llama_vocab_n_tokens()`, `llama_vocab_*()` (instead of `llama_token_*()`), `llama_vocab_bos()` (instead of CLS), `llama_state_get_size/get_data/set_data()`, `llama_state_load_file/save_file()`, `llama_sampler_init_grammar_lazy_patterns()`
- `llama_set_adapters_lora()` (plural) for LoRA adapters
- Warmup: run a manual warmup decode instead of `llama_set_warmup()` (removed)

See the API reference for complete mappings.
