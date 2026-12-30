---
name: greycat-c
description: "GreyCat C API and GCL Standard Library reference. Use for: (1) Native C development with gc_machine_t context, tensors, objects, memory management, crypto, I/O; (2) GCL Standard Library modules - std::core (Date/Time/Tuple/nodes/Tensor/geospatial types), std::runtime (Scheduler/Task/Logger/World/Identity/Security/System/HttpRequest/OpenAPI/MCP), std::io (CSV/JSON/Email/FileWalker/Stream), std::util (Queue/Stack/SlidingWindow/TimeWindow/Gaussian/Histogram/Quantizers/Random/Uuid/Crypto); (3) Plugin development patterns - lifecycle hooks, type configuration, nativegen, module-level and type-level function linking, global state, thread safety, conditional logging. Keywords: GreyCat, GCL, native functions, tensors, task automation, scheduler, plugin development."
---

# GreyCat SDK - C API, Standard Library & Plugin Development

Comprehensive reference for GreyCat native development (C API), the GCL Standard Library, and plugin development patterns. Tracks SDK **9.0** (headers re-verified 2026-12-30 against upstream `a01c7a47a`).

## Changes since 8.4

**Breaking — rebuild every plugin, stores of 8.4 are refused:**
- **`gc_type_t` renumbered** (`GC_ABI_PROTO` 3 → **4**): new `gc_type_node_time_set` (7), `gc_type_node_set` (8), `gc_type_node_index_set` (10) and `gc_type_node_geo_set` (13); every tag from `gc_type_node_index` on moved up (now 28 tags, `GC_TYPE_LAST` = `gc_type_error` = 27; `nodeTimeSet` / `nodeGeoSet` landed after `24f7110f4` with `GC_ABI_PROTO` still 4). New `gc_type__is_node(t)` (node .. node_geo_set) / `gc_type__is_keyed_node(t)` / `gc_type__is_pair_counted(t)` (nodeTimeSet, nodeGeoSet). Opcodes renumbered: one `push_node_empty` (44) replaced the four `push_node_{time,list,index,geo}`.
- **Enums with fixed C values, converted by entry name** (never assume GCL ordinals): new `gc_tensor_type_t` (`gc/tensor.h`), `gc_duration_unit_t` (new `gc/duration.h`, replaces the removed `gc_core_DurationUnit_*` macros), dtz zone indexes (`GC_DTZ_UTC`, `gc_dtz_zone_names`; a `tz` is no longer the `TimeZone` ordinal — also in `gc_buffer_options_t.tz` and `gc_program_type_field_format_t`). Convert via `prog->enums.{tensor_type,duration_unit,time_zone,float_precision}` (`gc_program_enum_map_t`, `gc_program_enum_map__to_fixed` / `__to_entry`) and `gc_program__resolve_enum_entry`. nativegen.h now declares `extern u32_t gc_<mod>_<Enum>_<entry>` resolved by name at link (variables: no `case` labels).
- **`gc_error_code_t`** (C-only, `gc/machine.h`): none 0, interrupted 1, await 2, timeout 3, forbidden 4, runtime_error 5 — GCL `ErrorCode` removed.
- **Removed:** `gc_program_library__set_install_hook` + `gc_program_library_t.install` (`greycat install` only downloads); `gc_program_map_t` / `gc_program_bucket_t` / `gc_program_map__*` (name indexes are `gc_u32_map_t`, symbols a `gc_str_map_t`); `gc_program_function_t.is_raw` (`@raw` gone); `gc_license_level_t` / `gc_license__level`; `gc_buffer__read_all_from_fd`.
- **Moved headers** (all included by `greycat.h`): `c64_t` / `c128_t` + `gc_c64__*` / `gc_c128__*` → `gc/complex.h`; `gc_common__parse_number` / `_parse_sign_number` → `gc/int.h`; `gc_duration__parse` → `gc/duration.h`.
- **Signature changes:** `gc_core_tensor__clone_internal` returns `bool` (allocation failure); `const` on read-only tensor params (`diff`, `check_shape`, `get_data`, all descriptor checks/sizes); `gc_program_function_t` flags are 1-bit fields (+ `takes_http_request`, `returns_http_response`); `gc_abi_function_t.is_static`. Tensor errors now name shapes/types (`GC_ERROR_TENSOR_*` are only for your own messages); getters no longer read out-of-bounds.

**New C API:** `gc_u32_map_t` / `gc_u64_map_t` (`gc/u32_map.h`, `gc/u64_map.h`) and `gc_str_map_t` (`gc/str_map.h`) hash maps; `gc_char__parse` (`gc/char.h`); `gc_slot__to_f64`; `gc_host__run_function(host)`; `gc_core_tensor__add_type_name` / `_add_shape`; `prog->core` gained ids for every primitive/node type (`int_`, `nodeSet`, `nodeIndexSet`, `nodeTimeSet`, `nodeGeoSet`, `DurationUnit`, `TimeZone`, …); `gc_program__encode_symbol`, `__runtime_type`, `__resolve_ptype`, `__compute_layout`, `.gcp` `gc_program__save` / `__load` / `__check` / `__rebuild_indexes`; env options `__label`, `__repair`, `__task_retention`, `__tls`, `__acme`, `__acme_email`, `__acme_directory`, `__paste` (appended; HTTPS via OpenSSL 3.5).

**Since `642356556` (incremental, rebuild plugins):** env option `gc_env_options__compiler` was **inserted after `__task_retention`** (`__tls` .. `__paste` moved up by one — index by enumerator name, never raw values) and `__native`, `__native_load`, `__keep_store`, `__drop_credentials` appended; `gc_program_function_t.has_native_body` bit; opcodes 83-130 (`GC_PROGRAM_OPCODE_LAST` = `node_fits`), `.gcp` `GC_PROGRAM_FORMAT_VERSION` 4 (reads ≥ `_MIN` 2), `GC_PROGRAM_PUSH_ARR_GUESSED`, `gc_program__pair_ops`, `gc_program_function__trusted_return`, new program-check enum values (`gc_program_check_operand_empty_node_type` 20 → 21); `gc_node__type_fits` / `_strict`; new inline-only headers `gc/equals_inline.h` (`gc__equals_is_composite` / `gc__equals_scalar`) and `gc/object_inline.h` (`gc_object__segments_inline` / `gc_object__get_offset_inline`), not in `greycat.h`; `gc_ssl_ca__pem_bundle` documented as lazily resolved and thread-safe.

**Since `9bafd68ea` (rebuild plugins):** **generics are covariant** — `gc_type_desc__generic_arg_fits` now accepts a subtype argument (`Array<Sub>` fits `Array<Base>` / `Array<Sub?>`, never the reverse; was exact match), via new `gc_type_desc__generic_arg_is_subtype` and `gc_program_type__fits`; new `gc_program_function__declared_return` (debug return check) beside the narrowed `__trusted_return`; `g1`/`g2` getters return 0 on a bare generic definition. Opcode `push_node_g` (131, `GC_PROGRAM_OPCODE_LAST`, `GC_PROGRAM_PUSH_NODE_G_VALUE`), `gc_program_check_pops_low_bit` 8, `gc_program_check_operand_generic_node` 22. **Values are stored in columns**: new `gc/column.h` (not in `greycat.h`; `gc_column__*` int/float codecs, `gc_compressor__*`) — GCB/slot decoders must read `Array`/`Table` values written as columns. `gc_object__release_saved`, `gc_object__is_plain_type`; `fma` in `gc/math.h`; `gc_dtz_time__parse_format` rejects trailing non-whitespace.

**Since `270b34068` (rebuild plugins — struct layouts changed):** `gc_object_type_t` gained the `bytes` callback (`gc_object_type_bytes_t`, before `type`; shifts every `gc_program_type_t` field), `gc_block_t` lost `cmp_deep_size` / `cmp_start` / `cmp_len` / `cmp_level` / `cmp_with_values`, was reordered and gained `bytes`; `gc_program_generic_type_t.callee`; opcodes 132-135 (`load_fn_g`, `is_g`, `cast_g`, `ret_none` = `GC_PROGRAM_OPCODE_LAST`; format version still 4); env option `gc_env_options__io_threads` appended. **Silent behaviour changes:** `gc_buffer_options_t.field_format` — a buffer with only `options.json` now ignores a field's `@format`; `gc_program_type_field_format_t.has_unit` — `unit` defaults to microseconds for `time` too (was ms). `bin/greycat` exports only `gc_*` (+ jemalloc on Linux); lib stop hooks run before the host is freed. **Stdlib:** `nodeTimeSet` / `nodeGeoSet` `removeAllAt` → `removeKey`, new `addKey` (empty sets) and `containsKey` on every keyed node, exact-key reads of the set nodes return null when the key is absent; null is never a `nodeIndex` / `nodeIndexSet` key; integers read as `time` from JSON/CSV are µs (`time_unit`); calls ignore `@format`; `McpTask` ttl / pollInterval are `int` ms; `type::of(node)` keeps its type arguments; `TaskMetric.write_wait`.

**Since `57512d579` (rebuild plugins):** env options `gc_env_options__max_backup_deltas` and `__full` were **inserted before `__io_threads`** (which moved up by two), and `__max_backup_files` was renamed `__max_backup_fulls`; opcodes 136-140 (`for_do_array` / `_map` / `_node` / `_cursor` / `_reader` = `GC_PROGRAM_OPCODE_LAST`; format version still 4), recognized with `gc_program_opcode__is_for_do`; `gc_alloc__align_accounted`. **Stdlib:** `Runtime::backup()` replaces `backup_full()` / `backup_delta()`; `cursor()` and a cursor type on every keyed node and `nodeList`; `nodeTimeCursor.currentTime()` → `currentKey()`; `for` loops over cursors and Readers. A GCL function with a non-null return type that can reach the end of its body no longer compiles.

**Since `fe5bb1e21` (regenerate with `greycat codegen c`, then rebuild — old binaries are refused):** the entry point is **`gc_library_init`** returning a `gc_library_t` (new `gc/library.h`), no longer `gc_lib_<name>__link` (`gc_lib_<name>__link_native` stays); the native file is **`lib/<name>/<name>.so` / `.dylib` / `.dll`**, no longer `.gclib`; `project` is a reserved library name. `gc_slot__load` is no longer exported: use `gc_machine__load`, now checked (512 levels, declared types). New `gc_task__key` / `gc_task__attach_process` / `gc_task__interrupted` and `gc_program_library__set_task_end_hook`. Opcode `compiled` (141, `GC_PROGRAM_OPCODE_LAST`), `.gcp` format 5, `gc_program__own_ops`, `gc_program_library_t.task_end`. Env options: `__max_call_size` **inserted** after `__max_args_memory` and `__lib` before `__io_threads`, `__full` renamed `__backup_full`, `__native_target(_std)`, `__backup_memory_ratio`, `__stop_timeout` appended. **Stdlib:** the `debug` permission is gone (`admin` instead); `FileWalker.isEmpty/next` → `can_read/read`; `for` over `FileWalker` / `NodeReader` / `World*Reader`; `await` inside a `for` over a node or cursor; cancelled tasks stop their child processes; `Identity::repair_names()`.

**Stdlib (breaking):** `Task::header/headers/uri/body` + `@raw` removed → an `@expose`d fn takes `runtime::HttpRequest` (only param) / returns `runtime::HttpResponse`; `nodeList` is positional (`set` removed, `remove` shifts); grants are per permission (`IdentityGrantType` + `Identity.grants` removed; `grant/revoke(name, target, permission): bool`, `grant_permission`, `has_grant`; new permissions `files:read`/`files:write`/`tasks:read`/`tasks:cancel`); `License` / `LicenseType` / `RuntimeInfo.license` / `ErrorCode` removed; `Tensor.scale(value, inPlace: bool)`; `System::exec` returns stdout+stderr. **New:** `nodeSet<V>`, `nodeIndexSet<K, V>`, `nodeTimeSet<T>` / `nodeGeoSet<T>` (a set of values per time / per point), `Identity::sign_in(id, ttl)`, `Task::result(id)`, `Task.worker_id` / `.jobs`, `Identity::tokens` / `revoke_token(s)` / `IdentityToken`, `Runtime::program()`, `Tensor.mean/min/max`, `GeoBox.crosses_antimeridian/lobes`; task folders under `gcdata/tasks/<id>/` (`File::workingDir()`, kept `--task_retention`). Details: [standard_library.md](references/standard_library.md).

## Key Considerations

- **Allocator API is mandatory.** Every non-trivial allocation routes through an explicit `gc_allocator_t *`: per-call scratch from `gc_machine__allocator(ctx)` (= `((gc_ctx_t *)ctx)->allocator`), plugin-global state from `gc_host__global_allocator()`. `gc_alloc__create(bool shared)` (`true` = multi-thread arena); `gc_alloc__free(a, ptr, size)` requires the original size; `gc_alloc__reset(allocator)` wipes a whole arena. See [api_memory_text.md](references/api_memory_text.md).
- **Enums: entries, not ordinals.** GCL enum values arrive as `gc_type_static_field` with the entry position in `.tu32.right`; compare against nativegen's link-resolved `gc_<mod>_<Enum>_<entry>`, and convert `TensorType` / `DurationUnit` / `TimeZone` through `prog->enums` (api_core.md, *Enum Entries*).
- **Core type ids are per program:** `gc_machine__program(ctx)->core.Array` / `.Tensor` / `.nodeTime` … (no `gc_core_*` globals for out-of-tree plugins).
- **Structured logging (`gc/log.h`).** `gc_log_level_t` is `none / error / warn / info / trace` (`trace` = 4). Use `gc_log__machine(f)` / `gc_log__host(f)`; gate hot paths with `gc_log__enabled(host, level)`.
- **Strings.** Use `gc_string_t` (heap, immutable, hash-cached; NUL-terminated at `buffer[size]`, but `size` is authoritative since content may embed NUL). No inline short strings (`gc_str_t` is not public).
- **`gc_machine__call_function` takes a `const gc_program_function_t *fn`.** On `false` the result is a synthesized `Error` object (`gc_type_object`); the caller owns one mark. `gc_machine__impersonate(ctx, user_id)` switches the effective user.
- **Host/Scheduler (`gc/host.h`).** `gc_host__cancel_task(self, task_id, requester_id, requester_permissions, out_task)` is thread-safe and permission-checked; `gc_host__spawn_task` takes a `u64_t user_permissions` mask; `gc_host__options(self)` exposes resolved CLI/env config (`gc/env.h`); `gc_host__run_function(self)` tells a start hook which function `greycat run` will call. Periodic scheduling via `gc_scheduler_t` / `gc_periodic_task_t` / `gc_periodicity_t`. See [api_runtime_storage.md](references/api_runtime_storage.md).
- **Nodes.** `gc_node__resolve` / `gc_machine_native__node_get` / `node_set_at` work across node kinds via a `u64_t node_ref`; `nodeList` positions are not raw keys since 9.0 (append only via `node_set_at(..., add_semantic = true, ...)`). Check a node's declared specialization with `gc_node__type_fits_strict` (generic-built nodes fit only `any` arguments) before trusting its element type.
- **Native GCL bodies.** `greycat build --native` compiles GCL functions into `lib/project/native/` (a library's own with `--lib=<name>`, into `lib/<name>/native/`); at load (`--native_load`, default on) those functions get `has_native_body` and run native code — don't assume a non-`is_native` function is interpreted bytecode.
- **Tensors.** `gc_tensor_t` / `gc_tensor_descriptor_t` (`descriptor.type` is a `gc_tensor_type_t`); `data` survives a reshape to zero elements — test `descriptor.size`. A tensor over caller-owned data (`gc_machine__init_tensor` + proxy) must not be re-shaped. See [api_collections.md](references/api_collections.md).
- **Streams (`gc/stream.h`, not in `greycat.h`).** Appends only fill a buffer (flushed by size / step / reader / clean shutdown); call `gc_stream__flush` before persisting a drain offset.
- **Generic args are covariant (since `270b34068`).** A native that checks `Array<T>` / `Map<K,V>` arguments must not assume an exact match: use `gc_type_desc__generic_arg_fits` / `gc_program_type__fits`, and check writes against the value's own specialization.
- **`@format` in JSON output (since `57512d579`).** To write what `Json::to_string` writes, call `gc_buffer__add_slot_as_json` or set both `options.json` and `options.field_format`; `options.json` alone writes what an RPC answer does. Read `gc_program_type_field_format_t.unit` only with `has_unit`.
- **Embedded libraries are not exported (since `57512d579`).** Link or vendor your own LMDB / miniz / utf8proc; only `gc_*` (and the allocator on Linux) resolve from `bin/greycat`.
- **Map keys.** `gc_map__set` stores object keys uncopied; keys hash with `gc_slot__hash` and compare with `gc__deep_equals` (`int` and `float` of equal value are one key).

## Contents

1. **C API** - Native function implementation, tensor operations, object manipulation, maps, arrays, tables, geospatial, time/date, crypto, buffers, I/O
2. **Standard Library (std)** - GCL runtime features, I/O, collections, and utilities
3. **Plugin Development** - Complete guide to building native plugins with lifecycle hooks, type configuration, and real-world patterns

---

# GreyCat C API

## Core Concepts

**gc_machine_t** - Execution context passed to all native functions. Use to get parameters, set results, report errors, create objects, and access scratch buffers.

**gc_slot_t** - Universal value container (tagged union) holding any GreyCat value: integers, floats, bools, objects, enums, tuples, etc.

**gc_type_t** - Type system enum (8-bit, 28 values, renumbered in 9.0) defining all GreyCat types: null, bool, char, int, float, node variants (node, nodeTime, nodeTimeSet, nodeSet, nodeIndex, nodeIndexSet, nodeList, nodeGeo, nodeGeoSet), geo, time, duration, cubic, static_field, object, block_ref, block_inline, function, undefined, type, field, stringlit, error.

**gc_object_t** - Generic handle for heap-allocated objects. Packed to 128 bits. Every collection type (Array, Map, Table, Tensor, String, Buffer) starts with this as its first member.

## Core Operations

The few patterns below are the trigger-level essentials. **Full runnable examples for every operation** (objects, tensors, arrays, maps, strings, buffers, allocators, logging, introspection) live in the five C-API reference files listed under *Detailed Reference*.

**Parameters & results:**
```c
gc_slot_t p = gc_machine__get_param(ctx, 0);   gc_type_t t = gc_machine__get_param_type(ctx, 0);
u32_t n = gc_machine__get_param_nb(ctx);        gc_slot_t self = gc_machine__this(ctx); // instance methods
gc_machine__set_result(ctx, (gc_slot_t){.i64 = 42}, gc_type_int);
gc_machine__set_result(ctx, (gc_slot_t){.object = obj}, gc_type_object);
gc_object__un_mark(obj, ctx);  // CRITICAL: every object result must be un-marked or it leaks / GC-faults
```

**Enum parameters & results (CRITICAL — #1 native bug).** GCL enum values are **NOT** `gc_type_int`; they are `gc_type_static_field` with the entry position in `.tu32.right` (`.tu32.left` is the enum type offset), never `.i64`. Since 9.0 compare/return positions through nativegen's link-resolved `gc_<mod>_<Enum>_<entry>` variables rather than literals:
```c
// WRONG — always hits the default fallback:  (type == gc_type_int) ? slot.i64 : 0
// CORRECT:
i64_t variant = (gc_machine__get_param_type(ctx, 0) == gc_type_static_field) ? (i64_t) slot.tu32.right : 0;
// Returning MyEnum::variant2:
gc_machine__set_result(ctx, (gc_slot_t){.tu32 = {.left = 0, .right = gc_mymod_MyEnum_variant2}}, gc_type_static_field);
```

**Errors:** `gc_machine__set_runtime_error(ctx, "msg")` / `gc_machine__set_runtime_error_syserr(ctx)` (uses errno); check propagated errors with `if (gc_machine__error(ctx)) return;`.

## Detailed Reference

The C API reference is split by domain — each file below is linked directly (one level deep) and loads on demand.

**[references/api_core.md](references/api_core.md)** — value model, execution context, type system, logging. **Start here.**
- Native C functions with `gc_machine_t` (params, result, errors, `gc_machine__allocator`, `gc_machine__impersonate`, `gc_machine__call_function` via `gc_program_function_t *`, object creation)
- `gc_type_t` / `gc_slot_t` value model, complex c64/c128 arithmetic (`gc/complex.h`), `gc_node__parse`, `gc_error_code_t`
- Program/Type system: linking (`gc_program__link_mod_fn` / `gc_program__link_type_fn`), type configuration, introspection, enum entry resolution + fixed-value enum maps, `.gcp` load/save/check, iterator params, `gc_duration_unit_t`
- Structured logging (`gc/log.h`) and the cross-cutting Conventions & Patterns index

**[references/api_memory_text.md](references/api_memory_text.md)** — memory, buffers, strings, objects
- Memory allocation: per-call, plugin-global, aligned, thread-bound helpers, `gc_alloc__create(bool shared)`, sizing/stats
- Buffer building and binary read/write (varint, zig-zag encoding)
- Heap-allocated immutable strings (`gc_string_t`, allocator-aware constructors)
- Object/field manipulation, type introspection, GC mark/un-mark, serialization; inline field reads (`gc/object_inline.h`)

**[references/api_collections.md](references/api_collections.md)** — array, map, table, tensor, C hash maps
- Array, Map, Table get/set/add operations
- Tensors: `gc_tensor_type_t`, `init_Nd`, get/set/add for i32/i64/f32/f64/c64/c128, descriptor utilities, raw data access, matmul/bias/sum
- `gc_u32_map_t` / `gc_u64_map_t` / `gc_str_map_t` (new in 9.0)

**[references/api_runtime_storage.md](references/api_runtime_storage.md)** — runtime, persistence, graph nodes
- Host/Task management (spawn, cancel, status), periodic scheduler (`gc_scheduler_t`, `gc_periodic_task_t`), plugin-global allocator (`gc_host__allocator` / `gc_host__global_allocator`)
- Storage blocks (attach/detach objects), ABI (allocator-aware, proto=4, `is_static`, truncated-header error, signed `@precision`), file I/O (open/sync), streams (`gc/stream.h`: buffered, `gc_stream__flush`, ndjson/csv), column codecs (`gc/column.h`), resolved env options (incl. metrics / flush / TLS / task retention)
- Node resolution (`gc_node__resolve`, `gc_node__parse`, `gc_node__type_fits` / `_strict`) and direct node-entry read/write (`gc_machine_native__node_get` / `node_set_at` via `gc_node_single_value_t`, released with `gc_node_single_value__clear`); `node_get` takes an `expected_type_id` (`prog->core.nodeTime` / `.nodeGeo` / `.nodeIndex`) and refuses other block types

**[references/api_services.md](references/api_services.md)** — crypto, geo, time, math, util
- Cryptography (SHA-256, HMAC-SHA-256, Base64, Base64URL)
- Geospatial (geohashing, Haversine distance, geo boxes with BIGMIN/LITMAX); Time/Date/Timezone (dtz zone indexes, `GC_DTZ_UTC`, `gc_dtz_time__print` / `parse`)
- Math (WASM shims incl. `fma`, f64 PI/TAU/E/LN2 constants); Utility (Morton codes, hex, number/char parsing, deep equality incl. inline `gc/equals_inline.h`, sorting with allocator)

---

# GreyCat Standard Library (std)

## Module Organization

- **std::core** - Fundamental types (Date, Time, Duration, Tuple, Error, nodes incl. nodeSet / nodeIndexSet / nodeTimeSet / nodeGeoSet, Tensor, geospatial types, enumerations)
- **std::runtime** - Scheduler, Task, Job, Logger, Identity/Security (per-permission grants, tokens), System, ChildProcess, raw HTTP (`runtime::HttpRequest` / `HttpResponse`), Worlds, OpenAPI, MCP
- **std::io** - Text/Binary I/O, CSV, JSON, Url, Email/SMTP, FileWalker, Stream (the HTTP client, XML and S3 live in the `http` / `xml` / `s3` libraries)
- **std::util** - Collections (Queue, Stack, SlidingWindow, TimeWindow), Statistics (Gaussian, Histogram, GaussianProfile), Quantizers (Linear/Log/Custom/Multi), Assert, ProgressTracker, Crypto, Uuid, Random

## Detailed Reference

**File:** [references/standard_library.md](references/standard_library.md)

**Load when working with:**
- Task scheduling and automation (Scheduler with periodicities)
- File I/O operations (CSV, JSON, binary files)
- HTTP integration and REST APIs, webhook handlers (`runtime::HttpRequest` / `HttpResponse`)
- Statistical analysis and data processing
- Identity, security, and authentication
- System operations and logging

**Contains:** Complete documentation for all four standard library modules with code examples, usage patterns, and best practices.

---

# Plugin Development Guide

## Overview

Build native GreyCat plugins in C with proper lifecycle management, type configuration, and thread safety.

## Key Patterns

**Function naming (CRITICAL — must match nativegen):** `gc_<module>_<Type>__<methodName>(gc_machine_t *ctx)`

When GreyCat compiles GCL code with `native` declarations, it auto-generates `nativegen.c` / `nativegen.h`. Those `extern` declarations define the **exact C symbol names** the runtime resolves at dlopen — your C definitions **MUST** match or you get `undefined symbol` errors. Convention:
- Type method: `gc_<gcl_module>_<GclType>__<methodName>` (double underscore before the method)
- Module function: `gc_<gcl_module>__<functionName>` (double underscore before the function)
- `<gcl_module>` is the GCL file's module path; `<GclType>` matches the GCL type (PascalCase); `<methodName>` matches the GCL method (camelCase)

```c
// GCL (module "text_normalizer", type TextNormalizer):
//   native static fn rejoinHyphenatedWords(text: String): String;
// nativegen.h generates:
//   extern void gc_text_normalizer_TextNormalizer__rejoinHyphenatedWords(gc_machine_t *ctx);
// Your C implementation MUST be named exactly:
void gc_text_normalizer_TextNormalizer__rejoinHyphenatedWords(gc_machine_t *ctx) { ... }
```

**Plugin lifecycle:** `link -> lib_start -> [worker_start -> native calls -> worker_stop] -> lib_stop`

**Type configuration:** `gc_program_type__configure(prog, type_id, sizeof(my_struct_t), finalizer)`

**Library hooks:**
```c
gc_program_library__set_lib_hooks(lib, lib_start, lib_stop);
gc_program_library__set_worker_hooks(lib, worker_start, worker_stop);
gc_program_library__set_task_end_hook(lib, task_end);     // optional: end what a task started (gc_task__key)
gc_program_library__set_codegen_hook(lib, lib_codegen);   // optional: `greycat codegen <lang>`
```

## Detailed Reference

**File:** [references/plugin_development.md](references/plugin_development.md)

**Load when:**
- Building a new native plugin from scratch
- Setting up CMake build configuration for .so / .dylib / .dll output
- Implementing nativegen.c/h (symbol resolution, type/function linking)
- Linking module-level native functions (gc_program__link_mod_fn) or type methods (gc_program__link_type_fn)
- Managing library/worker lifecycle hooks
- Wrapping C library handles in GreyCat objects (boxing pattern)
- Implementing thread-safe global state with mutexes
- Mapping GCL enums to C library enums (link-resolved entry variables)
- Using the buffer reuse and tokenization retry patterns
- Implementing conditional logging (gc_machine__log_level / gc_log__enabled)

**Contains:** Complete project structure, CMake configuration, GCL type definitions, nativegen implementation, lifecycle hooks, custom type configuration with finalizers, global state management, memory management patterns, parameter handling (including type checking with gc_object__is_instance_of), result returning, error handling, conditional logging, and a full end-to-end plugin example.
