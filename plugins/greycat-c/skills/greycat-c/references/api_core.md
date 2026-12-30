# GreyCat C SDK — Core: Values, Execution, Type System & Logging

The foundation of native GreyCat development: the value model (`gc_slot_t`/`gc_type_t`), the execution context (`gc_machine_t`), the program/type system, and logging. **Start here.** Include `greycat.h` to pull in the entire SDK (it aggregates every `gc/` header).

_Part of the GreyCat C SDK reference (each file is linked from the skill's SKILL.md). Sibling references: api_core.md · api_memory_text.md · api_collections.md · api_runtime_storage.md · api_services.md._

## Contents

- [gc/type.h — Fundamental Types](#gctype-h)
- [gc/machine.h — Machine (Execution Context)](#gcmachine-h)
- [gc/program.h — Program & Type System](#gcprogram-h)
- [gc/log.h — Logging](#gclog-h)
- [Conventions & Patterns](#conventions--patterns)

---

<a id="gctype-h"></a>
## gc/type.h — Fundamental Types

Defines all primitive type aliases, the GreyCat type system enum, the universal value container (`gc_slot_t`), object headers, complex number types, and SDK visibility macros. This is the foundational header included by all others.

### Primitive Type Aliases

| Alias    | C Type      | Description                |
|----------|-------------|----------------------------|
| `i8_t`   | `int8_t`    | Signed 8-bit integer       |
| `u8_t`   | `uint8_t`   | Unsigned 8-bit integer     |
| `i16_t`  | `int16_t`   | Signed 16-bit integer      |
| `u16_t`  | `uint16_t`  | Unsigned 16-bit integer    |
| `i32_t`  | `int32_t`   | Signed 32-bit integer      |
| `u32_t`  | `uint32_t`  | Unsigned 32-bit integer    |
| `i64_t`  | `int64_t`   | Signed 64-bit integer      |
| `u64_t`  | `uint64_t`  | Unsigned 64-bit integer    |
| `f32_t`  | `float`     | 32-bit IEEE 754 float      |
| `f64_t`  | `double`    | 64-bit IEEE 754 double     |
| `geo_t`  | `u64_t`     | Geospatial hash (encoded lat/lng) |

### Complex Number Types (`gc/complex.h`)

**Moved in 9.0:** `c64_t` / `c128_t` and the `gc_c64__*` / `gc_c128__*` helpers left `gc/type.h` for the new header `gc/complex.h` (included by `greycat.h` and by `gc/tensor.h`; code that included only `gc/type.h` must add it). Definitions unchanged.

```c
typedef struct {
    f64_t r;  // Real part
    f64_t i;  // Imaginary part
} c128_t;  // Complex of two doubles

typedef struct {
    f32_t r;  // Real part
    f32_t i;  // Imaginary part
} c64_t;   // Complex of two floats
```

### Complex Arithmetic Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `gc_c128__add` | `c128_t gc_c128__add(c128_t a, c128_t b)` | Add two complex128 numbers |
| `gc_c128__sub` | `c128_t gc_c128__sub(c128_t a, c128_t b)` | Subtract two complex128 numbers |
| `gc_c128__mul` | `c128_t gc_c128__mul(c128_t a, c128_t b)` | Multiply two complex128 numbers |
| `gc_c128__div` | `c128_t gc_c128__div(c128_t a, c128_t b)` | Divide: `(ac+bd + (bc-ad)i) / (c²+d²)` |
| `gc_c128__addto` | `void gc_c128__addto(c128_t *a, c128_t b)` | In-place add: `a += b` |
| `gc_c128__conj` | `c128_t gc_c128__conj(c128_t a)` | Complex conjugate: `(a+bi)* = a - bi` |
| `gc_c128__arg` | `f64_t gc_c128__arg(c128_t z)` | Argument (angle) of complex number |
| `gc_c128__abs` | `f64_t gc_c128__abs(c128_t z)` | Absolute value (modulus) |
| `gc_c64__add` | `c64_t gc_c64__add(c64_t a, c64_t b)` | Add two complex64 numbers |
| `gc_c64__sub` | `c64_t gc_c64__sub(c64_t a, c64_t b)` | Subtract two complex64 numbers |
| `gc_c64__mul` | `c64_t gc_c64__mul(c64_t a, c64_t b)` | Multiply two complex64 numbers |
| `gc_c64__div` | `c64_t gc_c64__div(c64_t a, c64_t b)` | Divide two complex64 numbers |
| `gc_c64__addto` | `void gc_c64__addto(c64_t *a, c64_t b)` | In-place add: `a += b` |
| `gc_c64__arg` | `f64_t gc_c64__arg(c64_t z)` | Argument (angle) of complex number |
| `gc_c64__abs` | `f64_t gc_c64__abs(c64_t z)` | Absolute value (modulus) |

### Slot Conversion

| Function | Signature | Description |
|----------|-----------|-------------|
| `gc_slot__to_f64` | `f64_t gc_slot__to_f64(gc_slot_t slot, gc_type_t slot_type)` | **New in 9.0 (public).** `slot` as a double: int/time/duration by signed value, char/geo/node by their bits read unsigned, bool as 0/1, null and any other type as 0. |

### Node Reference Parsing

| Function | Signature | Description |
|----------|-----------|-------------|
| `gc_node__parse` | `bool gc_node__parse(const char *str, u32_t str_len, gc_slot_t *value, gc_type_t *value_type)` | Parse a node reference from a string representation. Returns `true` on success. |

### gc_type_t — GreyCat Type Enum

Must fit in 8 bits. Used everywhere a type tag is needed (slot types, serialization, etc.).

**Breaking in 9.0 (renumbered, ABI protocol 4):** `nodeTimeSet` (7), `nodeSet` (8), `nodeIndexSet` (10) and `nodeGeoSet` (13) were inserted among the node tags, so every tag from `gc_type_node_index` on moved up (by 2 to 4). `nodeTimeSet` / `nodeGeoSet` arrived after upstream `24f7110f4` (shifting every tag from `gc_type_node_set` on again) while `GC_ABI_PROTO` stayed 4. Always use the enumerators, never raw numbers; a store/ABI/GCB of protocol 3 (GreyCat 8.4) is refused.

| Value | Name | Description |
|-------|------|-------------|
| 0  | `gc_type_null` | Null value |
| 1  | `gc_type_bool` | Boolean |
| 2  | `gc_type_char` | Character |
| 3  | `gc_type_int` | 64-bit signed integer |
| 4  | `gc_type_float` | 64-bit double-precision float |
| 5  | `gc_type_node` | Graph node reference |
| 6  | `gc_type_node_time` | Time-indexed node reference |
| 7  | `gc_type_node_time_set` | **New in 9.0.** Time-indexed set node (`nodeTimeSet<T>`, a set of values per time) |
| 8  | `gc_type_node_set` | **New in 9.0.** Set node (`nodeSet<V>`) |
| 9  | `gc_type_node_index` | Indexed node reference |
| 10 | `gc_type_node_index_set` | **New in 9.0.** Multimap node (`nodeIndexSet<K, V>`) |
| 11 | `gc_type_node_list` | Node list reference |
| 12 | `gc_type_node_geo` | Geospatially-indexed node reference |
| 13 | `gc_type_node_geo_set` | **New in 9.0.** Geospatially-indexed set node (`nodeGeoSet<T>`, a set of values per point) |
| 14 | `gc_type_geo` | Geospatial hash |
| 15 | `gc_type_time` | Timestamp (microseconds since epoch) |
| 16 | `gc_type_duration` | Duration (microseconds) |
| 17 | `gc_type_cubic` | Cubic interpolation value |
| 18 | `gc_type_static_field` | Static field / enum value (stored as `gc_slot_tuple_u32_t`) |
| 19 | `gc_type_object` | Heap-allocated object pointer |
| 20 | `gc_type_block_ref` | Storage block reference |
| 21 | `gc_type_block_inline` | Inline storage block |
| 22 | `gc_type_function` | Function reference |
| 23 | `gc_type_undefined` | Undefined / unknown type |
| 24 | `gc_type_type` | Type reference |
| 25 | `gc_type_field` | Field reference |
| 26 | `gc_type_stringlit` | String literal (serialization only) |
| 27 | `gc_type_error` | Error (C internal only) |

Helpers (new in 9.0):

| Symbol | Description |
|--------|-------------|
| `GC_TYPE_LAST` | `gc_type_error`, the highest tag: a type byte above it is not a tag. |
| `static inline bool gc_type__is_node(gc_type_t t)` | `t` tags a node handle (`gc_type_node` .. `gc_type_node_geo_set`: node, nodeTime, nodeTimeSet, nodeSet, nodeIndex, nodeIndexSet, nodeList, nodeGeo, nodeGeoSet). |
| `static inline bool gc_type__is_keyed_node(gc_type_t t)` | `t` is `gc_type_node_index`, `gc_type_node_set` or `gc_type_node_index_set` (keyed by any value). |
| `static inline bool gc_type__is_pair_counted(gc_type_t t)` | `t` is `gc_type_node_time_set` or `gc_type_node_geo_set`: the node's tree counts (key, value) pairs rather than keys (each key holds a set of values; blocks keep the pairs below them in `deep_size`, a leaf included). |

### gc_object_t — Object Header

Generic handle for all GreyCat heap objects. Packed to 128 bits (64 + 32 + 32).

```c
typedef struct {
    gc_block_t *block;   // Pointer to the storage block owning this object (NULL if volatile)
    u32_t marks;         // GC mark bits and internal flags
    u32_t type_id;       // Type identifier (offset into the program's type table)
} gc_object_t;
```

Every GreyCat collection and object type (Array, Map, Table, Tensor, String, Buffer, etc.) begins with a `gc_object_t header` as its first field, enabling polymorphic handling through the common header.

### gc_slot_t — Universal Value Container

A tagged union that can hold any GreyCat value. Always paired with a `gc_type_t` discriminator.

```c
typedef struct {
    union {
        u64_t u64;                 // gc_type_geo, gc_type_node, etc.
        bool b;                    // gc_type_bool
        u8_t byte[8];              // Raw byte access
        u32_t u32;                 // 32-bit unsigned
        i64_t i64;                 // gc_type_int, gc_type_time, gc_type_duration
        f64_t f64;                 // gc_type_float
        gc_slot_tuple_u32_t tu32;  // gc_type_static_field (enum: .left=type, .right=value)
        gc_object_t *object;       // gc_type_object (String, Array, Map, Tensor, etc.)
    };
} gc_slot_t;
```

> **Breaking in 8.2: field order changed.** `u64` is now the *first* union member (previously `b` was first), to stop a non-designated initializer from silently truncating through `bool`. Always use a designated initializer (`(gc_slot_t){.i64 = x}`, `(gc_slot_t){.object = p}`, as every example in this doc does) — code relying on positional `(gc_slot_t){x}` now targets `.u64` instead of `.b`. Zero-initialization (`(gc_slot_t){0}` / `= {0}`) is unaffected either way, since it zeroes the whole union.

### gc_slot_tuple_u32_t — Enum / Static Field Pair

```c
typedef struct {
    u32_t left;   // Type offset (identifies the enum type)
    u32_t right;  // Value offset (identifies the enum value within the type)
} gc_slot_tuple_u32_t;
```

### gc_f32_conv_t — Float/Uint32 Conversion Union

Conversion union for reinterpreting `f32` as `u32` (and vice versa) without aliasing violations:

```c
typedef union gc_f32_conv_t_ {
    f32_t f;  // Float interpretation
    u32_t u;  // Unsigned integer interpretation
} gc_f32_conv_t;
```

### Compiler / Visibility Macros

| Macro | Description |
|-------|-------------|
| `gc_sdk` | DLL export/import or `__attribute__((visibility("default")))`. Marks functions as part of the public SDK. |
| `gc_noinline` | **New in 8.4.** `__declspec(noinline)` (MSVC) or `__attribute__((noinline))`. Keeps a cold-branch function out of its callers so its frame does not burden a hot one. |
| `gc_unused` | `__attribute__((unused))` — suppresses unused variable warnings |
| `gc_fallthrough` | `__attribute__((fallthrough))` — marks intentional switch fallthrough |
| `likely(x)` | `__builtin_expect((x), 1)` — branch prediction hint (likely true) |
| `unlikely(x)` | `__builtin_expect((x), 0)` — branch prediction hint (likely false) |

### Well-Known Core Type IDs (`prog->core`, per program)

Core type ids differ from one program to the next, so they live in `gc_program_t.core` (a `gc_program_core_types_t`, declared in `gc/program.h`), filled once per program by `gc_program__resolve_core_types` (called by `gc_program__create_from_abi`, the compiler, and the runtime when it links std). Read them through the program: `gc_machine__program(ctx)->core.Array`. (The old process-wide `gc_core_any` / `gc_core_Array` / ... globals were removed in 8.4.)

```c
typedef struct gc_program_core_types {
    u32_t any;
    // New in 9.0: primitive / node types (a C keyword takes a trailing `_`)
    u32_t null, bool_, char_, int_, float_;
    u32_t node, nodeTime, nodeTimeSet, nodeIndex, nodeSet, nodeIndexSet, nodeList, nodeGeo, nodeGeoSet;
    u32_t geo, time, duration, function, type, field;
    // Collections
    u32_t String, Buffer, Array, Tuple, Map, Table, Tensor;
    u32_t TensorType;   // enum type for tensor element types
    u32_t DurationUnit; // New in 9.0; 0 if undeclared (resolve does not fail on it)
    u32_t TimeZone;     // New in 9.0; 0 if undeclared (resolve does not fail on it)
} gc_program_core_types_t;   // each 0 until resolved, or if the program doesn't declare the type
```

Name macros (`gc/program.h`): `GC_CORE_MODULE_NAME` (`"core"`) and one `GC_CORE_TYPE_NAME_<name>` per field (the bare type name string): `_any`, and new in 9.0 `_null`, `_bool`, `_char`, `_int`, `_float`, `_node`, `_nodeTime`, `_nodeTimeSet`, `_nodeIndex`, `_nodeSet`, `_nodeIndexSet`, `_nodeList`, `_nodeGeo`, `_nodeGeoSet`, `_geo`, `_time`, `_duration`, `_function`, `_type`, `_field`, `_DurationUnit`, `_TimeZone`; plus `_String`, `_Buffer`, `_Array`, `_Tuple`, `_Map`, `_Table`, `_Tensor`, `_TensorType`.

`gc/type.h` does not include `<stddef.h>` — include it yourself for `size_t` / `NULL` / `offsetof`.

### Usage Examples

The entire section above is reference tables and struct layouts; none of the declarations have a runnable snippet. The examples below are grounded in real runtime call sites.

#### Parsing a node reference from a string (`gc_node__parse`)

`gc_node__parse` inspects the trailing suffix of a string (e.g. a `node`/`nodeTime`/`nodeIndex` literal) and, on success, writes the decoded handle into `*value` and the concrete tag into `*value_type`. Mirrors how the JSON reader resolves a stringified node into a slot (`src/std/io/json_reader.c:2162`).

```c
// Resolve a stringified node reference into a typed slot.
gc_slot_t value;
gc_type_t value_type;
if (gc_node__parse(buf.data, buf.size, &value, &value_type)) {
    if (value_type == gc_type_node) {
        // value.u64 now holds the node handle
        gc_machine__set_result(ctx, value, value_type);
        return true;
    }
}
// Parse failed: fall back to undefined.
value.object = NULL;
value_type = gc_type_undefined;
```

#### Dispatching on a built-in type id (`prog->core`)

`prog->core` holds the ids of the built-in types for the current program and lets native code branch on the concrete built-in type of an object. This is how the JSON reader routes an object's `type_id` to the right parser.

```c
const gc_program_t *prog = gc_machine__program(ctx);
const u32_t type_id = target_type_id;
const gc_program_type_t *type = gc_program__get_program_type(prog, type_id);

if (type_id == prog->core.String) {
    return parse_string(ctx);
}
if (type_id == prog->core.Map || gc_program_type__get_generic_id(type) == prog->core.Map) {
    return parse_map(ctx);            // raw Map or typed Map<K,V>
}
if (type_id == prog->core.Array || gc_program_type__get_generic_id(type) == prog->core.Array) {
    return parse_array(ctx);          // raw Array or typed Array<T>
}
if (type_id == prog->core.Tensor) {
    return parse_tensor(ctx);
}
```

When you allocate a built-in collection directly, pass the corresponding `prog->core` id as the type id:

```c
// Create a fresh Array object.
gc_array_t *arr = (gc_array_t *) gc_machine__create_object(ctx, gc_machine__program(ctx)->core.Array);
```

#### Reading and tagging values through `gc_slot_t` / `gc_type_t`

A value is always a `(gc_slot_t, gc_type_t)` pair: the slot is an untyped union and the type tag tells you which member is live. Always set the result slot together with its tag.

```c
// Return a 64-bit integer result.
gc_machine__set_result(ctx, (gc_slot_t) {.i64 = 42}, gc_type_int);

// Return a heap object (String/Array/Tensor/...): the .object member is live.
gc_machine__set_result(ctx, (gc_slot_t) {.object = (gc_object_t *) destination}, gc_type_object);

// Read an argument back out, switching on its tag.
gc_slot_t arg = gc_machine__this(ctx);
switch (value_type) {
    case gc_type_bool:   use_bool(arg.b);            break;
    case gc_type_int:    // also gc_type_time / gc_type_duration
                         use_int(arg.i64);           break;
    case gc_type_float:  use_double(arg.f64);        break;
    case gc_type_geo:    use_geo((geo_t) arg.u64);   break;
    case gc_type_object: use_object(arg.object);     break;
    default:             break;
}
```

For an enum / static-field value the live union member is `tu32` (`gc_slot_tuple_u32_t`), where `.left` identifies the enum type and `.right` the value within it:

```c
gc_slot_t enum_val = gc_machine__this(ctx);   // value_type == gc_type_static_field
u32_t enum_type_offset = enum_val.tu32.left;
u32_t enum_value_offset = enum_val.tu32.right;
```

#### Complex arithmetic (`gc_c128__*`, `gc_c64__*`, `gc/complex.h`)

`gc_c128__abs` and `gc_c128__arg` are used to derive magnitude and phase when converting complex tensors to real ones (`src/std/core/tensor.c:1329`, `tensor.c:1360`). Combine the conjugate/divide/add helpers for higher-level math.

```c
// Magnitude tensor: |z| for every complex128 element (tensor.c:1329).
c128_t *src = (c128_t *) source->data;
f64_t  *dst = (f64_t *)  destination->data;
for (i64_t i = 0; i < source->descriptor.size; i++) {
    dst[i] = gc_c128__abs(src[i]);            // hypot(z.r, z.i)
}

// Phase tensor in degrees: arg(z) * 180/pi (tensor.c:1360).
for (i64_t i = 0; i < source->descriptor.size; i++) {
    dst[i] = gc_c128__arg(src[i]) * (180.0 / M_PI);   // atan2(z.i, z.r)
}
```

```c
// Building up a complex accumulator with the arithmetic helpers.
c128_t a = {.r = 1.0, .i = 2.0};
c128_t b = {.r = 3.0, .i = -1.0};

c128_t prod = gc_c128__mul(a, b);             // (a*b)
c128_t quot = gc_c128__div(prod, b);          // back to ~a
c128_t cj   = gc_c128__conj(a);               // (1 - 2i)

c128_t acc = {0};
gc_c128__addto(&acc, prod);                   // acc += prod (in place)
gc_c128__addto(&acc, gc_c128__sub(a, b));     // acc += (a - b)

// The c64 (two f32) variants mirror the c128 API.
c64_t s = gc_c64__add((c64_t){.r = 0.5f, .i = 0.5f}, (c64_t){.r = 0.5f, .i = -0.5f});
f64_t mag = gc_c64__abs(s);                   // hypotf-based modulus
f64_t ang = gc_c64__arg(s);                   // phase in radians
```

#### Branch hints (`likely` / `unlikely`)

```c
// Hint the optimizer toward the common (success) path.
if (unlikely(value_type == gc_type_error)) {
    gc_machine__set_runtime_error(ctx, "unexpected error value");
    return;
}
if (likely(value_type == gc_type_object)) {
    process(value.object);
}
```


---

<a id="gcmachine-h"></a>
## gc/machine.h — Machine (Execution Context)

The `gc_machine_t` is the execution context passed to all native functions. It provides access to function parameters, result setting, error reporting, program introspection, and object creation.

### Context Type

```c
typedef struct {
    const gc_program_t *prog;
    gc_allocator_t *allocator;  // Per-call allocator (see gc/alloc.h)
    bool flattening;            // Internal: set while the machine is flattening (serializing) a value graph
    // New (upstream a01c7a47a), internal to the decoder:
    bool outside;               // The bytes being decoded were not written by the store, and are checked
    u16_t outside_depth;        // While `outside`: levels of objects that may still open
    u32_t outside_elements;     // While `outside`: elements the containers may still hold, all together
} gc_ctx_t;
```

> `gc_machine_t` begins with this layout. Inside any native function, `((gc_ctx_t *)ctx)->allocator` (or `gc_machine__allocator(ctx)`) is the allocator to use for per-call scratch memory.

### Error Codes (`gc_error_code_t`) — new in 9.0

The machine status (`ctx->err`) and the CLI exit status are now a C-only enum in `gc/machine.h`. **Breaking:** GCL's `ErrorCode` enum was removed from std (GCL never sees these values), and the numbering changed (`timeout` 6 → 3, `forbidden` 7 → 4, `runtime_error` 8 → 5).

```c
typedef enum gc_error_code {
    gc_error_code_none = 0,
    gc_error_code_interrupted = 1,   // cancelled task, stop request, Ctrl-C
    gc_error_code_await = 2,         // suspended in an `await`, resumed once its jobs are done
    gc_error_code_timeout = 3,       // request or task ran out of time
    gc_error_code_forbidden = 4,     // caller lacks a permission
    gc_error_code_runtime_error = 5, // any other error (GCL throw or native)
} gc_error_code_t;
```

### Functions

#### Lifecycle

| Function | Signature | Description |
|----------|-----------|-------------|
| `gc_machine__create` | `gc_machine_t *gc_machine__create(gc_host_t *host, gc_allocator_t *allocator, u64_t cache_size)` | **New in 8.3**, promoted from internal to public API. Allocate and initialize a standalone `gc_machine_t` bound to `host`, for code that needs a machine context outside the one a native function receives from the host — e.g. a per-thread machine in a request-handling loop (`src/server/http_thread.c`). `cache_size` sizes its private object cache. |
| `gc_machine__destroy` | `void gc_machine__destroy(gc_machine_t *ctx)` | **New in 8.3.** Tear down and free a `gc_machine_t` created with `gc_machine__create`. Do not call this on the machine a native function receives as `ctx` — the host owns that one. |

#### Parameter Access

| Function | Signature | Description |
|----------|-----------|-------------|
| `gc_machine__get_param` | `gc_slot_t gc_machine__get_param(const gc_machine_t *ctx, u32_t offset)` | Get a function parameter value by its 0-based index |
| `gc_machine__get_param_type` | `gc_type_t gc_machine__get_param_type(const gc_machine_t *ctx, u32_t offset)` | Get the type of a function parameter |
| `gc_machine__get_param_nb` | `u32_t gc_machine__get_param_nb(const gc_machine_t *ctx)` | Get the number of parameters passed |
| `gc_machine__this` | `gc_slot_t gc_machine__this(gc_machine_t *self)` | Get the `this` (self) object for instance methods |
| `gc_machine__this_type` | `gc_type_t gc_machine__this_type(gc_machine_t *self)` | **New in 8.2.** Type tag of the receiver `gc_machine__this` returns — the counterpart to `gc_machine__get_param_type`. Returns `gc_type_undefined` when the current frame has no receiver (a module-level function), which is also the case where `gc_machine__this` must not be called. |

#### Result & Return

| Function | Signature | Description |
|----------|-----------|-------------|
| `gc_machine__set_result` | `void gc_machine__set_result(gc_machine_t *self, gc_slot_t slot, gc_type_t slot_type)` | Set the return value of the native function |
| `gc_machine__return_type` | `u32_t gc_machine__return_type(gc_machine_t *self)` | Get the declared return type descriptor |
| `gc_machine__create_return_type_object` | `gc_object_t *gc_machine__create_return_type_object(gc_machine_t *ctx)` | Create a new object matching the declared return type |

#### Error Handling

| Function | Signature | Description |
|----------|-----------|-------------|
| `gc_machine__set_runtime_error` | `void gc_machine__set_runtime_error(gc_machine_t *ctx, const char *msg)` | Report a runtime error with a custom message |
| `gc_machine__set_runtime_error_syserr` | `void gc_machine__set_runtime_error_syserr(gc_machine_t *ctx)` | Report a runtime error using the current system `errno` |
| `gc_machine__error` | `bool gc_machine__error(gc_machine_t *ctx)` | Check if an error has occurred |
| `gc_machine__error_buffer` | `gc_buffer_t *gc_machine__error_buffer(gc_machine_t *ctx)` | Get the error message buffer for custom error building |

#### Program, Allocator & Object

| Function | Signature | Description |
|----------|-----------|-------------|
| `gc_machine__program` | `const gc_program_t *gc_machine__program(const gc_machine_t *ctx)` | Get the program associated with this machine |
| `gc_machine__allocator` | `gc_allocator_t *gc_machine__allocator(gc_machine_t *ctx)` | Get the per-call allocator for scratch memory (equivalent to `((gc_ctx_t *)ctx)->allocator`). |
| `gc_machine__create_object` | `gc_object_t *gc_machine__create_object(const gc_machine_t *ctx, u32_t object_type_code)` | Create a new object of a specific type by type ID |
| `gc_machine__get_buffer` | `gc_buffer_t *gc_machine__get_buffer(gc_machine_t *ctx)` | Get a reusable scratch buffer (worker-local) |
| `gc_machine__current_fn_off` | `u32_t gc_machine__current_fn_off(gc_machine_t *ctx)` | Get the current function's offset in the program |
| `gc_machine__get_host` | `gc_host_t *gc_machine__get_host(gc_machine_t *ctx)` | Get the host managing this machine |
| `gc_machine__log_level` | `gc_log_level_t gc_machine__log_level(gc_machine_t *ctx)` | Get the current log level (proxy to `gc_log__level`). |
| `gc_machine__impersonate` | `void gc_machine__impersonate(gc_machine_t *ctx, u32_t user_id)` | Switch the machine's effective user id for permission-aware calls. |

#### Advanced

| Function | Signature | Description |
|----------|-----------|-------------|
| `gc_machine__call_function` | `bool gc_machine__call_function(gc_machine_t *ctx, const gc_program_function_t *fn, gc_slot_t self, gc_type_t self_type, const gc_slot_t *params, const gc_type_t *params_type, u32_t nb_params, gc_slot_t *marked_res, gc_type_t *marked_res_type)` | Synchronously invoke `fn` (native or bytecode) from a C context with the given `self` and `params`. Always writes the result through `*marked_res` / `*marked_res_type`; the bool return is the Result<T, E> Ok/Err discriminator. On failure `*marked_res` is an `Error` object (type `gc_core_Error`) and `*marked_res_type` is `gc_type_object`; in both branches `ctx`'s error state is left clean. The caller owns one mark on `*marked_res` when it is an object and must call `gc_object__un_mark` when done. |
| `gc_machine__push_function` | `void gc_machine__push_function(gc_machine_t *ctx, const gc_program_function_t *fn, gc_slot_t self, gc_type_t self_type, const gc_task_t *task)` | Push a function frame onto the execution stack |
| `gc_machine__load` | `gc_type_t gc_machine__load(const gc_machine_t *ctx, char *data, u32_t len, gc_slot_t *value)` | Deserialize one value (format of `gc_slot__save`: type byte + value) from raw bytes, **checked** (upstream `a01c7a47a`): `gc_type_error` on truncated or inconsistent input, a value nested more than 512 levels, or one that does not fit the types it declares; `gc_type_null` for an unresolved function reference. Bytes past the value are ignored. An object comes back with one mark the caller owns. The decoder to use for untrusted bytes. |
| `gc_machine__lru_add` | `void gc_machine__lru_add(gc_machine_t *ctx, gc_block_t *page)` | Add a block to the LRU cache (exported with `gc_sdk` since upstream `a01c7a47a`) |

### Usage Examples

#### Canonical native function: read `this`, set a result

Every native function receives `gc_machine_t *ctx`. The common shape is: read the receiver via `gc_machine__this`, do the work, then publish the return value with `gc_machine__set_result`. Object results are created marked, set into the slot, then un-marked by the native (the machine took its own reference inside `set_result`).

```c
// Native impl of MyText::to_string (GCL module "mymod")
void gc_mymod_MyText__to_string(gc_machine_t *ctx) {
    const gc_object_t *self = gc_machine__this(ctx).object;

    // get_buffer returns a reusable worker-local scratch buffer; clear before use
    gc_buffer_t *buf = gc_machine__get_buffer(ctx);
    gc_buffer__clear(buf);

    gc_type_t stub;
    const gc_array_t *codepoints =
        (gc_array_t *) gc_object__get_at(self, gc_mymod_MyText_codepoints, &stub, ctx).object;
    for (u32_t i = 0; i < codepoints->size; i++) {
        gc_slot_t value = {0};
        gc_type_t value_type = gc_type_null;
        gc_array__get_slot(codepoints, i, &value, &value_type);
        gc_buffer__add(buf, value, value_type, ((gc_ctx_t *) ctx)->prog);
    }

    gc_string_t *str = gc_string__create_from(buf->data, buf->size, ctx);
    gc_machine__set_result(ctx, (gc_slot_t) {.object = (gc_object_t *) str}, gc_type_object);
    gc_object__un_mark((gc_object_t *) str, ctx); // machine holds its own ref now
}
```

For a primitive result, set the slot inline with no marking needed:

```c
// Native returning a primitive bool result
void mylib_node_remove(gc_machine_t *ctx) {
    const u64_t node_ref = gc_machine__this(ctx).u64;
    bool removed = do_remove(node_ref, ctx);
    gc_machine__set_result(ctx, (gc_slot_t) {.b = removed}, gc_type_bool);
}
```

#### Reading parameters by offset (with type and arity)

Parameters are addressed by 0-based offset. `get_param` returns the raw slot, `get_param_type` its dynamic type, and `get_param_nb` the count actually passed (useful for variadic / optional-argument natives).

```c
void mylib_concat(gc_machine_t *ctx) {
    u32_t argc = gc_machine__get_param_nb(ctx);
    if (argc < 1) {
        gc_machine__set_runtime_error(ctx, "expected at least one argument");
        return;
    }

    for (u32_t i = 0; i < argc; i++) {
        gc_slot_t arg      = gc_machine__get_param(ctx, i);
        gc_type_t arg_type = gc_machine__get_param_type(ctx, i);
        if (arg_type != gc_type_object) {
            gc_machine__set_runtime_error(ctx, "argument must be a String");
            return;
        }
        process((gc_string_t *) arg.object);
    }
}
```

#### Error reporting: custom message vs. system errno

Use `gc_machine__set_runtime_error` for a domain message; use `gc_machine__set_runtime_error_syserr` after a failing syscall so the raised error carries the current `errno` text. After signalling, `return` immediately — do not also set a result.

```c
// Grounded in src/std/io/io.c / src/std/io/reader.c
int fp = open(path, flags, 0666);
if (fp == -1) {
    gc_machine__set_runtime_error_syserr(ctx); // formats from errno
    return;
}
// ... later, on a logical (non-syscall) failure:
if (!parse_ok) {
    gc_machine__set_runtime_error(ctx, "malformed input");
    return;
}
```

`gc_machine__error` lets long-running loops bail out as soon as an error has been latched (e.g. a callback raised), and `gc_machine__error_buffer` exposes the raw message buffer when you need to build an error string incrementally:

```c
// Grounded in src/std/io/csv_reader.c
while (read_next_row(reader, ctx)) {
    if (gc_machine__error(ctx)) {
        break; // a nested native/callback already raised; stop and propagate
    }
}
```

#### Creating a typed return object

When a native declares an object return type, `gc_machine__create_return_type_object` allocates an instance of exactly that declared type; `gc_machine__create_object` allocates a specific type by its type id (e.g. resolved from the function's `return_type_desc`). Both return a marked object you must un-mark after handing it to `set_result`.

```c
// Native that allocates and returns a user Tuple{x, y} object (module "mymod")
const gc_program_function_t *fn = current_function(ctx);
u32_t tuple_type_id = gc_type_desc__to_type_id(fn->return_type_desc);
gc_object_t *tuple = gc_machine__create_object(ctx, tuple_type_id);

gc_object__set_at(tuple, gc_mymod_Tuple_x, (gc_slot_t) {.u64 = key},  gc_type_geo, ctx);
gc_object__set_at(tuple, gc_mymod_Tuple_y, val_slot, val_type, ctx);

gc_machine__set_result(ctx, (gc_slot_t) {.object = tuple}, gc_type_object);
gc_object__un_mark(tuple, ctx);
```

#### Per-call allocator for scratch memory

`gc_machine__allocator(ctx)` is the per-call allocator (identical to `((gc_ctx_t *) ctx)->allocator`). Use it for temporary buffers scoped to a single native invocation.

```c
gc_allocator_t *alloc = gc_machine__allocator(ctx);
double *scratch = gc_alloc__malloc(alloc, n * sizeof(double));
// ... use scratch for the duration of this call ...
gc_alloc__free(alloc, scratch, n * sizeof(double)); // size is mandatory on free
```

#### Impersonation for permission-aware work

`gc_machine__impersonate` switches the machine's effective user id. After authenticating a login, switch to that user; `impersonate(ctx, 0)` resets to the anonymous/system identity (logout).

```c
// GCL: type Auth in module "myauth" with `native fn login(); native fn logout();`
void gc_myauth_Auth__login(gc_machine_t *ctx) {
    u32_t user_id = 0;
    if (!check_password(ctx, &user_id)) {     // your auth check fills user_id
        gc_machine__set_runtime_error(ctx, "login rejected");
        return;
    }
    gc_machine__impersonate(ctx, user_id); // subsequent calls run as this user
    // ... emit a session token as the result ...
}

void gc_myauth_Auth__logout(gc_machine_t *ctx) {
    gc_machine__impersonate(ctx, 0); // back to anonymous
}
```

#### Synchronously invoking a GreyCat function from C

`gc_machine__call_function` runs a bytecode or native `fn` and always writes the outcome through `*marked_res` / `*marked_res_type`. The bool return is the `Result<T,E>` discriminator: `true` = normal return, `false` = the callee raised and `*marked_res` is a synthesized `gc_core_Error` object. In both cases `ctx`'s error state is left clean, so you decide whether to swallow or propagate. When the result is an object you own one mark and must un-mark it.

```c
gc_slot_t  res;
gc_type_t  res_type;
gc_slot_t  params[1]      = { {.i64 = 42} };
gc_type_t  params_type[1] = { gc_type_int };

bool ok = gc_machine__call_function(ctx, fn,
                                    self, self_type,
                                    params, params_type, 1,
                                    &res, &res_type);
if (!ok) {
    // res is a gc_core_Error object (res_type == gc_type_object); propagate it
    gc_machine__set_runtime_error(ctx, "callee failed");
    if (res_type == gc_type_object) {
        gc_object__un_mark(res.object, ctx);
    }
    return;
}
// success: consume res, then release our mark if it is an object
if (res_type == gc_type_object) {
    gc_object__un_mark(res.object, ctx);
}
```

#### Deserializing a slot from raw bytes

`gc_machine__load` decodes one value from a binary buffer into `*value` and returns its type.

```c
// Grounded in core/src/machine.c / src/store/zone.c
gc_slot_t value;
gc_type_t value_type = gc_machine__load(ctx, data, len, &value);
if (value_type == gc_type_error) {
    return;   // truncated, inconsistent, too deep, or not fitting its declared types
}
if (value_type == gc_type_object) {
    use_object(value.object);
    gc_object__un_mark(value.object, ctx);
}
```


---

<a id="gcprogram-h"></a>
## gc/program.h — Program & Type System

The program is the compiled representation of a GreyCat project. It contains all types, functions, modules, symbols, opcodes, and the ABI. This header defines the full program structure, the type system, the bytecode opcodes, and lookup/resolution functions.

### Key Structures

#### gc_program_t

The top-level compiled program:

```c
struct gc_program {
    gc_abi_t *abi;                                // Application Binary Interface
    gc_allocator_t *allocator;                    // Allocator owning program tables
    struct { ... } symbols;                       // Symbol table (interned strings); `.map` is a gc_str_map_t (9.0), look up with gc_program__resolve_symbol
    gc_buffer_t fragments;                        // String fragments for doc comments, paths, etc.
    struct { ... } libraries;                     // Loaded native libraries
    struct { ... } modules;                       // Module table with map (gc_u32_map_t since 9.0)
    struct { ... } permissions;                   // Permission definitions
    struct { ... } roles;                         // Role definitions
    struct { ... } expose_names;                  // Exposed API name mappings
    gc_program_type_table_t types;                // All types
    gc_program_function_table_t functions;        // All functions
    struct { ... } ops;                           // Bytecode operations and source maps
    gc_program_specialized_type_table_t s_types;  // Specialized (generic) types
    gc_block_t stub;                              // Stub block for volatile objects
    gc_program_generic_type_table_t generic_types; // Generic operands per fn (literals, `is T` / `as T`, generic calls), sorted by (fn_off, idx), each fn's entries contiguous from its generic_types_off
    gc_program_core_types_t core;                 // Per-program core type ids, see gc_program__resolve_core_types
    struct {                                      // New in 9.0: enums whose values are fixed C values
        gc_program_enum_map_t tensor_type;        //   TensorType  <-> gc_tensor_type_t
        gc_program_enum_map_t duration_unit;      //   DurationUnit <-> gc_duration_unit_t
        gc_program_enum_map_t time_zone;          //   TimeZone    <-> dtz zone index (gc/time.h)
        gc_program_enum_map_t float_precision;    //   FloatPrecision entry -> precision step (0 = p1 .. 10 = p10000000000), filled by the std link
    } enums;
    // New (upstream a01c7a47a), appended so earlier offsets do not move. Internal to compiled (`--native`) code:
    struct { void *fns; const gc_program_op_t **b; u32_t size; } native;  // Compiled bodies installed, by function offset
    u32_t ops_own_size;                           // Ops of the program itself, compiled-function skeletons left out: read with gc_program__own_ops
    struct { gc_program_header_fn_t *data; u32_t size; u32_t capacity; } header_fns;       // {fn_off, lib, index}: functions of header libraries
    struct { gc_program_header_copy_t *data; u32_t size; u32_t capacity; } header_copies;  // {copy, of, binding, self}: generic copies the compile made
};

/// New in 9.0. Converts the entries of one enum to the fixed C values it stands for, and back, BY ENTRY NAME
/// (built in gc_program__resolve_core_types, or by gc_program_enum_map__from_entries), so it follows the program's
/// order (the store's after an upgrade). UINT32_MAX where the other side has no counterpart; sizes 0 when the
/// program does not declare the enum.
typedef struct gc_program_enum_map {
    u32_t type_id;
    u32_t *to_fixed;       // one slot per entry of the program's enum
    u32_t to_fixed_size;
    u32_t *to_entry;       // one slot per fixed value
    u32_t to_entry_size;
} gc_program_enum_map_t;

/// A generic operand of the body of fn `fn_off`, its `idx`-th: `type_desc` is the type `s_type_off` names, `T` resolved
/// for a fn bound to a type (a copy of the fn for a specialization or for a binding of its own `T`), erased for the
/// generic fn itself. A `Foo<T> {}` literal builds it (push_obj_g, push_node_g), `is T` / `as T` test against it
/// (is_g, cast_g). A call of a generic fn binds its `T` to it, and `callee` is the fn the call runs (load_fn_g).
typedef struct gc_program_generic_type {
    u32_t fn_off;
    u32_t idx;
    u32_t s_type_off;
    u32_t type_desc;
    u32_t callee;          // New (upstream 57512d579): the copy of the generic fn for that binding, or the generic fn
                           // itself when the binding is erased; 0 for the rows that are not calls
} gc_program_generic_type_t;

typedef struct gc_program_generic_type_table {
    gc_program_generic_type_t *data;
    u32_t size;
    u32_t capacity;
} gc_program_generic_type_table_t;
```

#### gc_object_type_t

Runtime type descriptor for object types:

```c
typedef struct gc_object_type {
    u32_t id;            // Type ID
    u32_t generic_id;    // Generic type ID (for Array<T>, Map<K,V>, etc.)
    u32_t symbol;        // Symbol offset (name)
    u32_t mod;           // Module offset
    struct {
        bool is_enum;             // Enum type
        bool is_abstract;         // Cannot be instantiated directly
        bool is_native;           // Has C native implementation
        bool is_private;          // Not accessible outside its module
        bool is_hidden;           // Type was removed but instances may still exist in storage
        bool is_volatile;         // Not persisted to storage
        bool is_object_container; // Can contain child objects
        bool is_global;           // Global singleton
    } flags;
    gc_object_type_foreach_slots_t *foreach_slots;  // GC slot traversal callback
    gc_object_type_load_t *load;                    // Deserialization callback
    gc_object_type_save_t *save;                    // Serialization callback
    gc_object_type_to_string_t *to_string;          // String representation callback
    gc_object_type_bytes_t *bytes;                  // New (upstream 57512d579): size estimate callback; nullptr = objects of the
                                                    // type count nothing, as those of every GCL type
    gc_type_t type;                                 // Primitive type tag
} gc_object_type_t;
```

#### gc_program_type_t

Extended type information (wraps `gc_object_type_t`):

```c
struct gc_program_type {
    gc_object_type_t header;       // Runtime type info
    struct { ... } fields;         // Instance fields (gc_u32_map_t map + table; table has nb_any / nb_nullable counters)
    struct { ... } static_fields;  // Static fields (enum values, constants; table + gc_u32_map_t map)
    struct { ... } functions;      // Methods (gc_u32_map_t map + offset table)
    u32_t g1, g2;                  // Generic type parameters
    u32_t super_type;              // Parent type offset
    u32_t super_type_s_type_off;   // Super type specialized type offset
    u32_t companion_type;          // Companion type offset
    u32_t super_types[GC_PROGRAM_INHERITANCE_MAX_DEPTH];  // Nearest ancestors first (8 slots); deeper chains continue via super_type
    u32_t abi_type;                // ABI type ID
    u32_t binary_size;             // Binary serialization size
    u32_t binary_data_off;         // Offset for binary data fields
    u32_t binary_any_types_off;    // Offset for binary any-type fields
    u32_t binary_nullable_off;     // Offset for binary nullable bitset
    u32_t binary_nullable_len;     // Length of nullable bitset in bytes
    gc_object_type_native_finalize_t *native_finalizer;  // C destructor
};
```

#### gc_program_function_t

Function descriptor:

```c
/// Display name of a lambda, which is compiled without a name.
#define GC_PROGRAM_LAMBDA_NAME "<lambda>"   // New in 8.4

struct gc_program_function {
    u32_t name_off;                 // Symbol offset for the function name. 0 is NOT a symbol to resolve:
                                    // it marks a lambda, and the reserved function slot 0 that native
                                    // trampoline frames point to (use GC_PROGRAM_LAMBDA_NAME for display)
    u32_t type_off;                 // Owning type offset (0 for module-level functions)
    u32_t mod_off;                  // Module offset
    u32_t op_off;                   // Bytecode start offset
    u32_t type_local_off;           // Type-local function offset
    u32_t generic_type_symb;        // Generic type symbol
    u32_t doc_comment_fragment_off; // Documentation comment fragment offset
    u32_t return_type_desc;         // Return type descriptor
    u32_t return_s_type_off;        // Return specialized type offset
    u32_t expose_rename_off;        // Exposed name override symbol offset
    u8_t nb_params;                 // Number of parameters
    // 9.0: the flags are one-bit fields (cannot take their address)
    bool is_static : 1;             // Static method
    bool is_native : 1;             // Implemented in C
    bool is_private : 1;            // Private visibility
    bool is_reserved : 1;           // Reserved/internal function
    bool is_exposed : 1;            // Exposed via HTTP (@expose annotation)
    bool is_test : 1;               // Test function
    bool is_abstract : 1;           // Abstract method
    bool takes_http_request : 1;    // New in 9.0: exposed fn whose only param is a non-null runtime::HttpRequest
                                    // (server fills it from the request instead of binding args)
    bool returns_http_response : 1; // New in 9.0: declared return type runtime::HttpResponse (nullable or not);
                                    // the server writes the response it returns
    bool has_native_body : 1;       // New (upstream 9bafd68ea): a GCL function a native library (`greycat build --native`)
                                    // gave a body: its frames run that body. Set when the library is installed.
    bool is_erased : 1;             // New (upstream a01c7a47a): a generic body no call may run a copy of, whose `T` is always `any?`
    bool is_header : 1;             // New (upstream a01c7a47a): declared `native fn` in the header of a library (lib/<name>/native/),
                                    // its body comes from the compiled file of that library
    // (`is_raw` / `@raw` was REMOVED in 9.0 — return runtime::HttpResponse instead)
    u64_t permissions_mask;         // Required permissions bitmask
    gc_program_src_id_t source;     // Source location
    gc_program_function_body_t *body;  // Native function pointer (NULL for GCL functions)
    u32_t params_type_desc[GC_ABI_FUNCTION_MAX_PARAMS];   // Parameter type descriptors
    u32_t params_s_type_off[GC_ABI_FUNCTION_MAX_PARAMS];  // Parameter specialized type offsets
    u32_t signature_symbols[GC_ABI_FUNCTION_MAX_PARAMS];  // Parameter name symbols
    u32_t tags[gc_compiler_tags_max];                     // Compiler tags (max 2)
    u32_t generic_types_off;        // Slice of gc_program_t.generic_types the body's `_g` ops index: types its `Foo<T> {}` literals build,
                                    // types its `is T` / `as T` name, functions its generic calls run
    u32_t nb_generic_types;         // Number of entries in that slice (new)
};
```

#### gc_program_type_field_t

Field descriptor for a type's instance fields:

```c
typedef struct gc_program_type_field {
    u32_t name_off;                 // Symbol offset for the field name
    u32_t type_desc;                // Type descriptor of the field
    gc_type_t sbi_type;             // Serialization Binary Interface type tag
    u32_t any_offset;               // Offset in the any_fields array (for dynamically-typed fields)
    u32_t nullable_offset;          // Offset in the nullable bitset
    u32_t s_type_off;               // Specialized type offset
    u32_t doc_comment_fragment_off; // Documentation comment fragment offset
    bool is_private;                // Private visibility
    u8_t precision;                 // Numeric precision (gc_abi_precision_t)
    gc_program_src_id_t src_id;     // Source location
} gc_program_type_field_t;
```

#### gc_program_type_static_field_t

Static field (enum value or constant) descriptor:

```c
typedef struct gc_program_type_static_field {
    u32_t name_off;        // Symbol offset for the field name
    gc_type_t def_type;    // Default value type
    gc_slot_t def_value;   // Default value
} gc_program_type_static_field_t;
```

#### gc_program_src_id_t

Source location tracking:

```c
typedef struct gc_program_src_id {
    u32_t mod;     // Module offset
    u32_t line;    // Line number
    u32_t offset;  // Character offset
} gc_program_src_id_t;
```

#### gc_function_param_t

Function parameter descriptor:

```c
typedef struct {
    u32_t name;        // Parameter name symbol
    u32_t type_desc;   // Type descriptor
    u32_t s_type_off;  // Specialized type offset
} gc_function_param_t;
```

#### gc_program_library_t

Native library descriptor:

```c
struct gc_program_library {
    u32_t name_off;          // Library name symbol
    u32_t version_off;       // Library version symbol
    bool is_native;          // True for C libraries
    gc_program_src_id_t src; // Source location
    void *dl_handle;         // dlopen handle
    void *user_data;         // Custom user data
    gc_hook_function_t *start;         // Called on library start
    gc_hook_function_t *stop;          // Called on library stop
    gc_hook_function_t *worker_start;  // Called on each worker start
    gc_hook_function_t *worker_stop;   // Called on each worker stop
    gc_hook_function_t *codegen;       // Called by `greycat codegen <lang>` (lib acts as generator)
    gc_task_end_hook_t *task_end;      // New (upstream a01c7a47a): called when a task whose key was asked ends (gc_task__key)
    // `install` hook REMOVED in 9.0 (`greycat install` only downloads: no build, no install hooks)
};
```

#### gc_program_module_t

Module descriptor:

```c
struct gc_program_module {
    u32_t symbol;           // Module name symbol
    u32_t lib_name_offset;  // Library name offset
    u32_t path_frag_offset; // Path fragment offset
    u32_t path_frag_len;    // Path fragment length
    gc_u32_map_t types;     // Type map (symbol -> type offset; gc_u32_map_t since 9.0)
    struct {
        gc_u32_map_t map;
        gc_program_offset_table_t table;
    } functions;
    struct {
        struct {
            gc_program_module_var_t *data;
            u32_t size;
            u32_t capacity;
        } table;
    } vars;
};
```

#### gc_program_module_var_t

Module-level variable descriptor:

```c
typedef struct gc_program_module_var {
    u32_t symb;            // Variable name symbol
    u32_t type_desc;       // Type descriptor
    u32_t offset;          // Variable offset in module storage
    bool is_private;       // Private visibility
    gc_program_src_id_t declr_src;  // Declaration source location
} gc_program_module_var_t;
```

#### Internal Table Types

```c
// Generic offset table (used for function/type offset arrays)
typedef struct gc_program_offset_table {
    u32_t *data;
    u32_t size;
    u32_t capacity;
} gc_program_offset_table_t;

// 9.0: gc_program_map_t / gc_program_bucket_t were REMOVED. Every name index is now a gc_u32_map_t
// (gc/u32_map.h, symbol -> table offset); the symbol table's content index is a gc_str_map_t (gc/str_map.h).
// Both are documented in api_collections.md.

// Specialized (generic) type entry
typedef struct gc_program_specialized_type {
    u32_t generic_symbol_off;  // Generic type symbol
    u32_t type_desc;           // Type descriptor
    u32_t g1_s_type_off;       // First generic parameter offset
    u32_t g2_s_type_off;       // Second generic parameter offset
} gc_program_specialized_type_t;
```

### Callback Type Signatures

```c
// Slot traversal callback (used by GC)
typedef bool(gc_object_type_foreach_slots_action_t)(
    gc_object_t *parent, gc_slot_t *slot, gc_type_t slot_type, const gc_machine_t *ctx);

// GC traversal function (iterates all slots in an object)
typedef bool(gc_object_type_foreach_slots_t)(
    gc_object_t *self,
    gc_object_type_foreach_slots_action_t *callback,
    gc_object_type_foreach_slots_action_t *rollback,
    const gc_machine_t *ctx);

// Custom deserialization callback
typedef gc_type_t(gc_object_type_load_t)(
    gc_slot_t *s, gc_block_t *owner, const gc_abi_type_t *abi_type,
    gc_buffer_t *buffer, const gc_machine_t *ctx);

// Custom serialization callback
typedef void(gc_object_type_save_t)(
    gc_object_t *self, gc_buffer_t *buffer, const gc_machine_t *ctx, const bool finalize);

// Custom string representation callback
typedef void(gc_object_type_to_string_t)(
    const gc_object_t *self, gc_buffer_t *target, const gc_program_t *prog);

// New (upstream 57512d579). About the bytes a save writes for `self`, its child objects apart (they count their own):
// what the block it attaches to counts of it (gc_block_t.bytes)
typedef u64_t(gc_object_type_bytes_t)(const gc_object_t *self, const gc_program_t *prog);
```

### Function Pointer Types

| Type | Signature | Description |
|------|-----------|-------------|
| `gc_program_function_body_t` | `void(gc_machine_t *ctx)` | Native function body |
| `gc_object_type_native_finalize_t` | `void(gc_object_t *self, gc_machine_t *ctx)` | Native object destructor |
| `gc_hook_function_t` | `bool(gc_program_library_t *lib, gc_program_t *prog, void **user_data)` | Library lifecycle hook |

### Bytecode Instruction Structure

```c
typedef struct gc_program_code {
    gc_program_opcode_t type;   // Opcode
    union {
        u32_t operand;          // Full 32-bit operand
        struct {
            u16_t l;            // Left half-operand
            u16_t r;            // Right half-operand
        } top;
    };
} gc_program_code_t;

typedef struct gc_program_op {
    union {
        gc_program_code_t code; // Instruction
        gc_slot_t data;         // Inline data (constants)
    };
} gc_program_op_t;
```

### Bytecode Opcodes (`gc_program_opcode_t`)

The GreyCat VM bytecode instruction set. Used internally by the interpreter.

<details>
<summary>Full opcode list (142 opcodes, 0-141; <code>GC_PROGRAM_OPCODE_LAST</code> = <code>compiled</code>)</summary>

**Renumbered in 9.0:** the five `push_node_time` / `push_node_list` / `push_node_index` / `push_node_geo` opcodes became one `push_node_empty` (44, operand = the node type: nodeTime, nodeList, nodeIndex, nodeSet, nodeIndexSet or nodeGeo), so every opcode after it moved down by 3.


| Value | Name | Description |
|-------|------|-------------|
| 0 | `interrupt` | Halt execution |
| 1 | `push` | Push N values onto the stack |
| 2 | `pop` | Pop N values off the stack |
| 3 | `jmp` | Unconditional jump |
| 4 | `pop_jof` | Pop and jump on false |
| 5 | `pop_jot` | Pop and jump on true |
| 6 | `jof` | Jump on false (stack unchanged) |
| 7 | `jot` | Jump on true (stack unchanged) |
| 8 | `jon` | Jump on null (stack unchanged) |
| 9 | `joa` | Jump on any not null (stack unchanged) |
| 10 | `load_fn` | Push function reference onto stack |
| 11 | `load_const` | Push constant onto stack |
| 12 | `load_const_str` | Push constant string onto stack |
| 13 | `load_lvar` | Push local variable onto stack |
| 14 | `load_mvar` | Push module variable onto stack |
| 15 | `read_nfield` | Replace top of stack with named field |
| 16 | `push_nfield` | Push named field value |
| 17 | `read_offset` | Pop and replace with offset-ed field |
| 18 | `read_offset_push` | Read offset-ed field (push) |
| 19 | `store_lvar` | Pop and store to local variable |
| 20 | `store_mvar` | Pop and store to module variable |
| 21 | `store_nfield` | Store to named field |
| 22 | `store_ofield` | Store to offset-ed field |
| 23 | `store_offset` | Pop and store to offset-ed field |
| 24 | `is` | Type check |
| 25 | `cast` | Type cast |
| 26 | `load_this` | Load `this` onto stack |
| 27-30 | `inc_load_lvar` / `load_inc_lvar` / `dec_load_lvar` / `load_dec_lvar` | Pre/post increment/decrement local vars |
| 31-32 | `def_time` / `undef_time` | Define/undefine time scope |
| 33-36 | `load_str` / `store_str` / `store_frag` / `push_str` | String building operations |
| 37-42 | `push_arr` / `push_map` / `push_table` / `push_obj` / `push_tuple` / `push_geo` | Literal construction |
| 43 | `push_node` | `node<T>` literal construction |
| 44 | `push_node_empty` | **New in 9.0.** Push an empty nodeTime / nodeList / nodeIndex / nodeSet / nodeIndexSet / nodeGeo of the operand type |
| 45 | `push_const_def` | Push constant definition |
| 46-48 | `call_fn` / `call_met` / `call_end` | Function/method calls |
| 49 | `ret` | Return from function |
| 50 | `not` | Logical NOT |
| 51 | `noop` | No operation |
| 52-56 | `try` / `untry` / `throw` / `catch_a` / `catch_p` | Exception handling |
| 57-62 | `eq` / `ne` / `lt` / `le` / `gt` / `ge` | Comparison operators |
| 63-64 | `uminus` / `unref` | Unary minus / dereference |
| 65-72 | `add` / `sub` / `mul` / `div` / `mod` / `pow` / `and` / `or` | Arithmetic & logical |
| 73-74 | `for_st` / `for_do` | For-loop start/body |
| 75 | `breakpoint` | Debugger breakpoint |
| 76-79 | `break` / `break_for_in` / `continue` / `continue_for_in` | Loop control flow |
| 80 | `volatile_mod` | Volatile module access |
| 81 | `jol` | Jump on log level greater than machine log level |
| 82 | `push_obj_g` | `push_obj` of the type the fn's `operand`-th `Foo<T> {}` literal builds |
| 83 | `cast_check` | **New.** Raise unless the value passes `is` against the operand's type descriptor |
| 84 | `not_null` | **New.** Raise on null |
| 85-86 | `read_ofield` / `push_ofield` | **New (format 3, typed / offset-addressed forms).** Replace current by offset-ed field / push it, keep the receiver |
| 87 | `call_met_off` | Call the function the data cell names |
| 88-89 | `pop_jof_u` / `pop_jot_u` | `pop_jof` / `pop_jot`, operand known to be a bool |
| 90-92 | `load_null` / `load_true` / `load_false` | Push null / true / false |
| 93 | `load_int` | Push the operand as an int, sign-extended |
| 94-98 | `add_i64` / `sub_i64` / `mul_i64` / `div_i64` / `mod_i64` | Both operands are int |
| 99-102 | `add_f64` / `sub_f64` / `mul_f64` / `div_f64` | Both operands are float |
| 103-108 | `eq_i64` / `ne_i64` / `lt_i64` / `le_i64` / `gt_i64` / `ge_i64` | Both operands share one i64-backed type |
| 109-114 | `eq_f64` / `ne_f64` / `lt_f64` / `le_f64` / `gt_f64` / `ge_f64` | Both operands are float |
| 115-116 | `call_fn_u` / `call_met_off_u` | `call_fn` / `call_met_off`, arguments already checked |
| 117 | `ret_u` | `ret`, value already known to fit the return type |
| 118 | `store_field_off` | `store_nfield` by offset, the data cell names the field |
| 119-120 | `read_lfield` / `store_lfield` | `read_ofield` / `store_field_off` on a local or `this`; the data cell names the field then the slot |
| 121-122 | `inc_lvar` / `dec_lvar` | `inc_load_lvar` / `dec_load_lvar` whose value is discarded, pushes nothing |
| 123 | `load_float` | Push the operand's f32 bits as a float |
| 124-125 | `load_lvar_load` / `store_lvar_load` | `load_lvar` / `store_lvar`, then the `load_lvar` of the next op, not dispatched (written by `gc_program__pair_ops`) |
| 126 | `unref_ofield` | `unref` then `read_ofield`, the data cell names the field |
| 127 | `unref_lfield` | `load_lvar`, `unref` then `read_ofield`; the data cell names the field then the slot |
| 128 | `call_met_slot` | **New (format 4, virtual calls).** `call_met` of the method at slot `high 4 bytes` of the receiver's method table, which the compiler proved holds the method named `low 4 bytes` in every type the receiver can have; arguments are checked |
| 129 | `call_met_slot_u` | `call_met_slot`, arguments already checked |
| 130 | `node_fits` | The node collection on top fits the node type the operand names, strictly (one built by generic code fits a declared `any` only). Before a for-in whose key or element the compiler proved from the collection's type |
| 131 | `push_node_g` | **New (upstream `270b34068`).** `push_node` or `push_node_empty` of the type the fn's generic literal names: operand bit 0 (`GC_PROGRAM_PUSH_NODE_G_VALUE`) set = a `node<T> { v }` taking the value on top, clear = an empty node collection; higher bits index the function's generic literals |
| 132 | `load_fn_g` | **New (upstream `57512d579`, as are the three below).** Push the function the fn's `operand`-th generic operand calls (`gc_program_generic_type_t.callee`); a callee of 0 raises |
| 133 | `is_g` | `is`, against the type of the fn's `operand`-th generic operand |
| 134 | `cast_g` | `as`, to the type of the fn's `operand`-th generic operand |
| 135 | `ret_none` | `ret` of no value (a bare `return;`): the caller reads null, a task's entry fn leaves no result |
| 136 | `for_do_array` | **New (upstream `fe5bb1e21`, as are the four below).** `for_do` (74) of a loop whose source the compiler typed as an Array; steps any other source as `for_do` does. Same operand: op index past the loop |
| 137 | `for_do_map` | Same, source typed as a Map |
| 138 | `for_do_node` | Same, source typed as a node collection |
| 139 | `for_do_cursor` | Same, source typed as a node cursor |
| 140 | `for_do_reader` | Same, source typed as a Reader |
| 141 | `compiled` | **New (upstream `a01c7a47a`).** Filler op of a function whose body is compiled and whose bytecode does not ship. Never interpreted (entering it fails the task), never in a `.gcp` file |

To recognize a loop step, call `static inline bool gc_program_opcode__is_for_do(const gc_program_opcode_t op)` (new): true for `for_do` and its five typed forms. Comparing with `gc_program_opcode_for_do` alone misses the typed ones.

</details>

### Operator Enum (`gc_program_operator_t`)

Maps to the binary operator opcodes. Values 0-18 covering: `not`, `uminus`, `unref`, `+`, `-`, `/`, `*`, `%`, `**`, `==`, `!=`, `<`, `<=`, `>`, `>=`, `||`, `&&`, `is`, `as`.

### Iterator Parameters (`gc_program_iterator_param_t`)

| Value | Name | Description |
|-------|------|-------------|
| 0 | `gc_program_iterator_param_from` | Start key (inclusive) |
| 1 | `gc_program_iterator_param_to` | End key (inclusive) |
| 2 | `gc_program_iterator_param_nullable` | Include nullable entries |
| 3 | `gc_program_iterator_param_from_excl` | Start key (exclusive) |
| 4 | `gc_program_iterator_param_to_excl` | End key (exclusive) |

### Program Functions

#### Program Linking

| Function | Description |
|----------|-------------|
| `gc_program__link_mod_fn(prg, module_id, function, fn_name_symbol)` | Link a native function to a module-level function slot. |
| `gc_program__link_type_fn(prg, type_id, function, fn_name_symbol)` | Link a native function to a type method slot. |
| `gc_program_function__set_body(prog, fn_off, fn_body)` | Set the native body of a function. |
| `gc_program_function__is_native_without_body(prog, fn_off)` | Check if a native function has no body yet. |

#### Symbol Resolution

| Function | Description |
|----------|-------------|
| `gc_program__get_symbol(program, symb_off)` | Get a symbol string by its offset. |
| `gc_program__get_symbol_off(symb)` | Get the symbol offset from a string pointer. |
| `gc_program__resolve_symbol(program, str, len)` | Resolve a raw string to a symbol offset. |
| `gc_program__resolve_module(program, mod_name_offset)` | Resolve a module by name offset. |
| `gc_program__resolve_type(prog, mod_offset, type_name_off)` | Resolve a type within a module. |
| `gc_program__resolve_field(type, name_off, res)` | Resolve a field within a type. |
| `gc_sdk u32_t gc_program__encode_symbol(gc_program_t *prog, const char *str, u32_t len)` | **New in 9.0.** Intern `str` in the symbol table and return its offset (existing offset if already interned). |
| `gc_sdk u32_t gc_program__runtime_type(const gc_program_t *prog, const char *name, u32_t len)` | **New in 9.0.** Type id of std `runtime::<name>`, 0 if absent. |

#### Type Introspection

| Function | Description |
|----------|-------------|
| `gc_program__get_program_type(prog, type_id)` | Get the full program type by ID. |
| `gc_program__resolve_core_types(prog)` | Fills `prog->core` (and, 9.0, the `prog->enums` maps by entry name) from the types the program declares under `core`. Call once the types are declared — `gc_program__create_from_abi` does, the compiler does after analysis, and the runtime does when it links std. Returns `false` if the module or a type is missing (not for `DurationUnit` / `TimeZone`); ids it did resolve are kept. |
| `gc_sdk gc_type_t gc_program__resolve_ptype(const gc_program_t *prog, u32_t type_id)` | **New in 9.0.** The sbi `gc_type_t` a field of type `type_id` occupies in a slot. |
| `gc_sdk void gc_program_type__compute_layout(gc_program_t *prog, u32_t type_id)` | **New in 9.0.** Computes each field's `sbi_type` / `any_offset` / `nullable_offset`, the table's `nb_any` / `nb_nullable`, and `header.flags.is_object_container`. |
| `gc_sdk void gc_program__compute_layout(gc_program_t *prog, u32_t from_type)` | **New in 9.0.** `compute_layout` for every type id `>= from_type`. |
| `gc_program_type__get_field(type, field_offset)` | Get a field descriptor by offset. |
| `gc_program_type__get_field_by_key(type, key)` | Get a field descriptor by symbol key. |
| `gc_program_type__get_g1_type_id(type)` / `gc_program_type__get_g2_type_id(type)` | Generic arguments of a specialization as type ids (`Array<int>`: g1 is `int`; `Map<K, V>`: g1 and g2). `0` on a type that is not a specialization — **a generic definition such as a bare `Array` included** — and for the argument a single-parameter generic lacks. Always read g1/g2 through these: on a generic definition the raw fields hold the symbol of its parameter. |
| `gc_program_type__get_g1_type_desc(type)` / `gc_program_type__get_g2_type_desc(type)` | Same, as type descriptors carrying nullability. |
| `gc_program_type__get_generic_id(type)` | Id of the generic a specialization was built from (`Array` for `Array<int>`); `0` for any other type. |
| `gc_program_type__configure(prog, type_id, header_bytes, native_finalize)` | Configure native type (header size and destructor). |
| `gc_program_type__abi_type_id(prog, type_id)` | Get the ABI type ID for a program type. |
| `gc_program__is_type(prog, source_type_id, target_type_id)` | Return `true` if `source_type_id` is (or is a monomorphized form of) `target_type_id`. |
| `gc_sdk bool gc_program_type__inherits(const gc_program_t *prog, const gc_program_type_t *type, u32_t target_type_id)` | **New in 8.4.** `true` if `type` inherits `target_type_id` at any depth of its flattened chain. `extends Box<int>` records the monomorphized parent, so a bare generic `target_type_id` (`Box`) is matched through the specialization, as `gc_program__is_type` does. |
| `gc_sdk bool gc_program_type__fits(const gc_program_t *prog, const gc_program_type_t *type, u32_t expected_type_id)` | **New (upstream `270b34068`).** Whether a value of `type` is accepted where `expected_type_id` is declared: `type` or one of its ancestors is `expected_type_id`, a specialization of the bare generic `expected_type_id`, or a specialization of the same generic whose every argument fits (`gc_type_desc__generic_arg_fits`). |
| `static inline u32_t gc_program_type__super_past_slots(const gc_program_t *prog, const gc_program_type_t *type)` | **New (upstream `6070615de`).** The first ancestor of `type` that `super_types` has no slot for, `0` when the whole chain fits: an is-a check scans the slots, then walks `super_type` from here. Inheritance chains may now be of any depth — don't assume `super_types` is the complete chain. |

#### Function Introspection

| Function | Description |
|----------|-------------|
| `gc_program__get_function(prog, fn_off)` | Get a function descriptor by offset. |
| `gc_program_function__module_name_off(prog, fn_off)` | Get the module name offset. |
| `gc_program_function__type_name_off(prog, fn_off)` | Get the type name offset. |
| `gc_program_function__function_name_off(prog, fn_off)` | Get the function name offset. |
| `gc_program_function__return_type_desc(prog, fn_off)` | Get the return type descriptor. |
| `gc_program_function__get_param_by_off(fn, offset, out)` | Get parameter info by index. |
| `gc_sdk bool gc_program_function__declared_return(const gc_program_t *prog, const gc_program_function_t *fn)` | **New (upstream `270b34068`).** Whether a call of `fn` returns a value of its declared return type, which debug builds check on every return of a native. Not for a generic function, nor, on a generic type, a return type other than a primitive or `String`. A method of a specialization is its copy bound to the specialization's arguments. |
| `gc_sdk bool gc_program_function__trusted_return(const gc_program_t *prog, const gc_program_function_t *fn)` | **New (upstream `9bafd68ea`; narrowed `270b34068`).** Whether the result of `fn` may be taken to be of its declared return type by the compiler's fit rule, which proves argument types from it (the debug-build return check is now `gc_program_function__declared_return`). Not for a generic function, a return type that is generic or a specialization (the fit rule does not compare them), nor — on a generic or specialized type — a return type other than a primitive or `String` (`T` is erased to `any`). |

#### Enum Entries & Fixed-Value Enum Maps (new in 9.0)

Enum entries are resolved **by name**, never by ordinal: `TensorType`, `DurationUnit`, `TimeZone` (and `TaskStatus`, `StreamFormat`, `FloatPrecision`) are converted to fixed C values (`gc_tensor_type_t`, `gc_duration_unit_t`, dtz zone index, ...) through `prog->enums`. A native library that names GCL enum entries should resolve them at link with `gc_program__resolve_enum_entry` (nativegen does this since 9.0).

| Function | Description |
|----------|-------------|
| `gc_sdk bool gc_program__resolve_enum_entry(const gc_program_t *prog, u32_t enum_type_id, const char *name, u32_t name_len, u32_t *entry)` | Position of entry `name` in enum `enum_type_id`; `false` with `*entry = UINT32_MAX` if not an enum or no such entry. |
| `gc_sdk const gc_string_t *gc_program__enum_entry_name(const gc_program_t *prog, u32_t enum_type_id, u32_t entry)` | Name of entry `entry` (owned by the program), nullptr if none. |
| `gc_sdk bool gc_program_enum_map__to_fixed(const gc_program_enum_map_t *map, u32_t entry, u32_t *fixed)` | Fixed value of entry `entry`; `false` (`*fixed` untouched) when out of range / no counterpart. |
| `gc_sdk bool gc_program_enum_map__to_entry(const gc_program_enum_map_t *map, u32_t fixed, u32_t *entry)` | Entry standing for fixed value `fixed`; `false` (`*entry` untouched) when absent. |
| `gc_sdk void gc_program_enum_map__from_entries(const gc_program_t *prog, u32_t type_id, const u32_t *entries, u32_t count, gc_program_enum_map_t *map)` | Rebuild `map` (one of `prog->enums`, freed with the program): fixed value `i` is entry `entries[i]`; an out-of-range entry (`UINT32_MAX`) gets no pair. Empty if the enum is missing or memory runs out. |

```c
// Convert a TensorType enum slot (gc_type_static_field) to the fixed gc_tensor_type_t
const gc_program_t *prog = gc_machine__program(ctx);
u32_t fixed;
if (!gc_program_enum_map__to_fixed(&prog->enums.tensor_type, slot.tu32.right, &fixed)) { /* unknown */ }
// ...and back, to return a TensorType value
u32_t entry;
gc_program_enum_map__to_entry(&prog->enums.tensor_type, gc_tensor_type_f64, &entry);
gc_machine__set_result(ctx, (gc_slot_t){.tu32 = {.left = prog->core.TensorType, .right = entry}}, gc_type_static_field);
```

#### Program Files (`.gcp`), Indexes & Program Check (new in 9.0)

The compiled program has a specified binary format (`core/doc/gcp-format.md`). Mostly for tools (the Rust compiler/SDK, CLI); plugins rarely need these.

| Function | Description |
|----------|-------------|
| `gc_program_file_kind_t` | `gc_program_file_compiled = 0` (`project.gcp`), `gc_program_file_store = 1` (`gcdata/program`). |
| `gc_sdk void gc_program__save(const gc_program_t *prog, gc_program_file_kind_t kind, gc_buffer_t *buf)` | Write `prog` as a `.gcp` file at `buf->current` (grows the buffer, advances `current`). |
| `gc_sdk bool gc_program__load(gc_program_t *prog, const char *data, u64_t len, gc_program_file_kind_t kind, gc_buffer_t *err)` | Load into an empty program (fresh from `gc_program__create`), rebuild indexes, compute layouts. `false` + message appended to `err` (prog left empty) on an invalid file. |
| `gc_sdk bool gc_program__is_current_format(const char *data, u64_t len)` | Magic + format version check (cheap test before loading vs rebuilding). |
| `gc_sdk u32_t gc_program__file_value_kind(gc_type_t type)` / `gc_program__file_sbi_kind(gc_type_t type)` | Value kind the file writes for a constant/cast/operand tag, or for a field `sbi_type`; `UINT32_MAX` if none. |
| `gc_sdk bool gc_program__rebuild_indexes(gc_program_t *prog, gc_buffer_t *err)` | Fill every name index a loader does not store (modules, per-module types/functions, per-type fields/static fields/functions, permissions, roles, expose names). `false` with `err` on a name collision. |
| `gc_sdk void gc_program__set_http_flags(gc_program_t *prog, u32_t from_fn)` | Set `takes_http_request` / `returns_http_response` from signatures for functions `>= from_fn` (call once the types exist when building a program yourself). |
| `gc_sdk bool gc_program_opcode__has_data(gc_program_opcode_t op)` | Whether `op` is followed by a data op slot. |
| `gc_sdk void gc_program__pair_ops(gc_program_t *prog)` | **New (upstream `9bafd68ea`).** Writes the pair forms over the ops in memory: a `load_lvar` or `store_lvar` followed by a `load_lvar` of the same body becomes `load_lvar_load` / `store_lvar_load`, operand kept. The second op stays a `load_lvar` (a jump landing on it runs it alone) and is never itself the first of a pair; idempotent. Same behaviour, one dispatch less per pair. |
| `gc_sdk const gc_program_opcode_rule_t *gc_program_opcode__rule(gc_program_opcode_t op)` | Row of `op` in the program-check opcode table (`pops`, `pushes`, `reads`, `pops_extra`, `operand`, `data`, `flow` — enums `gc_program_check_pops_t` / `_operand_t` / `_data_t` / `_flow_t`); nullptr for a non-opcode. Upstream `9bafd68ea` added `gc_program_check_pops_elements = 7`, `gc_program_check_data_method = 9` / `_field_local = 10` / `_method_ref = 11`, and `gc_program_check_operand_local_paired = 20` — which **renumbered `gc_program_check_operand_empty_node_type` 20 → 21**. Upstream `270b34068` appended `gc_program_check_pops_low_bit = 8` and `gc_program_check_operand_generic_node = 22`. |
| `gc_sdk bool gc_program__check(const gc_program_t *prog, gc_buffer_t *err)` | Verify the bytecode of every function (jumps, stack depths, locals, operand ids, try/for-in scopes, module vars, `$args` of exposed fns); no type checking. `false` with `<module>::<function> op <index>: <rule>` in `err`. |
| `static inline gc_object_type_load_t *gc_program__abi_type_loader(const gc_program_t *prog, const u32_t abi_type)` | Loader for an ABI type id read from a block; nullptr when it maps to no program type (damaged id, removed type). |

#### Field Introspection

| Function | Description |
|----------|-------------|
| `gc_program_type_field__get_type_id(field)` | Get the type ID from a field descriptor. |
| `gc_program_type_field__get_type_desc(field)` | Get the type descriptor from a field descriptor. |
| `gc_program_type_field__get_name(field, prog)` | Get the field name as a `gc_string_t`. |

#### Type Descriptor Utilities

| Function | Description |
|----------|-------------|
| `gc_type_desc__is_nullable(type_d)` | Check if a type descriptor marks the type as nullable. |
| `gc_type_desc__to_type_id(type_d)` | Extract the type ID from a type descriptor. |
| `gc_type_desc__to_type_desc(type_id, is_nullable)` | Build a type descriptor from a type ID and nullable flag. |
| `static inline bool gc_type_desc__generic_arg_fits(const gc_program_t *prog, const u32_t expected, const u32_t actual)` | **New in 8.4; covariant since upstream `270b34068` (behaviour change).** Whether generic argument descriptor `actual` is accepted where `expected` is declared (both specializations of one generic). A generic is covariant in its arguments: `any?` accepts anything, `any` anything non-nullable, any other argument accepts itself, a type that fits it (`gc_program_type__fits`) and, when nullable, their non-nullable forms. `Array<Sub>` fits `Array<Base>` and `Array<Sub?>`, never the reverse; a write through the wider type is checked against the arguments of the value's own type. The argument a single-parameter generic lacks is `0` on both sides and matches itself. Recursive (an argument may be generic too). The one rule of parameter checks and field stores. Was exact match before. |
| `gc_sdk bool gc_type_desc__generic_arg_is_subtype(const gc_program_t *prog, u32_t expected, u32_t actual)` | **New (upstream `270b34068`).** `gc_type_desc__generic_arg_fits` for two arguments that differ, `expected` not being `any`: whether a value of the type `actual` is one of the type `expected`. |

#### Format Pragma Extraction

| Function | Description |
|----------|-------------|
| `gc_program_type__extract_format_pragma_arg(type, field_name, pragma_name, arg_index, buf, prog, slot, slot_type)` | Extract a specific argument from a type field's pragma. Returns `true` if found. |
| `gc_program_type__extract_field_format(type, field, default_tz, buf, prog, out)` | Extract the full field format from a field's `@format` pragma into `out`: format string, unit as a `gc_duration_unit_t` (converted from `DurationUnit`; **microseconds with `has_unit` false** unless the annotation names one — upstream `57512d579`, was ms for `time`), zone as a dtz zone index (converted from `TimeZone`; `default_tz` otherwise). Any field that is not a `time` / `duration` leaves `*out` at those defaults; `buf` is scratch, restored to its size. |

#### Module, Program & Library

| Function | Description |
|----------|-------------|
| `gc_program__create_module(program, mod_name_offset, result_offset)` | Create a new module in the program. Returns `true` on success, writes offset to `*result_offset`. |
| `gc_program__create_function(program, mod_offset, type_offset, function_name_offset, result_offset)` | **Newly public (upstream `e7630e693`).** Create a function in module `mod_offset` (`type_offset == 0`) or as a method of type `type_offset`. Returns `false` (offset of the existing one in `*result_offset`) when a function of that name already exists; otherwise `true` with the new offset in `*result_offset`. |
| `gc_program__create(abi, allocator)` | Create an empty program bound to the given ABI and allocator. |
| `gc_program__create_from_abi(abi, allocator)` | Create a populated program from an ABI definition. As of upstream `e7630e693` it rebuilds symbols, type offsets, inheritance and the `@expose`d functions (params, return types) from the ABI. |
| `gc_program__finalize(program)` | Finalize and free a program created with `gc_program__create` / `gc_program__create_from_abi`. |
| `gc_program_library__set_lib_hooks(lib, start, stop)` | Set library start/stop hooks. |
| `gc_program_library__set_worker_hooks(lib, start, stop)` | Set worker start/stop hooks. |
| `gc_program_library__set_task_end_hook(lib, hook)` | **New (upstream `a01c7a47a`).** `hook` (`gc_task_end_hook_t`) runs on the worker once the code of a task is over, whatever its outcome and before it commits, only for a task whose key was asked with `gc_task__key`. End there the threads started for the task. See plugin_development.md, *Task-Bound Processes and Threads*. |
| `gc_program_library__set_codegen_hook(lib, hook)` | Set the library's code-generation hook, invoked by `greycat codegen <lang>` when `<lang>` names this library. |
| ~~`gc_program_library__set_install_hook`~~ | **Removed in 9.0** with the `install` field: `greycat install` only downloads (no build, no install hooks). Do post-install setup in `lib_start` instead. |
| `gc_lib_std__link(prg, lib)` | Link the standard library to a program. |
| `static inline u32_t gc_program__own_ops(const gc_program_t *prog)` | **New (upstream `a01c7a47a`).** Count of the program's own ops, skeletons of compiled functions left out. Any pass walking `prog->ops` op by op must stop here, not at `ops.size`. |

#### Internal Map Operations

**Removed in 9.0:** `gc_program_map__put` / `gc_program_map__hash_off` / `gc_program_map__get_key` (with `gc_program_map_t`). Program name indexes are `gc_u32_map_t` (`gc_u32_map__get` / `__put`, see api_collections.md); look a name up with `gc_program__resolve_symbol` + the `gc_program__resolve_*` helpers.

### Shared-Object Entry Point (`gc/library.h`, new)

**Breaking (upstream `a01c7a47a`; included by `greycat.h`).** GreyCat looks up one symbol, `gc_library_init`, in every shared object it loads; it used to look up `gc_lib_<name>__link`. `greycat codegen c` generates it in `nativegen.c`: regenerate and rebuild. A file without it, of another format, or built against another major is refused.

```c
#define GC_LIBRARY_FORMAT 1
#define GC_LIBRARY_INIT "gc_library_init"     // the symbol looked up
#define GC_NATIVE_PROJECT_LIB "project"       // reserved: no library may take this name (lib/project/native/)

typedef struct {
    u32_t format;                             // GC_LIBRARY_FORMAT
    const char *version;                      // version of the greycat whose headers it was built against; another major is refused
    bool (*link)(gc_program_t *prog, gc_program_library_t *lib);  // C natives: resolve ids, link functions, set hooks; null in a file of compiled functions
    const struct gc_native_library *compiled; // compiled functions (`greycat build --native`); null in a file of C natives
} gc_library_t;

// What the library exports (GC_LIB_ENTRY gives it default visibility / dllexport):
GC_LIB_ENTRY const gc_library_t *gc_library_init(void);
```

### Duration Units (`gc/duration.h`, new in 9.0)

**Breaking:** the `gc_core_DurationUnit_*` macros were removed. Duration units are now a fixed C enum, the same in every program and store; GCL `DurationUnit` converts to/from it by entry name via `prog->enums.duration_unit`.

```c
typedef enum gc_duration_unit {
    gc_duration_unit_microseconds = 0,
    gc_duration_unit_milliseconds = 1,
    gc_duration_unit_seconds = 2,
    gc_duration_unit_minutes = 3,
    gc_duration_unit_hours = 4,
    gc_duration_unit_days = 5,
} gc_duration_unit_t;
#define gc_duration_unit_size 6
gc_sdk extern const char *const gc_duration_unit_names[gc_duration_unit_size]; // GCL entry names
```

| Function | Description |
|----------|-------------|
| `gc_sdk i64_t gc_duration_unit__us(gc_duration_unit_t unit)` | Microseconds in one `unit`; 1 for an out-of-range value. |
| `gc_sdk bool gc_duration__parse(const char *str, u64_t str_len, i64_t *duration)` | Parse `"10s"`, `"1hour30min"`, `"-5ms"`, `"42"` (µs) into microseconds. Moved here from `gc/util.h`. |

### Field Format (from `@format` pragma)

```c
typedef struct gc_program_type_field_format {
    gc_string_t *format;  // Custom format string (NULL if none)
    u32_t unit;           // gc_duration_unit_t (9.0; was a DurationUnit ordinal), microseconds unless the pragma names one
    u32_t tz;             // dtz zone index, gc/time.h (9.0; was a TimeZone ordinal)
    bool has_unit;        // New (upstream 57512d579): whether the pragma names `unit`
} gc_program_type_field_format_t;
```

### Constants

| Constant | Value | Description |
|----------|-------|-------------|
| `gc_compiler_tags_max` | 2 | Max compiler tags per function |
| `GC_PROGRAM_INHERITANCE_MAX_DEPTH` | 8 | Ancestors a type holds in `super_types`, nearest first — **not a depth limit** (was `4`, and a limit, before upstream `6070615de`): an is-a check scans these slots, then walks `super_type` from `gc_program_type__super_past_slots` for a deeper chain. Changes `sizeof(gc_program_type_t)` and every field offset after `super_types` — rebuild plugins. |
| `GC_PROGRAM_TEMPLATE_MAX_NESTED` | 4 | Maximum nested generic type depth |
| `GC_PROGRAM_FORMAT_VERSION` | `5u` | Format version of the `.gcp` file `gc_program__save` writes (`core/doc/gcp-format.md`). Was `4u` before upstream `a01c7a47a`. |
| `GC_PROGRAM_FORMAT_VERSION_MIN` | `2u` | **New.** Oldest format version `gc_program__load` reads. Version 2 is version 3 without the opcodes after `push_obj_g`; version 3 is version 4 without `call_met_slot`, `call_met_slot_u`, `node_fits` and `push_node_g`, its `unref` operands and the payload types of its `unref_ofield` 0; version 4 is version 5 without the header functions section. |
| `GC_PROGRAM_OPCODE_LAST` | `gc_program_opcode_compiled` (141) | The last opcode, for tables indexed by opcode (was `for_do_reader` (140) before upstream `a01c7a47a`). |
| `GC_PROGRAM_PUSH_NODE_G_VALUE` | `1u` | **New (upstream `270b34068`).** Bit 0 of the `push_node_g` operand, whose higher bits index the function's generic literals: set, the literal is a `node<T> { v }` taking the value on top; clear, an empty node collection. |
| `GC_PROGRAM_PUSH_ARR_GUESSED` | `0x80000000u` | **New.** Bit 31 of the `push_arr` operand (low 31 bits count the elements): the C compiler guessed the element type of the `[...]` literal, so an element that does not fit makes the Array untyped instead of raising. |

### Usage Examples

These examples mirror the real GreyCat runtime: the program (`gc_program_t`) is created once from the ABI, native code is linked into it during the library `link` callback, and type/field metadata is queried from the program tables during introspection (code generation, serialization, CSV/JSON parsing).

#### Linking native functions and types into a program

Inside a library link function (the `link` of the `gc_library_t` that `gc_library_init` returns), resolve each symbol then bind the native body. Module-level functions use `gc_program__link_mod_fn`; type methods use `gc_program__link_type_fn`. This is exactly the pattern emitted by `nativegen`.

```c
static bool mylib__link(gc_program_t *prg, gc_program_library_t *lib) {
    bool res = true;

    // Resolve your module's offset once (the GCL module that declares the natives).
    u32_t mymod = gc_program__resolve_module(prg, gc_program__resolve_symbol(prg, "mymod", 5));
    res &= (mymod != 0);

    // Bind a module-level function: mymod::compute -> native gc_mymod__compute.
    res &= gc_program__link_mod_fn(prg, mymod, gc_mymod__compute,
                                   gc_program__resolve_symbol(prg, "compute", 7));

    // Resolve a type, then bind a method on it: Point.norm -> gc_mymod_Point__norm.
    u32_t point_t = gc_program__resolve_type(prg, mymod,
                                             gc_program__resolve_symbol(prg, "Point", 5));
    res &= (point_t != 0);
    res &= gc_program__link_type_fn(prg, point_t, gc_mymod_Point__norm,
                                    gc_program__resolve_symbol(prg, "norm", 4));

    // Register lifecycle hooks for the library and per-worker callbacks.
    gc_program_library__set_lib_hooks(lib, mylib_start, mylib_stop);
    gc_program_library__set_worker_hooks(lib, mylib_worker_start, mylib_worker_stop);

    return res;
}

static const gc_library_t mylib_library = {.format = GC_LIBRARY_FORMAT, .version = "9.0", .link = mylib__link};

GC_LIB_ENTRY const gc_library_t *gc_library_init(void) { return &mylib_library; }
```

A library hook has the `gc_hook_function_t` signature and returns success:

```c
static bool mylib_start(gc_program_library_t *lib, gc_program_t *prog, void **user_data) {
    (void) prog;
    *user_data = malloc(sizeof(my_state_t));   // becomes lib->user_data
    return *user_data != NULL;
}
```

#### Configuring a native type (header bytes + finalizer)

Native types reserve extra header bytes for their C struct and supply a finalizer that runs when the object is freed. `gc_program_type__configure` takes the type id, the header size (often `sizeof(...)`), and a `gc_object_type_native_finalize_t *`.

```c
extern void gc_mymod_Reader__native_finalize(gc_object_t *self, gc_machine_t *ctx);

// Reserve sizeof(gc_mymod_reader_t) bytes in the object header and install the destructor.
gc_program_type__configure(prog, gc_mymod_Reader,
                           sizeof(gc_mymod_reader_t),
                           gc_mymod_Reader__native_finalize);
```

#### Resolving a field and reading its descriptor

To read or write an object field by symbol, resolve the field offset on the type, then index `type->fields.table.data`. `gc_program__resolve_field` returns `false` for unknown fields. This is the path used by `gc_object__get_at` and the JSON reader.

```c
const gc_program_t *prog = gc_machine__program(ctx);
const gc_program_type_t *type = gc_program__get_program_type(prog, self->type_id);

u32_t offset;
if (!gc_program__resolve_field(type, key, &offset)) {
    gc_machine__set_runtime_error(ctx, "field not found");
    return;
}

const gc_program_type_field_t *field = gc_program_type__get_field(type, offset);

// Decode the field's type descriptor.
u32_t field_type_id = gc_type_desc__to_type_id(field->type_desc);
bool  is_nullable   = gc_type_desc__is_nullable(field->type_desc);

// Same data via the accessor helpers:
u32_t same_id   = gc_program_type_field__get_type_id(field);   // == field_type_id
u32_t same_desc = gc_program_type_field__get_type_desc(field); // == field->type_desc

// Follow the descriptor to the field's full program type (e.g. for codegen).
const gc_program_type_t *field_type = gc_program__get_program_type(prog, field_type_id);

// Field name as an interned string.
gc_string_t *name = gc_program_type_field__get_name(field, prog);
```

#### Extracting a field's `@format` pragma

When serializing/parsing temporal fields, resolve the per-field format (custom format string, DurationUnit, TimeZone) with `gc_program_type__extract_field_format`. It writes into a caller-owned `gc_program_type_field_format_t` and uses a scratch buffer plus a default timezone fallback. Grounded in `csv.c` and `json_reader.c`.

```c
gc_program_type_field_format_t fmt;
gc_program_type__extract_field_format(type, field, csv->tz, gc_machine__get_buffer(ctx),
                                      gc_machine__program(ctx), &fmt);

if (fmt.format != NULL) {
    col->format = fmt.format;      // custom format string from @format
}
if (fmt.tz != csv->tz) {
    col->tz = fmt.tz;              // overridden zone (dtz zone index)
}
if (fmt.has_unit) {               // else fmt.unit is only the default (microseconds)
    col->unit = fmt.unit;         // gc_duration_unit_t (e.g. gc_duration_unit_seconds)
}
```

#### Iterating a module's functions and reading symbols

The program tables can be walked directly. Each module keeps a function offset table indexing into `program->functions.data`; `gc_program__get_symbol` turns a name offset into a string. Grounded in the test runner (`cli/test.c`).

```c
for (u32_t i = 0; i < mod->functions.table.size; i++) {
    u32_t fn_off = mod->functions.table.data[i];
    const gc_program_function_t *fn = program->functions.data + fn_off;

    const gc_string_t *fn_name = gc_program__get_symbol(program, fn->name_off);
    if (fn_name->size == 5 && strcmp(fn_name->buffer, "setup") == 0) {
        // ... found the module's setup() function
    }

    // Inspect parameters by index.
    for (u32_t p = 0; p < fn->nb_params; p++) {
        gc_function_param_t param;
        if (gc_program_function__get_param_by_off(fn, p, ¶m)) {
            const gc_string_t *pname = gc_program__get_symbol(program, param.name);
            u32_t ptype_id = gc_type_desc__to_type_id(param.type_desc);
            (void) pname; (void) ptype_id;
        }
    }
}
```

#### Resolving a CLI argument: symbol -> module

Resolution functions return `0` to signal "not found"; chain them and check each step. From `cli/test.c`.

```c
u32_t symb_off = gc_program__resolve_symbol(program, cli_arg, strlen(cli_arg));
if (symb_off != 0) {
    u32_t mod_off = gc_program__resolve_module(program, symb_off);
    if (mod_off != 0) {
        gc_program_module_t *mod = program->modules.table.data + mod_off;
        // run all tests in that module ...
    }
}
```


---

<a id="gclog-h"></a>
## gc/log.h — Logging

Structured logging from both VM (machine) and host contexts. Emitted records are decorated with the level, ISO timestamp, user/task ids, and (when emitted from a VM frame) the current `module::Type::fn`. Records are appended to the host log. **As of 8.4 the runtime writes them to the `log` stream — `files/root/streams/log.ndjson`, one JSON `runtime::Log` object per line — via `gc/stream.h`** (registered at host init as root, no callback, buffered: records reach the file once `--log_flush_size` (64KB) is pending or at the latest `--log_flush_step` (1s) later, at once on an `error` record with `--log_flush_on_error`; a killed process loses what is still buffered), replacing `files/root/log.csv`; the `gc/log.h` header comment still says "CSV record" but that is stale. Calls return immediately when `level` exceeds the configured threshold, so it is safe to use the convenience helpers in hot paths.

### Log Levels

```c
typedef enum gc_log_level {
    gc_log_level_none  = 0,
    gc_log_level_error = 1,
    gc_log_level_warn  = 2,
    gc_log_level_info  = 3,
    gc_log_level_trace = 4
} gc_log_level_t;
```

**Breaking (8.4, upstream `99b9ebb08`): `gc_log_level_perf` is removed and `gc_log_level_trace` is now `4` (was `5`).** Code naming `gc_log_level_perf` no longer compiles; code comparing raw numeric levels must be rebuilt. Runtime metrics no longer ride on the log: they are separate CSV streams switched on by `--metrics` (`host`, `task`, `http`; see `gc_env_options__metrics` in [api_runtime_storage.md](api_runtime_storage.md)). Use `info` or `trace` for what used to be logged at `perf`.

### Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `gc_log__level` | `gc_log_level_t gc_log__level(const gc_host_t *host)` | Return the host-configured log level threshold. |
| `gc_log__is_tty` | `bool gc_log__is_tty(const gc_host_t *host)` | Return `true` if the host log destination is a TTY (controls coloured output). |
| `gc_log__enabled` | `bool gc_log__enabled(const gc_host_t *host, gc_log_level_t level)` | Convenience check: `true` iff `level` would be emitted. |
| `gc_log__machine` | `void gc_log__machine(gc_machine_t *ctx, gc_log_level_t level, gc_slot_t value, gc_type_t value_type)` | Emit a record from a VM context, formatting `value` according to its type. |
| `gc_log__machinef` | `void gc_log__machinef(gc_machine_t *ctx, gc_log_level_t level, const char *cstr)` | Emit a NUL-terminated C-string record from a VM context. |
| `gc_log__host` | `void gc_log__host(gc_host_t *host, gc_log_level_t level, gc_buffer_t *body)` | Emit a record from a host context (no VM frame). The buffer is left cleared on return. |
| `gc_log__hostf` | `void gc_log__hostf(gc_host_t *host, gc_log_level_t level, const char *cstr)` | Emit a NUL-terminated C-string record from a host context. |

### Usage Examples

**Host-context logging (CLI / no VM frame).** Build the message into a `gc_buffer_t`, then emit it. `gc_log__host` clears the buffer on return, so reuse it directly for the next record:

```c
// from a host context (e.g. a CLI command): report progress and warnings.
// gc_host__get_global() returns the process-wide host when you have no ctx.
gc_host_t *host = gc_host__get_global();
gc_buffer_t *buf = gc_buffer__create(gc_host__allocator(host));
gc_buffer__add_cstr(buf, "GreyCat is serving on port: ");
gc_buffer__add(buf, (gc_slot_t) {.i64 = port}, gc_type_int, gc_host__program(host));
gc_log__host(host, gc_log_level_info, buf);  // buffer left cleared on return

gc_buffer__add_cstr(buf, "server ready");
gc_log__host(host, gc_log_level_warn, buf);
```

**Convenience C-string helpers.** When you already hold a NUL-terminated string, skip the buffer dance with `gc_log__hostf` (host) or `gc_log__machinef` (VM):

```c
// host context
gc_log__hostf(host, gc_log_level_error, "failed to open store");

// VM context (inside a native function with a gc_machine_t *ctx)
gc_log__machinef(ctx, gc_log_level_trace, "entering native handler");
```

Both return immediately when `level` exceeds the configured threshold, so they are cheap to leave in hot paths.

**VM-context structured logging.** `gc_log__machine` formats a `gc_slot_t` according to its `gc_type_t` and decorates the TTY line with the current frame's `module::Type::fn`. Guard expensive object construction with `gc_log__enabled` so you allocate nothing when the level is suppressed; mark/unmark the temporary object across the call:

```c
if (gc_log__enabled(gc_machine__get_host(ctx), gc_log_level_trace)) {
    gc_object_t *usage = gc_machine__create_object(ctx, gc_mymod_UsageStat);
    gc_object__set_at(usage, gc_mymod_UsageStat_read_bytes,
                      (gc_slot_t) {.u64 = stat->read_bytes}, gc_type_int, ctx);
    gc_object__set_at(usage, gc_mymod_UsageStat_write_bytes,
                      (gc_slot_t) {.u64 = stat->write_bytes}, gc_type_int, ctx);
    gc_log__machine(ctx, gc_log_level_trace, (gc_slot_t) {.object = usage}, gc_type_object);
    gc_object__un_mark(usage, ctx);
}
```

You can also log a primitive slot directly, without allocating an object:

```c
gc_slot_t arg      = gc_machine__get_param(ctx, 0);
gc_type_t arg_type = gc_machine__get_param_type(ctx, 0);
gc_log__machine(ctx, gc_log_level_error, arg, arg_type);
```

**Inspecting the configured level / TTY.** `gc_log__level` returns the threshold (useful for opting into verbose paths only under `trace`); `gc_log__is_tty` reports whether the destination is a terminal, which callers use to decide between coloured/interactive output and plain log lines:

```c
const bool trace = (gc_log__level(gc_machine__get_host(ctx)) == gc_log_level_trace);
if (trace) {
    // gather and emit detailed diagnostics only under trace
}

gc_host_t *host = gc_host__get_global();   // or gc_machine__get_host(ctx) in a VM frame
if (gc_log__is_tty(host)) {
    // emit hyperlinked / coloured output directly to the terminal
} else {
    gc_log__hostf(host, gc_log_level_info, "ready");
}
```


---

## Conventions & Patterns

### Naming Conventions

- **Types:** `gc_{module}_{name}_t` (e.g., `gc_buffer_t`, `gc_tensor_t`)
- **Functions:** `gc_{module}__{verb}` (e.g., `gc_buffer__add_str`, `gc_object__get_at`)
- **Constants/Macros:** `GC_{MODULE}_{NAME}` (e.g., `GC_CORE_TENSOR_DIM_MAX`)
- **Well-known core type ids:** `prog->core.{TypeName}` (e.g., `prog->core.Array`; the old `gc_core_{TypeName}` globals are gone)
- Double underscore `__` separates the type/module from the method name

### Native Function Pattern

```c
void my_native_function(gc_machine_t *ctx) {
    // 1. Get parameters
    gc_slot_t param0 = gc_machine__get_param(ctx, 0);
    gc_type_t type0 = gc_machine__get_param_type(ctx, 0);

    // 2. Access `this` for instance methods
    gc_slot_t self_slot = gc_machine__this(ctx);
    gc_object_t *self = self_slot.object;

    // 3. Read object fields
    gc_type_t field_type;
    gc_slot_t field_val = gc_object__get_at(self, FIELD_OFFSET, &field_type, ctx);

    // 4. Do computation...

    // 5. Set result
    gc_slot_t result = {.i64 = 42};
    gc_machine__set_result(ctx, result, gc_type_int);
}
```

### Memory Rules

- **Per-call allocations** (`gc_alloc__malloc(gc_machine__allocator(ctx), sz)`): Default for anything scoped to a single native call. Freed by caller when the call ends.
- **Global allocations** (`gc_alloc__malloc(gc_host__global_allocator(), sz)`): Use for module-level state initialized in `lib_start` / freed in `lib_stop`. Requires your own mutex when shared across workers.
- **Object creation** (`gc_machine__create_object`): Use for GreyCat objects — they are managed by the GC.
- **Mark/Unmark**: When you receive a marked object (e.g., from `gc_array__remove_at`), you must `gc_object__un_mark` it when you're done if you don't want to keep it alive.
