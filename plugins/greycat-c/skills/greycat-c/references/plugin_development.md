# GreyCat Native Plugin Development Guide

Practical guide for building GreyCat plugins in C

## Table of Contents

1. [Plugin Architecture](#plugin-architecture)
2. [Project Structure](#project-structure)
3. [CMake Build Configuration](#cmake-build-configuration)
4. [GCL Type Definitions](#gcl-type-definitions)
5. [Native Function Implementation](#native-function-implementation)
6. [Code Generation (nativegen)](#code-generation-nativegen)
7. [Library Lifecycle Hooks](#library-lifecycle-hooks)
8. [Custom Type Configuration](#custom-type-configuration)
9. [Global State Management](#global-state-management)
10. [Memory Management Patterns](#memory-management-patterns)
11. [Working with Parameters](#working-with-parameters)
12. [Returning Results](#returning-results)
13. [Error Handling](#error-handling)
14. [Working with Strings](#working-with-strings)
15. [Working with Arrays](#working-with-arrays)
16. [Working with Tensors](#working-with-tensors)
17. [Working with Buffers](#working-with-buffers)
18. [Enum Mapping Pattern](#enum-mapping-pattern)
19. [Object Boxing Pattern](#object-boxing-pattern)
20. [Thread Safety](#thread-safety)
21. [Complete Example: Building a Plugin](#complete-example-building-a-plugin)

---

## Plugin Architecture

A GreyCat native plugin consists of:

1. **GCL definitions** (`.gcl`) - Type and function declarations in GreyCat language
2. **C implementation** (`.c/.h`) - Native function bodies
3. **Code generation** (`nativegen.c/h`) - Bridges GCL types to C symbols
4. **Build system** (`CMakeLists.txt`) - Produces the shared library `<name>.so` / `.dylib` / `.dll` (was `.gclib` before 9.0)

The flow:
```
.gcl types/functions → nativegen resolves symbols → .c implements functions → lib/<name>/<name>.so (.dylib, .dll)
```

## Project Structure

```
my_plugin/
├── CMakeLists.txt              # Build configuration
├── include/
│   └── my_plugin/
│       └── my_module.h         # Module-specific headers
├── src/
│   ├── nativegen.h             # Generated (`greycat codegen c`): extern declarations, field offsets
│   ├── nativegen.c             # Generated: symbol resolution, linking, gc_library_init
│   ├── my_module.c             # Native function implementations
│   └── my_module_helpers.c     # Additional implementation files
├── example/
│   └── example.gcl             # Usage examples
└── test/
    └── test.gcl                # Tests
```

## CMake Build Configuration

```cmake
cmake_minimum_required(VERSION 3.11)
project(my_plugin VERSION 0.0.0 LANGUAGES C)

# Source files
set(SOURCES
    src/nativegen.c
    src/my_module.c
)

# Create shared library module
add_library(${PROJECT_NAME} MODULE ${SOURCES})

# Include paths
target_include_directories(${PROJECT_NAME} PRIVATE include src)
target_include_directories(${PROJECT_NAME} PRIVATE ${GREYCAT_INCLUDE})

# Link greycat library
if (LINUX)
    target_link_libraries(${PROJECT_NAME} ${GREYCAT_LIB})
elseif (APPLE)
    target_link_libraries(${PROJECT_NAME} ${GREYCAT_LIB})
elseif (WIN32)
    target_link_libraries(${PROJECT_NAME} ${GREYCAT_LIB})
endif ()

# Output as <name>.so / .dylib / .dll, no `lib` prefix.
# SUFFIX must be CMAKE_SHARED_LIBRARY_SUFFIX: a MODULE target alone takes .so on macOS.
set_target_properties(${PROJECT_NAME} PROPERTIES
    NO_SONAME ON
    PREFIX ""
    SUFFIX ${CMAKE_SHARED_LIBRARY_SUFFIX}
    POSITION_INDEPENDENT_CODE ON
    OUTPUT_NAME ${PROJECT_NAME}
)
install(TARGETS ${PROJECT_NAME} DESTINATION "${CMAKE_SOURCE_DIR}/lib/${PROJECT_NAME}")
```

**Breaking (upstream `a01c7a47a`):** GreyCat loads `lib/<name>/<name>.so` (`.dylib` on macOS, `.dll` on Windows), no longer `lib/<name>/<name>.gclib`; a project holding only the `.gclib` fails with a message naming both files. `project` is a reserved library name. Other shared objects the natives need may sit beside it in `lib/<name>/`, found through `-Wl,-rpath,$ORIGIN` (`@loader_path` on macOS). `lib/<name>/native/` holds the compiled GCL functions of the library (`greycat build --native --lib=<name>`), a separate file.

## GCL Type Definitions

Define your types and native function signatures in GCL:

```gcl
// my_module.gcl
type ModelParams {
    n_gpu_layers: int;
    use_mmap: bool?;
    n_threads: int?;
}

type Model {
    // Native functions (implemented in C, no body in GCL)
    static native fn load(id: String, path: String, params: ModelParams?): Model;
    native fn embed(text: String, tensor_type: TensorType): Tensor;
    native fn tokenize(text: String): Array<int>;
    static native fn free(id: String);
}
```

## Native Function Implementation

### Function Signature Convention

All native functions follow the same signature:

```c
void gc_<module>_<Type>__<methodName>(gc_machine_t *ctx)
```

- Double underscore `__` separates type from method
- Always takes `gc_machine_t *ctx` as sole parameter
- Returns void (result set via `gc_machine__set_result`)

### Nativegen Naming Convention (CRITICAL)

When GCL code declares a `native` function, the GreyCat compiler auto-generates `nativegen.c` and `nativegen.h`. These files contain `extern` declarations with **exact symbol names** that the runtime resolves at dlopen time. Your C function names **MUST match exactly** or you'll get `undefined symbol` errors at runtime.

**The naming formula:**

| GCL Declaration | C Function Name |
|----------------|-----------------|
| Type method: `native fn foo()` in type `MyType` in module `my_module` | `gc_my_module_MyType__foo` |
| Module function: `native fn bar()` in module `my_module` | `gc_my_module__bar` |

**Rules:**
1. `<module>` = the GCL module name (from the file's module path), using underscores as-is
2. `<Type>` = the GCL type name **exactly as written** (PascalCase preserved)
3. `__` (double underscore) separates the type from the method name
4. `<methodName>` = the GCL method name **exactly as written** (camelCase preserved)
5. Do NOT use snake_case for the method name — keep the GCL casing

**Example — GCL to C mapping:**

```gcl
// File: lib/my_plugin/text_normalizer/TextNormalizer.gcl
// Module: text_normalizer

abstract type TextNormalizer {
    native static fn rejoinHyphenatedWords(text: String): String;
    native static fn stripHtmlTags(text: String): String;
    native static fn normalizeAdvancedWithMaps(text: String, options: NormOptions, ...): String;
}
```

```c
// nativegen.h auto-generates:
extern void gc_text_normalizer_TextNormalizer__rejoinHyphenatedWords(gc_machine_t *ctx);
extern void gc_text_normalizer_TextNormalizer__stripHtmlTags(gc_machine_t *ctx);
extern void gc_text_normalizer_TextNormalizer__normalizeAdvancedWithMaps(gc_machine_t *ctx);

// Your C implementations MUST use these exact names:
void gc_text_normalizer_TextNormalizer__rejoinHyphenatedWords(gc_machine_t *ctx) { ... }
void gc_text_normalizer_TextNormalizer__stripHtmlTags(gc_machine_t *ctx) { ... }
void gc_text_normalizer_TextNormalizer__normalizeAdvancedWithMaps(gc_machine_t *ctx) { ... }
```

**Common mistake:** Using a custom naming convention like `gc_text_search_normalizer_rejoin_hyphenated_words` instead of the nativegen-expected `gc_text_normalizer_TextNormalizer__rejoinHyphenatedWords`. This compiles but fails at runtime with `undefined symbol` errors during dlopen.

### Static vs Instance Methods

```c
// Static method: gc_module_Type__method(ctx)
// Parameters start at offset 0
void gc_mymod_Model__load(gc_machine_t *ctx) {
    gc_slot_t param0 = gc_machine__get_param(ctx, 0);  // first param
}

// Instance method: gc_module_Type__method(ctx)
// 'this' is available via gc_machine__this()
void gc_mymod_Model__embed(gc_machine_t *ctx) {
    gc_slot_t self = gc_machine__this(ctx);
    gc_object_t *this_obj = self.object;

    gc_slot_t param0 = gc_machine__get_param(ctx, 0);  // first param after self
}
```

### Module-Level Functions

For functions that are not methods on a type (module-level functions in GCL), use `gc_program__link_mod_fn` instead of `gc_program__link_type_fn`:

```c
// GCL declaration:   native fn my_module_fn(x: int): int;
// C implementation:  void gc_mymod__my_module_fn(gc_machine_t *ctx) { ... }
// Linking:           gc_program__link_mod_fn(prg, mymod, fn_ptr, symbol)
```

## Code Generation (nativegen)

### nativegen.h - Type and Field Offset Declarations

```c
#pragma once
#include <greycat.h>

// Module-level type IDs (resolved at link time)
extern u32_t gc_mymod_Model;
extern u32_t gc_mymod_ModelParams;

// Enum entries of the library's own enums (9.0): resolved BY NAME at link to the program's position
// of the entry, whatever order the store gave the enum. UINT32_MAX until linked. Not compile-time
// constants: compare with if/else, not `case` labels. (The old `gc_<mod>_<Enum>(name)` slot macro is gone;
// TensorType / DurationUnit / TimeZone name no entries -- convert them through prog->enums.)
extern u32_t gc_mymod_PoolingType_none;
extern u32_t gc_mymod_PoolingType_mean;
extern u32_t gc_mymod_PoolingType_cls;

// Field offsets for ModelParams
#define gc_mymod_ModelParams_n_gpu_layers 0
#define gc_mymod_ModelParams_use_mmap 1
#define gc_mymod_ModelParams_n_threads 2

// Parameter access macros for Model::load(id, path, params)
#define gc_mymod_Model_load_id(ctx)         (gc_machine__get_param(ctx, 0))
#define gc_mymod_Model_load_id_type(ctx)    (gc_machine__get_param_type(ctx, 0))
#define gc_mymod_Model_load_path(ctx)       (gc_machine__get_param(ctx, 1))
#define gc_mymod_Model_load_path_type(ctx)  (gc_machine__get_param_type(ctx, 1))
#define gc_mymod_Model_load_params(ctx)     (gc_machine__get_param(ctx, 2))
#define gc_mymod_Model_load_params_type(ctx)(gc_machine__get_param_type(ctx, 2))

// Declare native function implementations
extern void gc_mymod_Model__load(gc_machine_t *ctx);
extern void gc_mymod_Model__embed(gc_machine_t *ctx);
extern void gc_mymod_Model__tokenize(gc_machine_t *ctx);
extern void gc_mymod_Model__free(gc_machine_t *ctx);
```

### nativegen.c - Symbol Resolution and Linking

```c
#include "nativegen.h"

// Type IDs (initialized during linking)
u32_t gc_mymod_Model = 0;
u32_t gc_mymod_ModelParams = 0;

// Forward declare the native link function
extern bool gc_lib_my_plugin__link_native(gc_program_t *prog, gc_program_library_t *lib);

// Link function, given to the runtime by gc_library_init below. The generated file does the same work with
// static tables and loops instead of one statement per name; this is the unrolled equivalent.
static bool gc_nativegen__link(gc_program_t *prg, gc_program_library_t *lib) {
    bool res = true;

    // Core type ids (any/String/Array/Tensor/...) are per program and already resolved by the
    // runtime into prg->core (gc_program__resolve_core_types) — read prg->core.Array etc.;
    // there are no gc_core_* globals to fill anymore (removed in 8.4).

    // Resolve this plugin's module
    u32_t mymod = gc_program__resolve_module(prg,
        gc_program__resolve_symbol(prg, "mymod", 5));
    res &= (mymod != 0);

    // Resolve this plugin's types
    gc_mymod_Model = gc_program__resolve_type(prg, mymod,
        gc_program__resolve_symbol(prg, "Model", 5));
    res &= (gc_mymod_Model != 0);

    gc_mymod_ModelParams = gc_program__resolve_type(prg, mymod,
        gc_program__resolve_symbol(prg, "ModelParams", 11));
    res &= (gc_mymod_ModelParams != 0);

    // 9.0: enum entries resolved by name (generated for each entry of the library's enums)
    // res &= gc_program__resolve_enum_entry(prg, gc_mymod_PoolingType, "mean", 4, &gc_mymod_PoolingType_mean);

    // Link native function implementations
    res &= gc_program__link_type_fn(prg, gc_mymod_Model,
        (gc_program_function_body_t *)gc_mymod_Model__load,
        gc_program__resolve_symbol(prg, "load", 4));

    res &= gc_program__link_type_fn(prg, gc_mymod_Model,
        (gc_program_function_body_t *)gc_mymod_Model__embed,
        gc_program__resolve_symbol(prg, "embed", 5));

    res &= gc_program__link_type_fn(prg, gc_mymod_Model,
        (gc_program_function_body_t *)gc_mymod_Model__tokenize,
        gc_program__resolve_symbol(prg, "tokenize", 8));

    res &= gc_program__link_type_fn(prg, gc_mymod_Model,
        (gc_program_function_body_t *)gc_mymod_Model__free,
        gc_program__resolve_symbol(prg, "free", 4));

    // For module-level functions (not type methods), use gc_program__link_mod_fn:
    // res &= gc_program__link_mod_fn(prg, mymod,
    //     (gc_program_function_body_t *)gc_mymod__my_module_fn,
    //     gc_program__resolve_symbol(prg, "my_module_fn", 12));

    if (!res) {
        return false;
    }

    // Call native setup (type configuration, hooks)
    return gc_lib_my_plugin__link_native(prg, lib);
}

// The one symbol greycat looks up in a shared object (gc/library.h)
static const gc_library_t gc_nativegen_library = {
    .format = GC_LIBRARY_FORMAT,
    .version = "9.0",               // the greycat that ran codegen; another major is refused at load
    .link = gc_nativegen__link,
};
GC_LIB_ENTRY const gc_library_t *gc_library_init(void) {
    return &gc_nativegen_library;
}
```

**Breaking (upstream `a01c7a47a`):** the entry point is `gc_library_init`, the same in every library; GreyCat no longer looks up `gc_lib_<name>__link`. Run `greycat codegen c` again and rebuild. The function you write, `gc_lib_<name>__link_native`, keeps its name and signature.

## Library Lifecycle Hooks

### Hook Types

```c
// Function type (not a pointer typedef) — defined in program.h
typedef bool(gc_hook_function_t)(gc_program_library_t *lib, gc_program_t *prog, void **user_data);
```

### Setting Hooks

```c
bool gc_lib_my_plugin__link_native(gc_program_t *prog, gc_program_library_t *lib) {
    // Set library-level hooks (called once for the process)
    gc_program_library__set_lib_hooks(lib, lib_start, lib_stop);

    // Set worker-level hooks (called for each worker thread)
    gc_program_library__set_worker_hooks(lib, worker_start, worker_stop);

    // Optional CLI hook (see "CLI Hooks" below) — omit if unused
    gc_program_library__set_codegen_hook(lib, lib_codegen);

    // Configure custom types (see next section)
    gc_program_type__configure(prog, gc_mymod_Model,
                               sizeof(gc_mymod_model_t),
                               gc_mymod_Model__finalize);

    return true;
}
```

### Library Start/Stop (Global)

```c
// Cached plugin-global allocator. Use this for any allocation that must
// outlive a single native call.
static gc_allocator_t *g_alloc;

static bool lib_start(gc_unused gc_program_library_t *lib,
                       gc_unused gc_program_t *prog,
                       gc_unused void **user_data) {
    // Initialize global state (called once on startup)
    g_alloc = gc_host__global_allocator();  // shorthand for gc_host__allocator(gc_host__get_global())
    global_state = (my_global_state_t *)gc_alloc__calloc(g_alloc, sizeof(my_global_state_t));
    pthread_mutex_init(&global_state->lock, NULL);

    // Initialize third-party libraries
    some_library_init();

    return true;  // false = abort startup
}

static bool lib_stop(gc_unused gc_program_library_t *lib,
                      gc_unused gc_program_t *prog,
                      gc_unused void **user_data) {
    // Cleanup global state (called once on shutdown)
    some_library_cleanup();
    pthread_mutex_destroy(&global_state->lock);
    gc_alloc__free(g_alloc, global_state, sizeof(my_global_state_t));

    return true;
}
```

Since upstream `57512d579` the stop hook runs **before** the runtime frees its host, at the end of every command, so it may still reach `gc_host__get_global()` / `gc_host__global_allocator()` / `gc_host__allocator()` (it read freed memory before).

**Exported symbols (same commit):** `bin/greycat` exports only the `gc_*` ABI (plus, on Linux, the jemalloc allocator: `malloc`, `free`, ...). The C libraries it embeds (LMDB, miniz, utf8proc, isocline, subprocess) are no longer visible: a plugin using one must vendor or link its own copy, which it now really runs.

### Worker Start/Stop (Per-Thread)

```c
static bool worker_start(gc_unused gc_program_library_t *lib,
                          gc_unused gc_program_t *prog,
                          gc_unused void **user_data) {
    // Initialize per-worker state (thread-local)
    return true;
}

static bool worker_stop(gc_unused gc_program_library_t *lib,
                         gc_unused gc_program_t *prog,
                         gc_unused void **user_data) {
    // Cleanup per-worker state
    return true;
}
```

### Task-Bound Processes and Threads

**New (upstream `a01c7a47a`).** A library ties what it starts to the task that asked for it, so a cancel, a timeout or the stop of the server cleans it up:

```c
// program.h: typedef void(gc_task_end_hook_t)(gc_program_library_t *lib, gc_machine_t *ctx, u64_t task_key);

// Runs on the worker once the code of the task is over, before it commits, for tasks whose key was asked.
static void task_end(gc_unused gc_program_library_t *lib, gc_machine_t *ctx, u64_t task_key) {
    while (my_threads_running(task_key)) {
        if (gc_task__interrupted(ctx)) {     // cancelled meanwhile: stop waiting politely
            my_threads_abort(task_key);
        }
        my_threads_wait_a_bit(task_key);
    }
}

void gc_mymod__run_tool(gc_machine_t *ctx) {
    const u64_t key = gc_task__key(ctx);     // 0 outside a task; also enables task_end for this task
    const i64_t pid = my_spawn_tool();
    gc_task__attach_process(key, pid);       // before the library may reap it; it still reaps it itself
    my_wait_tool(pid);                       // returns early when a cancel stops the process
}

// in gc_lib_my_plugin__link_native:
gc_program_library__set_task_end_hook(lib, task_end);
```

On stop, a library still busy after 2 s gets its child processes stopped, and the process exits without it after 10 s: a blocking native call should poll `gc_task__interrupted`.

### CLI Hooks (Codegen)

**9.0: the install hook was removed** (`gc_program_library__set_install_hook` and `gc_program_library_t.install` are gone): `greycat install` now only downloads — no build, no handover, no install hooks. Move post-install setup (fetching model weights, provisioning `files/`) into `lib_start`, guarded so it runs once; `gc_host__run_function(host)` tells a start hook which function `greycat run` (and `backup` / `stats` / `token` / `user` without a server) is about to call (0 otherwise), so heavy setup can be skipped for unrelated commands.

One optional hook lets a native library extend the `greycat` CLI itself, with the same `gc_hook_function_t` signature as the lifecycle hooks:

```c
gc_program_library__set_codegen_hook(lib, lib_codegen);
```

A `NULL` hook simply means the library opts out.

**Codegen hook** — makes the library itself a generator for `greycat codegen <lang>`. Dispatch is
by name: `<lang>` is resolved as a symbol and matched against library names, so a library named
`python` backs `greycat codegen python`. It is also tried during bare `greycat codegen`
(auto-detection). A `NULL` codegen hook means "this generator is unavailable" — the auto-detect
path skips it silently, while an explicit request reports the link failure. Returning `false`
yields `library codegen error for <lang>`.

```c
static bool lib_codegen(gc_unused gc_program_library_t *lib,
                        gc_program_t *prog,
                        gc_unused void **user_data) {
    (void) prog;
    // Emit bindings for the compiled program; return false on failure.
    return true;
}
```

The built-in `c`, `ts`, `java`, `rust` and legacy `python2` generators are native to the CLI and do
**not** go through this hook.

## Custom Type Configuration

When your GCL type wraps a C struct with extra data (e.g., a pointer to a third-party library object), use `gc_program_type__configure`:

### Define the C Struct

```c
typedef struct {
    gc_object_t header;         // REQUIRED: must be first field
    struct some_lib_handle *handle;  // Your custom data
    const char *cached_name;
    u32_t ref_count;
} gc_mymod_model_t;
```

### Configure the Type

```c
gc_program_type__configure(prog, gc_mymod_Model,
                           sizeof(gc_mymod_model_t),      // Total struct size
                           gc_mymod_Model__finalize);      // Cleanup callback
```

### Implement Finalizer

```c
static void gc_mymod_Model__finalize(gc_object_t *self, gc_unused gc_machine_t *ctx) {
    gc_mymod_model_t *model = (gc_mymod_model_t *)self;
    if (model->handle != NULL) {
        some_lib_free(model->handle);
        model->handle = NULL;
    }
    if (model->cached_name != NULL) {
        // cached_name was allocated with g_alloc in lib_start/native paths,
        // so free it with the matching allocator and size.
        gc_alloc__free(g_alloc, (void *)model->cached_name, model->cached_name_len);
        model->cached_name = NULL;
    }
}
```

## Global State Management

### Thread-Safe Global Store Pattern

```c
typedef struct {
    char *id;
    struct some_handle *handle;
} my_store_entry_t;

typedef struct {
    pthread_mutex_t lock;
    my_store_entry_t *entries;
    u32_t nb_entries;
} my_global_store_t;

my_global_store_t *global_store;  // Initialized in lib_start

// Find by ID (called with lock held)
static i32_t find_by_id(const gc_string_t *id) {
    for (u32_t i = 0; i < global_store->nb_entries; i++) {
        if (strcmp(global_store->entries[i].id, id->buffer) == 0) {
            return (i32_t)i;
        }
    }
    return -1;
}

// Usage in native function
void gc_mymod_Model__load(gc_machine_t *ctx) {
    pthread_mutex_lock(&global_store->lock);

    gc_string_t *id = (gc_string_t *)gc_mymod_Model_load_id(ctx).object;
    i32_t idx = find_by_id(id);

    if (idx < 0) {
        // Not found, create new entry...
        // Grow array using gc_alloc__realloc(g_alloc, ...), or malloc+memcpy+free against g_alloc.
    }

    // Return result...
    pthread_mutex_unlock(&global_store->lock);
}
```

## Memory Management Patterns

### Allocator Selection (required)

Every allocation must be routed to one of two allocators — pick the one whose lifetime matches the data:

| Allocator | Lifecycle | When to use |
|-----------|-----------|-------------|
| `((gc_ctx_t *)ctx)->allocator` (or `gc_machine__allocator(ctx)`) | Bound to the current native call | Scratch buffers, intermediate arrays, per-call strings. Default inside any native function. |
| `gc_host__allocator(gc_host__get_global())` (or the shorthand `gc_host__global_allocator()`) | Plugin-global, persists across threads and calls | Module-level state allocated in `lib_start`, freed in `lib_stop`. Requires your own mutex when multiple workers touch it. |

Cache the global one in `lib_start`:

```c
static gc_allocator_t *g_alloc;    // plugin-global
// in lib_start:  g_alloc = gc_host__global_allocator();  // = gc_host__allocator(gc_host__get_global())
```

**Allocation mechanics** (`gc_alloc__malloc(a, size)` / `gc_alloc__free(a, ptr, size)` — size required on free — plus `gc_alloc__calloc`/`gc_alloc__realloc`, and the per-call scratch vs. `lib_start`/`lib_stop` global-state examples) are documented in **api_memory_text.md** (`gc/alloc.h`). Plugin rule of thumb: temporaries use the per-call allocator `((gc_ctx_t *)ctx)->allocator` (or `gc_machine__allocator(ctx)`); persistent global state uses the cached `g_alloc` (from `gc_host__global_allocator()`) under your mutex and is freed in `lib_stop`.

To avoid allocation entirely for scratch raw bytes, reuse the machine's scratch buffer: `gc_machine__get_buffer(ctx)` → `gc_buffer__clear(buf)` → `gc_buffer__prepare(buf, needed_bytes)`, then write `buf->data` directly (see `gc/buffer.h` in api_memory_text.md, and the Tokenization Retry pattern below).

### Dynamic Array Growth Pattern

```c
// Grow a global array by 1 element — use the plugin-global allocator cached in lib_start.
size_t old_bytes = global_store->nb_entries * sizeof(my_store_entry_t);
size_t new_bytes = (global_store->nb_entries + 1) * sizeof(my_store_entry_t);

my_store_entry_t *new_entries = (my_store_entry_t *)gc_alloc__realloc(
    g_alloc, global_store->entries, old_bytes, new_bytes);

// Initialize the newly appended slot
my_store_entry_t *new_entry = new_entries + global_store->nb_entries;
new_entry->id = (char *)gc_alloc__malloc(g_alloc, id->size + 1);
new_entry->id_size = id->size + 1;   // remember size for the eventual free
memcpy(new_entry->id, id->buffer, id->size);
new_entry->id[id->size] = '\0';

global_store->entries = new_entries;
global_store->nb_entries += 1;
```

## Working with Parameters

### Type Checking Parameters

```c
void my_function(gc_machine_t *ctx) {
    gc_type_t type0 = gc_machine__get_param_type(ctx, 0);

    if (type0 == gc_type_null) {
        // Parameter is null (nullable parameter not provided)
        return;
    }

    if (type0 == gc_type_int) {
        i64_t value = gc_machine__get_param(ctx, 0).i64;
    } else if (type0 == gc_type_float) {
        f64_t value = gc_machine__get_param(ctx, 0).f64;
    } else if (type0 == gc_type_bool) {
        bool value = gc_machine__get_param(ctx, 0).b;
    } else if (type0 == gc_type_object) {
        gc_object_t *obj = gc_machine__get_param(ctx, 0).object;
    } else if (type0 == gc_type_static_field) {
        // Enum value: .tu32.right is the enum variant index (ordinal)
        u32_t enum_val = gc_machine__get_param(ctx, 0).tu32.right;
    }

    // ⚠️  COMMON BUG: GCL enums are gc_type_static_field, NOT gc_type_int.
    // Using gc_type_int to read an enum parameter will ALWAYS hit the default
    // fallback because the type check fails silently. The enum ordinal is in
    // .tu32.right, NOT .i64. This is the #1 cause of "enum variant is ignored"
    // bugs in native functions.
    //
    //   WRONG:  (gc_machine__get_param_type(ctx, 0) == gc_type_int) ? slot.i64 : 0
    //   RIGHT:  (gc_machine__get_param_type(ctx, 0) == gc_type_static_field) ? (i64_t)slot.tu32.right : 0

    // Check object type with inheritance support
    if (type0 == gc_type_object) {
        gc_object_t *obj = gc_machine__get_param(ctx, 0).object;
        if (gc_object__is_instance_of(obj, gc_mymod_Model, ctx)) {
            // obj is an instance of Model or a subtype
        }
    }
}
```

### Reading Object Fields (Optional/Nullable Parameters)

For nullable fields (declared with `?` in GCL), use the nullable bitset macros from `object.h`:

```c
// Nullable bitset macros (from object.h):
//   gc_object__is_not_null(bitset, offset)  — returns 1 if field is set, 0 if null
//   gc_object__set_not_null(bitset, offset) — mark field as non-null
//   gc_object__set_null(bitset, offset)     — mark field as null

void apply_params(gc_object_t *params, gc_machine_t *ctx) {
    if (params == NULL) return;

    const gc_program_t *prog = gc_machine__program(ctx);
    const gc_program_type_t *type = gc_program__get_program_type(prog, params->type_id);
    gc_object_data_t data = gc_object__segments(params, type);

    gc_type_t field_type;
    gc_slot_t field_val;

    // Non-nullable field: always read directly
    field_val = gc_object__get_at(params, gc_mymod_ModelParams_n_gpu_layers,
                                   &field_type, ctx);
    if (field_type == gc_type_int) {
        i64_t n_gpu_layers = field_val.i64;
        // Use value...
    }

    // Nullable field: check bitset before reading
    if (gc_object__is_not_null(data.nullable_bitset, gc_mymod_ModelParams_use_mmap)) {
        field_val = gc_object__get_at(params, gc_mymod_ModelParams_use_mmap,
                                       &field_type, ctx);
        if (field_type == gc_type_bool) {
            bool use_mmap = field_val.b;
            // Use value...
        }
    }

    // Alternative: for non-nullable fields, just check the type after reading
    field_val = gc_object__get_at(params, gc_mymod_ModelParams_n_threads,
                                   &field_type, ctx);
    if (field_type != gc_type_null) {
        i64_t n_threads = field_val.i64;
        // Use value...
    }
}
```

## Returning Results

Full `gc_machine__set_result` signature and primitive/object/string return examples live in **api_core.md** (`gc/machine.h`). Quick reference:

- Primitives: `gc_machine__set_result(ctx, (gc_slot_t){.i64=42}, gc_type_int)` (and `.f64`/`gc_type_float`, `.b`/`gc_type_bool`, `(gc_slot_t){0}`/`gc_type_null`).
- Enum result: `gc_machine__set_result(ctx, (gc_slot_t){.tu32={.left=0,.right=N}}, gc_type_static_field)` where `N` is the entry position — use the link-resolved `gc_<mod>_<Enum>_<entry>` variable from nativegen.h (9.0), not a hard-coded ordinal.

**Plugin-critical caveat — un_mark before returning an object.** A freshly created object is GC-marked; you MUST `gc_object__un_mark` it after `set_result` or it leaks / is collected at the wrong time:

```c
gc_object_t *result = gc_machine__create_object(ctx, gc_mymod_Model);
gc_object__set_at(result, field_offset, value, value_type, ctx);
gc_machine__set_result(ctx, (gc_slot_t){.object = result}, gc_type_object);
gc_object__un_mark(result, ctx);   // CRITICAL: prevents premature GC / leak
```

## Error Handling

Error/abort APIs are documented in **api_core.md** (`gc/machine.h`). Use `gc_machine__set_runtime_error(ctx, "msg")` then `return;` to abort a native call. Key helpers:

- `gc_machine__set_runtime_error(ctx, "msg")` — set a runtime error and unwind.
- `gc_machine__set_runtime_error_syserr(ctx)` — set error from `errno` (after a failed syscall / `fopen`).
- `gc_machine__error(ctx)` — true if a callee already set an error; `return;` immediately to propagate.

Always validate parameter count (`gc_machine__get_param_nb(ctx)`) and null params (`gc_machine__get_param_type(ctx, i) == gc_type_null`) before use.

## Conditional Logging

Use `gc_machine__log_level` to check the machine's verbosity level before performing expensive logging operations (equivalently, `gc_log__enabled(gc_machine__get_host(ctx), level)` — see `gc/log.h` in api_core.md):

```c
void my_function(gc_machine_t *ctx) {
    // gc_log_level_t: none=0, error=1, warn=2, info=3, trace=4 (perf removed in 8.4)
    if (gc_machine__log_level(ctx) >= gc_log_level_trace) {
        // Only build expensive debug strings when trace logging is active
        gc_buffer_t *buf = gc_machine__get_buffer(ctx);
        gc_buffer__clear(buf);
        gc_buffer__add_cstr(buf, "Processing input of size ");
        gc_buffer__add_u64(buf, input_size);
        // ... output to log ...
    }
}
```

## Working with Strings

### Reading String Parameters

```c
void my_function(gc_machine_t *ctx) {
    gc_string_t *str = (gc_string_t *)gc_machine__get_param(ctx, 0).object;

    // Access string data
    const char *data = str->buffer;
    u32_t length = str->size;

    // gc_string_t.buffer is always NUL-terminated at buffer[size] (size + 1 bytes
    // are allocated), so it can be passed directly to C string functions that expect
    // a NUL-terminated input — no copy needed just for that.
    size_t n = strlen(str->buffer);   // safe: buffer[size] == '\0'

    // Still prefer length-aware functions (memcpy, not strcpy) when the content may
    // contain embedded NUL bytes (binary/UTF-8 data) — `size` is the authoritative length.
    memcpy(dest, str->buffer, str->size);
}
```

### Creating String Results

Create with `gc_string__create_from(data, length, ctx)` (trailing `ctx` required), set it as the result, then `gc_object__un_mark` it. To build text first, use the scratch buffer (`gc_machine__get_buffer` → `gc_buffer__clear` → `gc_buffer__add_cstr` / `gc_buffer__add_u64`) and pass `buf->data, buf->size` to `gc_string__create_from`. Full `gc/string.h` and `gc/buffer.h` reference + examples in **api_memory_text.md**.

## Working with Arrays

`gc/array.h` (full reference + examples in **api_collections.md**). Plugin pattern: create with `gc_machine__create_object(ctx, gc_machine__program(ctx)->core.Array)`, populate with `gc_array__add_slot(arr, slot, type, ctx)`, then `set_result` + `gc_object__un_mark`. Read a param array by iterating `0..arr->size` and calling `gc_array__get_slot(arr, i, &slot, &slot_type)`, checking `slot_type` before using the slot. (See the Tokenization Retry pattern below for a worked array-build example.)

## Working with Tensors

`gc/tensor.h` (full reference + examples in **api_collections.md**). Plugin pattern: `gc_core_tensor__create(ctx)` → `gc_core_tensor__init_1d(tensor, n, tensor_type, ctx)`, fill element-wise with `gc_core_tensor__set_1d_f32`, then `set_result` + `gc_object__un_mark`. Note: the `tensor_type` argument to `gc_core_tensor__init_1d`/`_xd` is a `gc_tensor_type_t` code (`gc_tensor_type_f32`, ...; new enum in 9.0), NOT the GCL `TensorType` enum entry. A `TensorType` native-function parameter arrives as `gc_type_static_field`; **convert** its entry (`.tu32.right`) with `gc_program_enum_map__to_fixed(&gc_machine__program(ctx)->enums.tensor_type, slot.tu32.right, &code)` — since 9.0 the entry position is not guaranteed to equal the code. For hot loops, get the raw pointer via `gc_core_tensor__get_data(tensor)` and the shape via `gc_core_tensor__get_descriptor(tensor)` (`gc_tensor_descriptor_t`, with `desc->size`) and write the buffer directly. The Complete Example below unboxes an input `Tensor` this way.

## Working with Buffers

### Tokenization Retry Pattern

When a C library uses negative return values to indicate "buffer too small":

```c
void tokenize_text(gc_machine_t *ctx) {
    gc_string_t *text = (gc_string_t *)gc_machine__get_param(ctx, 0).object;
    gc_buffer_t *buf = gc_machine__get_buffer(ctx);
    gc_buffer__clear(buf);   // reset the shared scratch buffer before reuse

    // First attempt with reasonable buffer
    gc_buffer__prepare(buf, 2048 * sizeof(int));
    int n_tokens = external_tokenize(text->buffer, text->size,
                                      (int *)buf->data, 2048);

    if (n_tokens < 0) {
        // Negative means buffer too small, absolute value is needed size
        gc_buffer__prepare(buf, (-n_tokens) * sizeof(int));
        n_tokens = external_tokenize(text->buffer, text->size,
                                      (int *)buf->data, -n_tokens);

        if (n_tokens < 0) {
            gc_machine__set_runtime_error(ctx, "Tokenization failed");
            return;
        }
    }

    // Build result array from buffer
    gc_array_t *arr = (gc_array_t *)gc_machine__create_object(ctx, gc_machine__program(ctx)->core.Array);
    int *tokens = (int *)buf->data;
    for (int i = 0; i < n_tokens; i++) {
        gc_array__add_slot(arr, (gc_slot_t){.i64 = tokens[i]}, gc_type_int, ctx);
    }

    gc_machine__set_result(ctx, (gc_slot_t){.object = (gc_object_t *)arr}, gc_type_object);
    gc_object__un_mark((gc_object_t *)arr, ctx);
}
```

## Enum Mapping Pattern

When your GCL enum maps to a C library's enum with potentially different value ordering:

```c
// 9.0: never hard-code GCL enum ordinals -- an upgraded store may hold the enum in another order.
// nativegen.h declares `extern u32_t gc_mymod_PoolingType_<entry>`, resolved by name at link
// (gc_program__resolve_enum_entry). They are variables, so use an if-cascade, not a switch.

// C library enum may have different values
enum lib_pooling_type {
    LIB_POOLING_UNSPECIFIED = -1,
    LIB_POOLING_NONE = 0,
    LIB_POOLING_MEAN = 1,
    LIB_POOLING_CLS = 2,
};

// Always use explicit mapping (never assume values match!)
static enum lib_pooling_type gc_to_lib_pooling_type(u32_t gc_value) {
    if (gc_value == gc_mymod_PoolingType_none) return LIB_POOLING_NONE;
    if (gc_value == gc_mymod_PoolingType_mean) return LIB_POOLING_MEAN;
    if (gc_value == gc_mymod_PoolingType_cls)  return LIB_POOLING_CLS;
    return LIB_POOLING_UNSPECIFIED;
}

// Apply enum from an object field
void apply_pooling(gc_object_t *params, struct lib_config *cfg, gc_machine_t *ctx) {
    gc_type_t type;
    gc_slot_t val = gc_object__get_at(params, FIELD_OFFSET, &type, ctx);
    if (type == gc_type_static_field) {
        cfg->pooling_type = gc_to_lib_pooling_type(val.tu32.right);
    }
}

// Read enum from a native function parameter — same gc_type_static_field / .tu32.right pattern
void my_native_fn(gc_machine_t *ctx) {
    gc_slot_t slot = gc_machine__get_param(ctx, 0);
    // CORRECT: check gc_type_static_field, read .tu32.right
    i64_t variant = (gc_machine__get_param_type(ctx, 0) == gc_type_static_field)
                        ? (i64_t)slot.tu32.right : 0;
    // WRONG (silent bug — always hits default):
    // i64_t variant = (gc_machine__get_param_type(ctx, 0) == gc_type_int) ? slot.i64 : 0;
}
```

## Object Boxing Pattern

Wrapping a C library handle inside a GreyCat object:

```c
typedef struct {
    gc_object_t header;       // Must be first
    struct lib_handle *handle; // C library pointer
    u32_t store_index;        // Index into global cache
} gc_mymod_model_t;

// Box: create GreyCat object wrapping C handle
gc_object_t *box_model(u32_t store_idx, gc_machine_t *ctx) {
    gc_object_t *obj = gc_machine__create_object(ctx, gc_mymod_Model);
    gc_mymod_model_t *model = (gc_mymod_model_t *)obj;
    model->handle = global_store->entries[store_idx].handle;
    model->store_index = store_idx;
    return obj;
}

// Unbox: extract C handle from GreyCat object
void use_model(gc_machine_t *ctx) {
    gc_mymod_model_t *self = (gc_mymod_model_t *)gc_machine__this(ctx).object;
    struct lib_handle *handle = self->handle;
    // Use handle...
}
```

## Thread Safety

### Rules

1. **Per-call allocator** (`((gc_ctx_t *)ctx)->allocator`, or `gc_machine__allocator(ctx)`) is scoped to one native call — no mutex needed.
2. **Plugin-global allocator** (`gc_host__allocator(gc_host__get_global())`, or the shorthand `gc_host__global_allocator()`) is shared; protect the data structures you keep there with your own mutex.
3. **GreyCat objects** created in a function are local to that call — no mutex needed.
4. **Global state** accessed from native functions needs protection.

### Mutex Pattern

```c
// In global state struct
typedef struct {
    pthread_mutex_t lock;
    // ... shared data ...
} my_state_t;

// In lib_start
pthread_mutex_init(&state->lock, NULL);

// In native functions
void my_function(gc_machine_t *ctx) {
    pthread_mutex_lock(&global_state->lock);

    // Critical section - access/modify shared state

    // IMPORTANT: always unlock, even on error paths
    pthread_mutex_unlock(&global_state->lock);
}

// In lib_stop
pthread_mutex_destroy(&state->lock);
```

## Complete Example: Building a Plugin

### Step 1: Define GCL types

```gcl
// my_plugin.gcl
type Config {
    threshold: float;
    max_items: int?;
}

type Result {
    score: float;
    label: String;
}

type Processor {
    static native fn create(name: String, config: Config?): Processor;
    native fn process(input: Tensor): Result;
    static native fn destroy(name: String);
}
```

### Step 2: Implement C functions

```c
// processor.c
#include "nativegen.h"

void gc_mymod_Processor__create(gc_machine_t *ctx) {
    gc_string_t *name = (gc_string_t *)gc_mymod_Processor_create_name(ctx).object;

    // Optional config parameter
    gc_object_t *config = NULL;
    if (gc_mymod_Processor_create_config_type(ctx) == gc_type_object) {
        config = gc_mymod_Processor_create_config(ctx).object;
    }

    // Read config fields
    f64_t threshold = 0.5;
    if (config != NULL) {
        gc_type_t t;
        gc_slot_t v = gc_object__get_at(config, gc_mymod_Config_threshold, &t, ctx);
        if (t == gc_type_float) threshold = v.f64;
    }

    // Create processor (with global state caching)
    pthread_mutex_lock(&global_store->lock);
    // ... create and cache processor ...
    pthread_mutex_unlock(&global_store->lock);

    // Return boxed result
    gc_object_t *result = gc_machine__create_object(ctx, gc_mymod_Processor);
    gc_machine__set_result(ctx, (gc_slot_t){.object = result}, gc_type_object);
    gc_object__un_mark(result, ctx);
}

void gc_mymod_Processor__process(gc_machine_t *ctx) {
    gc_mymod_processor_t *self = (gc_mymod_processor_t *)gc_machine__this(ctx).object;
    gc_tensor_t *input = (gc_tensor_t *)gc_machine__get_param(ctx, 0).object;

    // Get tensor data
    f32_t *data = (f32_t *)gc_core_tensor__get_data(input);
    gc_tensor_descriptor_t *desc = gc_core_tensor__get_descriptor(input);

    // Process...
    f64_t score = 0.95;
    const char *label = "positive";

    // Build result object
    gc_object_t *result = gc_machine__create_object(ctx, gc_mymod_Result);
    gc_object__set_at(result, gc_mymod_Result_score,
                       (gc_slot_t){.f64 = score}, gc_type_float, ctx);

    gc_string_t *label_str = gc_string__create_from(label, strlen(label), ctx);
    gc_object__set_at(result, gc_mymod_Result_label,
                       (gc_slot_t){.object = (gc_object_t *)label_str}, gc_type_object, ctx);

    gc_machine__set_result(ctx, (gc_slot_t){.object = result}, gc_type_object);
    gc_object__un_mark(result, ctx);
}
```

### Step 3: Build

```bash
mkdir build && cd build
cmake .. -DGREYCAT_INCLUDE=/path/to/greycat/include -DGREYCAT_LIB=/path/to/libgreycat.so
make
make install
# Output: lib/my_plugin/my_plugin.so (.dylib on macOS, .dll on Windows)
```

### Step 4: Use in GCL

```gcl
fn main() {
    var p = Processor::create("test", Config { threshold: 0.8 });
    var input = Tensor::random([100], TensorType::f32);
    var result = p.process(input);
    println("Score: ${result.score}, Label: ${result.label}");
    Processor::destroy("test");
}
```
