# GreyCat C SDK — Runtime & Storage: Host/Scheduler, Block, ABI, I/O, Streams & Nodes

Runtime orchestration (tasks, periodic scheduler, plugin-global allocator), persistent storage blocks, the ABI/serialization layer, file I/O, and graph node resolution. The `u64_t node_ref` node API is uniform across `node`/`nodeTime`/`nodeList`/`nodeGeo`/`nodeIndex` — only key encoding differs per variant.

_Part of the GreyCat C SDK reference (each file is linked from the skill's SKILL.md). Sibling references: api_core.md · api_memory_text.md · api_collections.md · api_runtime_storage.md · api_services.md._

## Contents

- [gc/host.h — Host, Tasks & Scheduler](#gchost-h)
- [gc/env.h — Resolved Host Configuration](#gcenv-h)
- [gc/ca.h — Resolved TLS Trust Chain](#gcca-h)
- [gc/block.h — Storage Blocks](#gcblock-h)
- [gc/abi.h — ABI (Application Binary Interface)](#gcabi-h)
- [gc/io.h — File I/O](#gcio-h)
- [gc/stream.h — Streams (io::Stream C API)](#gcstream-h)
- [gc/node.h — Node Resolution](#gcnode-h)
- [gc/column.h — Column Codecs (columnar storage)](#gccolumn-h)

---

<a id="gchost-h"></a>
## gc/host.h — Host, Tasks & Scheduler

The host manages the GreyCat runtime: program, workers, task queue, the plugin-global allocator, external request dispatch, and the periodic-task scheduler.

### Data Format Enum

```c
typedef enum {
    gc_args_format_gcb  = 0,   // GreyCat binary format
    gc_args_format_json = 1,   // JSON format
    gc_args_format_text = 2,   // Plain text format
    gc_args_format_none = 3,   // No arguments
} gc_format_t;
```

### Task Status Enum

```c
typedef enum {
    gc_task_status_empty             = 0,  // Slot is empty
    gc_task_status_waiting           = 1,  // Queued, waiting to run
    gc_task_status_running           = 2,  // Currently executing
    gc_task_status_await             = 3,  // Suspended (awaiting I/O or sub-task)
    gc_task_status_cancelled         = 4,  // Cancelled by user
    gc_task_status_error             = 5,  // Completed with error
    gc_task_status_ended             = 6,  // Completed successfully
    gc_task_status_ended_with_errors = 7, // deprecated, to be removed in v9.x: never produced, kept so the values after it stay those of TaskStatus
    gc_task_status_breakpoint        = 8,  // Stopped at a breakpoint (debugging)
    gc_task_status_committing        = 9,  // Code returned; result written, transaction committing/rolling back (past cancellation)
    gc_task_status_cancelling        = 10, // Cancel accepted while running (or picked, not started); ends cancelled (error on ttl)
    gc_task_status_await_cancelling  = 11, // Cancel accepted while suspended in await; jobs cancelled, torn down without resuming
} gc_task_status_t;
```

Mirrors `runtime::TaskStatus` ordinal for ordinal (statuses are only ever appended; removal/reorder only in a major release). **Since upstream `6070615de`:** `committing` / `cancelling` / `await_cancelling` (9–11) are new in-flight states — a `switch` that treats unknown values as terminal must now list them as live; `ended_with_errors` (7) is never produced (a task whose jobs failed ends `ended` or `error`) and is kept only so 8+ keep their values.

### Scheduler Enums

```c
typedef enum {
    gc_periodicity_fixed,
    gc_periodicity_daily,
    gc_periodicity_weekly,
    gc_periodicity_monthly,
    gc_periodicity_yearly
} gc_periodicity_type_t;

typedef enum {
    gc_day_mon = 0, gc_day_tue, gc_day_wed, gc_day_thu,
    gc_day_fri, gc_day_sat, gc_day_sun
} gc_day_of_week_t;

typedef enum {
    gc_month_jan = 0, gc_month_feb, gc_month_mar, gc_month_apr,
    gc_month_may, gc_month_jun, gc_month_jul, gc_month_aug,
    gc_month_sep, gc_month_oct, gc_month_nov, gc_month_dec
} gc_month_t;
```

### Scheduler Structures

```c
typedef struct {
    u8_t day;          // 1-31
    gc_month_t month;
} gc_date_tuple_t;

typedef struct {
    u8_t hour;         // 0-23
    u8_t minute;       // 0-59
    u8_t second;       // 0-59
    u32_t timezone;    // TimeZone enum field offset
} gc_daily_timing_t;

typedef struct {
    gc_periodicity_type_t type;
    union {
        struct { i64_t every_us; } fixed;
        struct { gc_daily_timing_t timing; } daily;
        struct {
            gc_day_of_week_t *days;         // allocator-owned
            u8_t nb_days;
            gc_daily_timing_t timing;
        } weekly;
        struct {
            i32_t *days;                    // allocator-owned, positive or negative day-of-month
            u8_t nb_days;
            gc_daily_timing_t timing;
        } monthly;
        struct {
            gc_date_tuple_t *dates;         // allocator-owned
            u8_t nb_dates;
            u32_t timezone;                 // TimeZone enum field offset
        } yearly;
    } config;
} gc_periodicity_t;

/// Task classes, ordered by weight. A worker of class c runs tasks of any class <= c: large workers
/// also drain medium and small tasks, medium workers also drain small ones.
typedef enum {
    gc_task_class_small = 0,
    gc_task_class_medium = 1,
    gc_task_class_large = 2,
    gc_task_class__len = 3,
} gc_task_class_t;

typedef struct {
    bool immediate;            // default true
    bool activated;            // default true
    u8_t task_class;           // gc_task_class_t; set it explicitly, `{}` gives small. Out of range runs as medium
    u32_t world_id;            // world the task runs in, 0 (`{}`) for main; held in former padding. A run whose world was removed is skipped
    i64_t start_time_us;       // default: current time (µs since epoch)
    i64_t max_duration_us;     // 0 for unlimited
} gc_periodic_options_t;
// static_assert: sizeof == 24; task_class at offset 2 and world_id at offset 4 (both in the padding after
// `activated`), start_time_us at 8, max_duration_us at 16 -- public SDK layout, unchanged by the new fields.

typedef struct {
    i64_t task_id;
    u32_t fn_off;              // function offset in the program
    gc_periodicity_t periodicity;
    gc_periodic_options_t options;
    i64_t next_execution_us;
    u64_t execution_count;
} gc_periodic_task_t;
```

### Host Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `gc_host__get_global` | `gc_host_t *gc_host__get_global()` | Get the global singleton host instance. |
| `gc_host__allocator` | `gc_allocator_t *gc_host__allocator(const gc_host_t *self)` | Get the host's allocator (used for `lib_start`/`lib_stop` state when called on the global host). |
| `gc_host__global_allocator` | `gc_allocator_t *gc_host__global_allocator()` | Convenience: same as `gc_host__allocator(gc_host__get_global())`. |
| `gc_host__program` | `const gc_program_t *gc_host__program(const gc_host_t *host)` | Get the program from the host. |
| `gc_host__scheduler` | `gc_scheduler_t *gc_host__scheduler(gc_host_t *self)` | Get the host's periodic scheduler. |
| `gc_host__spawn_task` | `bool gc_host__spawn_task(gc_host_t *self, u32_t fn_off, u32_t user_id, u64_t user_permissions, i64_t *created_task_id)` | Spawn a new task (no arguments). Returns `false` when the queue is full. |
| `gc_host__spawn_task_with_args` | `bool gc_host__spawn_task_with_args(gc_host_t *self, u32_t fn_off, const char *args_payload, u64_t args_payload_len, gc_format_t args_format, u32_t user_id, u64_t roles_flags, i64_t *created_task_id, gc_buffer_t *extra_buffer)` | Spawn a new task with serialized arguments. |
| `gc_host__cancel_task` | `bool gc_host__cancel_task(gc_host_t *self, i64_t task_id, u32_t requester_id, u64_t requester_permissions, gc_task_t *out_task)` | Cancel a running or queued task. Thread-safe. `requester_id`/`requester_permissions` identify the caller (for permission checks); `out_task` is optional and, if non-NULL, receives a copy of the cancelled parent task when found. |
| `gc_host__get_task_status` | `bool gc_host__get_task_status(gc_host_t *self, i64_t task_id, gc_task_status_t *status)` | Query the current status of a task. |
| `gc_task__expected_steps` | `void gc_task__expected_steps(const gc_machine_t *ctx, i64_t total_expected_steps)` | **New (upstream `e7630e693`).** Set how many steps the task running `ctx` expects, as GCL `Task::expected_steps` does. A job reports to its parent task. No-op outside a task. |
| `gc_task__add_steps` | `void gc_task__add_steps(gc_machine_t *ctx, i64_t steps)` | **New (upstream `e7630e693`).** Add steps done to the task running `ctx`, as GCL `Task::add_steps` does; notifies task event subscribers (SSE `task-progress`) when the whole percentage moved. No-op outside a task. |
| `gc_task__key` | `u64_t gc_task__key(const gc_machine_t *ctx)` | **New (upstream `a01c7a47a`).** Key of the task running `ctx`, unique for as long as greycat runs (no other task or `await` job ever has it); `0` outside a task. Keep it to attach what the library starts from another thread. From the first call on, the end of the task runs the task end hooks (`gc_program_library__set_task_end_hook`). |
| `gc_task__attach_process` | `void gc_task__attach_process(u64_t task_key, i64_t pid)` | **New (same).** Attach process `pid`, which the library started and reaps itself, to a task: greycat stops it and every process it started when the task is cancelled, runs out of time, or ends (SIGTERM, SIGKILL 5 s later; at once on Windows, where the caller holds a handle of the process). A task already over stops it at once; key `0` does nothing. Thread-safe; call it before the library may reap the process. |
| `gc_task__interrupted` | `bool gc_task__interrupted(const gc_machine_t *ctx)` | **New (same).** Whether the task was cancelled, ran out of time, or is interrupted by the stop of the server: native code gives up what it still waits for. |
| `gc_host__add_request` | `bool gc_host__add_request(u32_t fn, char *data, u32_t data_len)` | Add a request to the host's request queue. |
| `gc_host__run_function` | `u32_t gc_host__run_function(const gc_host_t *self)` | **New in 9.0.** The function (offset into the program's `functions`) the command is about to run in-process — `greycat run`, and `backup` / `stats` / `token` / `user` without a server; `0` for every other command (incl. `serve`). Set before libraries start, so a `lib_start` hook can prepare for that one function only. |
| `gc_host__options` | `const gc_env_slot_t *gc_host__options(const gc_host_t *self)` | **New in 8.2.** Configuration the process resolved from CLI flags, the environment, and the `.env` file — indexed by `gc_env_options_offset_t`, `gc_env_options_len` entries long. Settled before any library is linked and read-only afterwards, so the pointer stays valid for the lifetime of the host. See [gc/env.h](#gcenv-h). |

### Scheduler Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `gc_scheduler__add` | `bool gc_scheduler__add(gc_scheduler_t *self, gc_periodic_task_t task, gc_allocator_t *allocator)` | Register a periodic task. Any dynamic arrays inside `task.periodicity` (weekly/monthly/yearly day lists) must live on the allocator you pass here. |
| `gc_scheduler__activate` | `bool gc_scheduler__activate(gc_scheduler_t *self, u32_t fn_off)` | Activate the periodic task bound to `fn_off`. |
| `gc_scheduler__deactivate` | `bool gc_scheduler__deactivate(gc_scheduler_t *self, u32_t fn_off)` | Deactivate the periodic task bound to `fn_off`. |
| `gc_scheduler__create_object` | `gc_object_t *gc_scheduler__create_object(gc_periodic_task_t *task, gc_machine_t *ctx)` | Build a GreyCat `Task` object representation of a `gc_periodic_task_t`. |

### Usage Examples

#### Resolving the global host and its allocator

`gc_host__get_global()` returns the process-wide singleton; `gc_host__global_allocator()` is shorthand for `gc_host__allocator(gc_host__get_global())`. Use the host allocator for state that must outlive a single task (e.g. `lib_start`/`lib_stop` plugin state), and `gc_host__program()` to introspect the loaded program.

```c
gc_host_t *host = gc_host__get_global();

// Allocator that survives across tasks — the same as gc_host__allocator(host)
gc_allocator_t *galloc = gc_host__global_allocator();

// Read-only access to the loaded program
const gc_program_t *prog = gc_host__program(host);

// Persistent plugin state allocated on the host allocator (not the task ctx)
my_state_t *state = gc_alloc__calloc(galloc, sizeof(my_state_t));
```

#### Spawning a task with no arguments

`gc_host__spawn_task()` queues a function (identified by its program offset `fn_off`) for execution under a given `user_id` and permission mask (`user_permissions`). It writes the new task id into `created_task_id` and returns `false` when the task queue is full.

```c
gc_host_t *host = gc_host__get_global();

i64_t task_id;
// UINT64_MAX = all roles; 1u is the boot/system user id
if (!gc_host__spawn_task(host, fn_off, 1u, UINT64_MAX, &task_id)) {
    // Queue is full — back off and retry later
    return;
}
```

#### Spawning a task with serialized arguments

`gc_host__spawn_task_with_args()` is the same as `gc_host__spawn_task()` but accepts a serialized argument payload. The `extra_buffer` is a scratch `gc_buffer_t` the runtime uses internally to build the params file path; pass any reusable buffer. The payload bytes must match `args_format`.

```c
gc_host_t *host = gc_host__get_global();
gc_buffer_t *scratch = gc_machine__get_buffer(ctx); // any reusable buffer works

i64_t task_id;
const bool ok = gc_host__spawn_task_with_args(host,
                                               fn_off,
                                               args_payload,      // const char *
                                               args_payload_len,  // u64_t
                                               gc_args_format_json,
                                               user_id,
                                               UINT64_MAX,
                                               &task_id,
                                               scratch);
if (!ok) {
    // queue full or argument file could not be written
}
```

#### Querying and cancelling a task

`gc_host__get_task_status()` fills a `gc_task_status_t` and returns `false` if the task id is unknown. `gc_host__cancel_task()` cancels a queued or running task; it is thread-safe and takes the requester's id + permission mask (for the permission check), plus an optional `gc_task_t *out_task` that receives a copy of the cancelled parent task when found (pass `NULL` to ignore it).

```c
gc_host_t *host = gc_host__get_global();

gc_task_status_t status;
if (gc_host__get_task_status(host, task_id, &status)) {
    switch (status) {
    case gc_task_status_running:
    case gc_task_status_waiting:
    case gc_task_status_await:
        // 1u = boot/system requester, UINT64_MAX = all permissions, NULL = ignore cancelled task copy
        gc_host__cancel_task(host, task_id, 1u, UINT64_MAX, NULL);
        break;
    case gc_task_status_ended:
    case gc_task_status_error:
    case gc_task_status_cancelled:
        // terminal — nothing to cancel
        break;
    case gc_task_status_committing:       // past the point a cancel can stop it
    case gc_task_status_cancelling:
    case gc_task_status_await_cancelling: // already being stopped
        break;
    default:
        break;
    }
}
```

#### Registering a periodic task with the scheduler

`gc_host__scheduler()` returns the host's scheduler. `gc_scheduler__add()` takes the task **by value** and an allocator: any dynamic arrays inside the periodicity config (weekly/monthly/yearly day lists) must be allocated on the allocator you pass — use `gc_host__allocator(host)` so they live as long as the scheduler. Zero-initialize the task and set only the fields you need. For trace-level diagnostics, build a GreyCat `Task` object with `gc_scheduler__create_object()` and unmark it after use.

```c
gc_host_t *host = gc_machine__get_host(ctx);
gc_allocator_t *galloc = gc_host__allocator(host);

gc_periodic_task_t task = {0};
task.fn_off = fn_off;

// Run every 60 seconds (durations are in microseconds)
task.periodicity.type = gc_periodicity_fixed;
task.periodicity.config.fixed.every_us = 60LL * 1000 * 1000;

task.options.immediate = true;   // also fire once right away
task.options.activated = true;
task.options.task_class = gc_task_class_medium;  // zero-init gives small: set it explicitly

if (gc_scheduler__add(gc_host__scheduler(host), task, galloc)) {
    // Optional: materialize a runtime::PeriodicTask object for logging
    gc_object_t *task_obj = gc_scheduler__create_object(&task, ctx);
    gc_log__machine(ctx, gc_log_level_trace, (gc_slot_t){.object = task_obj}, gc_type_object);
    gc_object__un_mark(task_obj, ctx);
}
```

A weekly schedule allocates its `days` array on the same allocator passed to `gc_scheduler__add`:

```c
gc_periodic_task_t task = {0};
task.fn_off = fn_off;
task.periodicity.type = gc_periodicity_weekly;
task.periodicity.config.weekly.nb_days = 2;
task.periodicity.config.weekly.days =
    gc_alloc__calloc(galloc, 2 * sizeof(gc_day_of_week_t));
task.periodicity.config.weekly.days[0] = gc_day_mon;
task.periodicity.config.weekly.days[1] = gc_day_thu;
task.periodicity.config.weekly.timing = (gc_daily_timing_t){
    .hour = 8, .minute = 30, .second = 0, .timezone = 0 /* TimeZone enum offset, e.g. UTC */,
};
gc_scheduler__add(gc_host__scheduler(host), task, galloc);
```

#### Activating and deactivating periodic tasks

Both lookups key off the bound `fn_off` and return `false` when no task matches.

```c
gc_scheduler_t *sched = gc_host__scheduler(gc_machine__get_host(ctx));

bool found = gc_scheduler__deactivate(sched, fn_off);
// ... later ...
found = gc_scheduler__activate(sched, fn_off);
```

#### Dispatching an external request

`gc_host__add_request()` is a global entry point (no host argument — it targets the global host) used to enqueue an inbound request for function `fn` with raw payload bytes. It returns `false` when the request cannot be queued (and is a no-op stub in WASM/standalone builds).

```c
if (!gc_host__add_request(fn, data, data_len)) {
    // request queue rejected the payload
}
```


---

<a id="gcenv-h"></a>
## gc/env.h — Resolved Host Configuration

**New header in 8.2.** Gives native libraries read access to the configuration the process resolved at startup from CLI flags, the environment, and the `.env` file — the same values the host itself uses (port, worker counts, TLS/`ca_path`, timezone, MCP settings, etc.) — without each library re-parsing `argv`/env vars on its own. Included automatically via `greycat.h`; `gc/host.h` also includes it directly since `gc_host__options` returns its slot type.

### Types

```c
/// Value of one resolved configuration option. Which member is live is fixed
/// per option by its CLI declaration and never varies at runtime: `unsecure` is
/// always `b`, `ca_path` always `str`, `port` always `i64`.
typedef union {
    bool b;
    i64_t i64;
    u64_t u64;
    f64_t f64;
    char *str;
} gc_env_slot_t;
```

`gc_env_options_offset_t` indexes the array `gc_host__options()` returns. The numbering is part of the SDK ABI, and options have been inserted before existing ones (`__compiler`, then `__max_backup_deltas` / `__full`): always index by enumerator name, and rebuild plugins when the SDK changes:

```c
typedef enum {
    gc_env_options__none = 0,
    gc_env_options__log,
    /// Formerly `logfile`: same slot, so the numbering below is unchanged.
    gc_env_options__reserved_2,
    gc_env_options__cache,
    gc_env_options__backup_path,
    gc_env_options__max_backup_fulls, // Renamed from __max_backup_files (upstream fe5bb1e21), same slot
    gc_env_options__defrag_ratio,
    /// Formerly `usage_step`: same slot, so the numbering below is unchanged.
    gc_env_options__metrics_host_step,
    gc_env_options__store,
    gc_env_options__http_threads,
    /// Formerly `req_workers`: same slot, so the numbering below is unchanged.
    gc_env_options__workers_small,
    gc_env_options__workers,
    gc_env_options__port,
    gc_env_options__webroot,
    gc_env_options__key,
    gc_env_options__root_pass,
    gc_env_options__keysafe,
    gc_env_options__user,
    gc_env_options__validity,
    gc_env_options__unsecure,
    gc_env_options__force,
    gc_env_options__verify,
    gc_env_options__tz,
    gc_env_options__task_pool_capacity,
    gc_env_options__request_pool_capacity,
    gc_env_options__mode,
    gc_env_options__keep_alive,
    gc_env_options__format,
    gc_env_options__pretty,
    gc_env_options__quiet,
    gc_env_options__store_paths,
    gc_env_options__request_ttl,
    gc_env_options__ca_path,
    gc_env_options__with,
    gc_env_options__yes,
    gc_env_options__with_lang,
    gc_env_options__lang,
    gc_env_options__mcp_content,
    gc_env_options__mcp_instructions,
    gc_env_options__registry,
    gc_env_options__registry_token,
    gc_env_options__openapi,
    gc_env_options__max_sse,
    gc_env_options__max_sse_per_user,
    gc_env_options__url,
    gc_env_options__token,
    gc_env_options__workers_large,
    gc_env_options__max_args_memory,
    gc_env_options__max_call_size,   // New (upstream a01c7a47a) — inserted here, NOT appended: everything below moved up by one
    gc_env_options__cache_ratio_small,
    gc_env_options__cache_ratio_large,
    gc_env_options__task_class,
    gc_env_options__world,
    gc_env_options__metrics,
    gc_env_options__metrics_http_fields,
    gc_env_options__metrics_http_flush_size,
    gc_env_options__metrics_http_flush_step,
    gc_env_options__log_flush_size,
    gc_env_options__log_flush_step,
    gc_env_options__metrics_host_flush_size,
    gc_env_options__metrics_host_flush_step,
    gc_env_options__metrics_task_flush_size,
    gc_env_options__metrics_task_flush_step,
    gc_env_options__log_flush_on_error,
    gc_env_options__label,           // New in 9.0
    gc_env_options__repair,          // New in 9.0
    gc_env_options__task_retention,  // New in 9.0
    gc_env_options__compiler,        // New (upstream 9bafd68ea) — inserted here, NOT appended: tls..paste moved up by one
    gc_env_options__tls,             // New in 9.0
    gc_env_options__acme,            // New in 9.0
    gc_env_options__acme_email,      // New in 9.0
    gc_env_options__acme_directory,  // New in 9.0
    gc_env_options__paste,           // New in 9.0
    gc_env_options__native,          // New (upstream 9bafd68ea)
    gc_env_options__native_load,     // New (upstream 9bafd68ea)
    gc_env_options__keep_store,      // New (upstream 9bafd68ea)
    gc_env_options__drop_credentials,// New (upstream 9bafd68ea)
    gc_env_options__max_backup_deltas,// New (upstream fe5bb1e21) — inserted before io_threads, which moved up by two
    gc_env_options__backup_full,     // Renamed from __full (upstream a01c7a47a), same place
    gc_env_options__lib,             // New (upstream a01c7a47a) — inserted before io_threads
    gc_env_options__io_threads,      // New (upstream 57512d579)
    gc_env_options__native_target,   // New (upstream a01c7a47a), as are the three below
    gc_env_options__native_target_std,
    gc_env_options__backup_memory_ratio,
    gc_env_options__stop_timeout,
    // do not move that last one, it serves as an automatic length marker
    gc_env_options_len,
} gc_env_options_offset_t;
```

**New in 8.3:** `gc_env_options__registry` / `gc_env_options__registry_token` hold the registry URL and auth token for resolving libraries/releases via `GREYCAT_REGISTRY` — a CLI-config detail, not a C API most plugin authors touch.

**New in 8.4:** `gc_env_options__openapi` (bool, `GREYCAT_OPENAPI` / `--openapi`, default `true`) — when on, the `OpenApi::v3()` document includes every `@expose`d function (filtered by the caller's permissions); when off, only `@tag("openapi")` ones.

**Also new in 8.4 (appended after `openapi`, so `gc_env_options_len` grew by 4; more were appended after that, see below):**

| Variant | Slot | CLI / env | Default | Meaning |
|---------|------|-----------|---------|---------|
| `gc_env_options__max_sse` | `.i64` | `--max_sse` / `GREYCAT_MAX_SSE` | `2048` | Cap on open task event streams (`GET /runtime::Task::events`, SSE); each holds a request pool slot. Past it the caller gets `429`. `serve` only. |
| `gc_env_options__max_sse_per_user` | `.i64` | `--max_sse_per_user` / `GREYCAT_MAX_SSE_PER_USER` | `16` | Per-user cap on open task event streams. |
| `gc_env_options__url` | `.str` | `--url` / `GREYCAT_URL` | `NULL` (→ `http://localhost:<port>`) | Server targeted by the new `greycat call` CLI command. |
| `gc_env_options__token` | `.str` | `--token` / `GREYCAT_TOKEN` | `NULL` (→ root token in `gcdata/security/token`) | Token `greycat call` sends as `Authorization`. |

**Tiered worker pools (upstream `a5c27b348`):** every RPC call (path-RPC or JSON-RPC) now runs as a task on a worker pool, so it has a task id, shows in `Task::running()` / `Task::history`, emits SSE task events and can be stopped with `Task::cancel`.

| Variant | CLI / env | Default | Meaning |
|---------|-----------|---------|---------|
| `gc_env_options__workers_small` | `--workers_small` / `GREYCAT_WORKERS_SMALL` | `2` | **Renamed from `gc_env_options__req_workers`** (same slot/value; source-breaking only for code naming the old enumerator; CLI `--req_workers` is gone). Task workers for the small class, which RPC requests run as; added to `--workers`. `serve` only. |
| `gc_env_options__workers_large` | `--workers_large` / `GREYCAT_WORKERS_LARGE` | `0` | **New, appended before `gc_env_options_len`.** How many of `--workers` serve the large class (the rest serve medium tasks); idle large workers also drain medium and small tasks. Sub-tasks spawned by `await` run in their parent's class. `run`, `serve`, `test`. |
| `gc_env_options__metrics_host_step` | `--metrics_host_step` / `GREYCAT_METRICS_HOST_STEP` | `60s` (was `10s`) | **Renamed from `gc_env_options__usage_step`** (upstream `e7630e693`), then from `gc_env_options__host_perf_step` (upstream `2d08dd123`); same slot/value — source-breaking only for code naming an old enumerator; `--usage_step` / `--host_perf_step` are refused. Period of the `HostMetric` record, when `host` is in `--metrics`. |
| `gc_env_options__max_args_memory` | `--max_args_memory` / `GREYCAT_MAX_ARGS_MEMORY` | `1 MiB` | **New (upstream `e7630e693`), appended before `gc_env_options_len`.** RPC arguments larger than this are streamed to the task's arguments file instead of held in memory (`Task::body()` is then `null`; headers stay readable). JSON-RPC envelopes always stay in memory. |
| `gc_env_options__cache_ratio_small` | `--cache_ratio_small` / `GREYCAT_CACHE_RATIO_SMALL` | `0.4` (`.f64`) | **New (upstream `dccdde5c0`), appended before `gc_env_options_len`.** Object cache of a small worker relative to a medium one (1 unit); must be > 0. |
| `gc_env_options__cache_ratio_large` | `--cache_ratio_large` / `GREYCAT_CACHE_RATIO_LARGE` | `3.0` (`.f64`) | **New**, same. Object cache of a large worker relative to a medium one; must be > 0. The workers' cache (3/4 of `--cache`) is split by class by these ratios. |
| `gc_env_options__task_class` | `--task_class` / `GREYCAT_TASK_CLASS` | `"medium"` (`small` / `medium` / `large`) | **New**, same. Worker class `greycat call` sends as the `task` header. |
| `gc_env_options__world` | `--world` / `GREYCAT_WORLD` | `NULL` (→ `main`) | **New (upstream `19f306db7`), appended before `gc_env_options_len`.** World `greycat run` runs the function in / `greycat call` sends as the `world` header; unset or `main` is main, an unknown name fails. |
| `gc_env_options__worlds` | — | — | **Removed** (upstream `19f306db7`) — the enumerator sat between `__workers` and `__port`, so **every later variant shifted down by one** (ABI-breaking for code that stored raw `gc_env_options_offset_t` values; source-breaking for code naming it). |
| `gc_env_options__reserved_2` | — | — | **Renamed from `gc_env_options__logfile`** (same slot). `--logfile` is **removed** from the CLI (the log is the `log` stream). Source-breaking only for code naming the old enumerator. |
| `gc_env_options__metrics` | `--metrics` / `GREYCAT_METRICS` | `NULL` (none) | **New, appended before `gc_env_options_len`** (`.str`, comma list of `host`, `task`, `http`). Metrics recorded, each to its own CSV stream under `files/root/streams/`: `host_metrics` (`HostMetric` every `--metrics_host_step`), `task_metrics` (`TaskMetric` per task), `http_metrics` (`HttpMetric` per HTTP request). Replaces the removed `perf` log level. |
| `gc_env_options__metrics_http_fields` | `--metrics_http_fields` / `GREYCAT_METRICS_HTTP_FIELDS` | `NULL` (none) | **New** (`.str`, comma list of `ip`, `forwarded_for`, `user_agent`). Personal data an `HttpMetric` records; null otherwise. |
| `gc_env_options__log_flush_size` / `__metrics_http_flush_size` / `__metrics_host_flush_size` / `__metrics_task_flush_size` | `--log_flush_size`, `--metrics_{http,host,task}_flush_size` / `GREYCAT_LOG_FLUSH_SIZE`, `GREYCAT_METRICS_{HTTP,HOST,TASK}_FLUSH_SIZE` | `64KB` (`.u64` bytes) | **New.** The `log` / metric stream's buffer is written to its file once this many bytes are pending; `0` writes each record at once. |
| `gc_env_options__log_flush_step` / `__metrics_http_flush_step` / `__metrics_host_flush_step` / `__metrics_task_flush_step` | `--log_flush_step`, `--metrics_{http,host,task}_flush_step` | `1s` (`.i64` µs) | **New.** Longest time a record of that stream stays buffered. |
| `gc_env_options__log_flush_on_error` | `--log_flush_on_error` / `GREYCAT_LOG_FLUSH_ON_ERROR` | `false` (`.b`) | **New.** An `error` record writes the buffered log records at once, so errors preceding a crash reach the file. |
| `gc_env_options__label` | `--label` / `GREYCAT_TOKEN_LABEL` | `NULL` (`.str`) | **New in 9.0** (the eight 9.0 options were appended before `gc_env_options_len`; `__compiler` was later inserted between `__task_retention` and `__tls`, see below). Label of a token `greycat token` issues, as `Identity::tokens` lists it. |
| `gc_env_options__repair` | `--repair` / `GREYCAT_REPAIR` | `false` (`.b`) | **New.** `greycat restore` resets (and lists) nodes whose blocks do not decode instead of failing. |
| `gc_env_options__task_retention` | `--task_retention` / `GREYCAT_TASK_RETENTION` | `24h` (duration, `.i64` µs) | **New.** How long an ended task's folder `gcdata/tasks/<id>/` (result + working dir) is kept; past it `Task::result` answers `410`. |
| `gc_env_options__tls` | `--tls` / `GREYCAT_TLS` | `false` (`.b`) | **New.** Serve HTTPS on the port with `gcdata/security/tls/cert.pem` + `key.pem` (OpenSSL 3.5 replaced Mbed TLS). |
| `gc_env_options__acme` | `--acme` / `GREYCAT_ACME` | `NULL` (`.str`) | **New.** Comma-separated domains to obtain/renew the `--tls` certificate for from the ACME directory; implies `--tls`. |
| `gc_env_options__acme_email` | `--acme_email` / `GREYCAT_ACME_EMAIL` | `NULL` (`.str`) | **New.** ACME account contact email. |
| `gc_env_options__acme_directory` | `--acme_directory` / `GREYCAT_ACME_DIRECTORY` | Let's Encrypt v2 URL (`.str`) | **New.** ACME directory URL. |
| `gc_env_options__paste` | `--paste` / `GREYCAT_PASTE` | `false` (`.b`) | **New.** `greycat login`: paste a registry token at the prompt instead of approving in the browser. |
| `gc_env_options__compiler` | `--compiler` / `GREYCAT_COMPILER` | `"c"` (`.str`; `c` / `lang`) | **New (upstream `9bafd68ea`), inserted after `__task_retention` — not appended**, so `__tls`, `__acme`, `__acme_email`, `__acme_directory`, `__paste` each moved up by one (ABI-breaking for raw stored offsets; rebuild plugins, use the enumerator names). Compiler that builds the project: `c` (built into greycat) or `lang` (the language tools in `lib/lang`). `build`, `run`, `test`, `bytecode`, `codegen`, `serve`. |
| `gc_env_options__native` | `--native` / `GREYCAT_NATIVE` | `false` (`.b`) | **New** (appended, as are the three below). Also compile the program's functions to native code: into `lib/project/native/` (`greycat build --native`; was `project.gcn` before upstream `a01c7a47a`) or for the run (`greycat test --native`). |
| `gc_env_options__native_load` | `--native_load` / `GREYCAT_NATIVE_LOAD` | `true` (`.b`) | **New.** Run the native code of the published library bundles (`lib/<name>/native/`) and of `lib/project/native/` when present; `false` also makes `build --native` compile every library again. Such functions get `gc_program_function_t.has_native_body`. `run`, `test`, `serve`. |
| `gc_env_options__keep_store` | `--keep_store` / `GREYCAT_KEEP_STORE` | `false` (`.b`) | **New.** `greycat test`: keep the store of a module whose test failed, and print where. |
| `gc_env_options__drop_credentials` | `--drop_credentials` / `GREYCAT_DROP_CREDENTIALS` | `false` (`.b`) | **New.** `greycat restore` without the archive's passwords and tokens (which a missing or different `gcdata/security/private_key` cannot check). |
| `gc_env_options__max_backup_fulls` | `--max_backup_fulls` / `GREYCAT_MAX_BACKUP_FULLS` | `3` (`.i64`) | **Renamed from `gc_env_options__max_backup_files`** (upstream `fe5bb1e21`; same slot, source-breaking; the CLI flag and `GREYCAT_MAX_BACKUP_FILES` are renamed too). Full backups kept in `backup_path`, each with its deltas. |
| `gc_env_options__max_backup_deltas` | `--max_backup_deltas` / `GREYCAT_MAX_BACKUP_DELTAS` | `287` (`.i64`) | **New (upstream `fe5bb1e21`), inserted before `__io_threads`, not appended.** Deltas a backup chain holds before `Runtime::backup()` writes a full one again; `0`: every backup is a full one. |
| `gc_env_options__backup_full` | `--backup_full` / `GREYCAT_BACKUP_FULL` | `false` (`.b`) | **Renamed from `gc_env_options__full`** (upstream `a01c7a47a`; `--full` / `GREYCAT_FULL` renamed too). `greycat backup` writes a full backup (sets `max_backup_deltas` to 0); fails while a server holds the store. |
| `gc_env_options__backup_memory_ratio` | `--backup_memory_ratio` / `GREYCAT_BACKUP_MEMORY_RATIO` | `0.25` (`.f64`) | **New (upstream `a01c7a47a`).** Share of its worker's object cache a delta backup holds its keys in (above 0, at most 1); past it, they are sorted in runs on disk. |
| `gc_env_options__max_call_size` | `--max_call_size` / `GREYCAT_MAX_CALL_SIZE` | `128 MiB` (bytes) | **New (same), inserted after `__max_args_memory`, not appended.** A call with a larger body answers `413` before any of it is read; `0`: no limit. Uploads to `/files` have none. `serve`. |
| `gc_env_options__stop_timeout` | `--stop_timeout` / `GREYCAT_STOP_TIMEOUT` | `15s` (duration, µs) | **New (same).** Time the running tasks have to finish after a `SIGTERM` before they are cancelled; `0s` cancels at once. Ctrl-C has no limit. `run`, `serve`, `dev`. |
| `gc_env_options__lib` | `--lib` / `GREYCAT_LIB` | `NULL` (`.str`) | **New (same), inserted before `__io_threads`.** With `greycat build --native`: build the native bundle of library `<name>` into `lib/<name>/native/` instead of the project's. |
| `gc_env_options__native_target` / `__native_target_std` | `--native_target`, `--native_target_std` / `GREYCAT_NATIVE_TARGET`, `GREYCAT_NATIVE_TARGET_STD` | `NULL` (`.str`) | **New (same).** With `--native --lib`: cross-build the bundle for `x64-windows` / `arm64-windows` (`CC` = the clang of llvm-mingw), and the `lib/std` of a greycat of this version built for that target. |
| `gc_env_options__io_threads` | `--io_threads` / `GREYCAT_IO_THREADS` | `-1` (`.i64`; auto: `--workers`) | **New (upstream `57512d579`)**; its offset moved again at upstream `fe5bb1e21` and `a01c7a47a`. Threads that write evicted blocks to the store zones while their tasks go on, and read ahead the blocks of walks over nodes. `0`: each task writes its blocks itself and reads only what it asks for. `run`, `serve`, `dev`, `test`. The slot keeps the raw option, so a negative value means auto. |
| `gc_env_options__request_ttl` | `--request_ttl` | `20s` | Now cancels an RPC request still queued **or running** after this long, like any task; it answers `503` with the reason. Background tasks are not subject to it. |

### Usage Examples

#### Reading a resolved option from a native library

Index the array `gc_host__options()` returns with the matching `gc_env_options_offset_t` variant, then read the union member the option's CLI declaration fixes (see the comment on `gc_env_slot_t` — `port` is always `.i64`, `ca_path` always `.str`, `unsecure` always `.b`):

```c
gc_host_t *host = gc_host__get_global();
const gc_env_slot_t *opts = gc_host__options(host);

i64_t port = opts[gc_env_options__port].i64;
bool tls_disabled = opts[gc_env_options__unsecure].b;
const char *ca_path = opts[gc_env_options__ca_path].str;  // NULL if unset
```

`gc_host__options` never returns `NULL`, but individual `char *str` slots for unset string options can be `NULL` — check before use. The array is settled before any library is linked and is read-only afterwards, so it is safe to cache the pointer for the lifetime of the host (no need to re-fetch per call).

---

<a id="gcca-h"></a>
## gc/ca.h — Resolved TLS Trust Chain

**New header in 8.2.** Exposes the trust chain of the process — the system CA store concatenated with whatever the `ca_path` option and the `SSL_CERT_FILE` / `SSL_CERT_DIR` environment variables added (the latter two honoured since upstream `6070615de`) — so a library that verifies its own TLS connections (e.g. it links its own TLS stack rather than reusing the host's) can honor the same configuration the runtime does instead of rediscovering a store of its own.

### Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `gc_ssl_ca__pem_bundle` | `const char *gc_ssl_ca__pem_bundle(u64_t *len)` | Returns the resolved trust chain, PEM-encoded, or `NULL` when no certificate could be resolved (`*len` is left untouched on `NULL`). Resolved lazily by the first call (or the runtime's first outbound TLS connection) and kept for the rest of the process; safe to call from any thread, concurrently with other callers. Owned by the runtime, valid until shutdown — **must not be freed** by the caller. |

Handed out as PEM bytes rather than as a parsed (e.g. OpenSSL) store on purpose: PEM is what every TLS stack accepts, so the library doesn't need to link the same one GreyCat uses internally. (9.0: GreyCat's own TLS stack moved from Mbed TLS to OpenSSL 3.5, shipped shared in `lib/ssl`.)

```c
u64_t len = 0;
const char *pem = gc_ssl_ca__pem_bundle(&len);
if (pem != NULL) {
    // hand `pem`/`len` to your own TLS stack's trust-store loader
}
// do not free `pem` — owned by the runtime until process shutdown
```

---

<a id="gcblock-h"></a>
## gc/block.h — Storage Blocks

Storage blocks are the persistence unit for GreyCat's graph database. They store key-value entries (`gc_block_slot_t`) and manage caching, dirty tracking, and compression state. Most SDK users interact with blocks indirectly through the object API.

### Types

```c
typedef u64_t gc_block_key_t;           // Block identification key (48 bits effective)
typedef u64_t gc_block_slot_key_t;      // Block entry indexing key
typedef u8_t gc_block_scale_id_t;       // Block scale identifier
```

### Block Slot (Entry)

```c
typedef struct gc_block_slot {
    gc_block_slot_key_t key;       // Entry key
    gc_slot_t value;               // Entry value
    u64_t deep_size : 48;          // Deep size in bytes (48-bit field)
    u8_t level : 8;                // B-tree level
    gc_type_t value_type : 8;      // Value type tag
} gc_block_slot_t;
```

### Block Structure

```c
struct gc_block {
    u32_t marks;               // GC and internal marks
    u32_t type;                // Block type
    gc_block_key_t key;        // Block key
    u64_t origin;              // Origin identifier
    u64_t node_ref;            // Node reference this block backs (used by suspend/resume serialization)
    struct {
        gc_block_t *cache_prev;  // LRU cache previous
        gc_block_t *cache_next;  // LRU cache next
    } meta;
    gc_block_scale_id_t scale; // Block scale
    u8_t level;                // B-tree level
    u8_t backend_refs;         // Backend reference count
    u8_t backend_unordered;    // Whether backend is unordered
    u32_t iterators;           // Active iterator count
    u16_t backend_size;        // Number of entries in backend
    u16_t backend_min_value;   // Minimum value index in backend
    u16_t backend_max_value;   // Maximum value index in backend
    bool value_only : 1;       // Block stores values only (no sub-blocks)
    bool cmp_up_to_date : 1;   // `cmp_is_full` / `cmp_found` hold for the slots as they are; a change to them clears it.
                               // This and `cmp_is_full` both set: a full leaf, compressed without a plan
    bool cmp_is_full : 1;      // No slot of the block can make room by moving down into a new block
    bool cmp_found : 1;        // A sequence of the slots of the block can move down into a new block
    bool dropped : 1;          // Block has been dropped
    bool contains_objects : 1; // A slot may hold an object: gc_block__free finalizes them and a split moves them
                               // only when set. Set by gc_block__object_attach, cleared by a save (which empties slots)
    bool dirty : 1;            // Block has been modified since last save
    bool multi_valued : 1;     // In memory only, never stored: a key of the block (nodeTimeSet / nodeGeoSet) may hold
                               // other than one value (slot = null, chain of buckets or spilled-key marker). Set by every write
                               // putting one in a slot, recomputed on load; clear = every value counts one pair
    bool multi_valued_stale : 1; // In memory only: a write took a null / bucket chain / spill marker out of a slot; the next
                               // count of the block's values recomputes `multi_valued` from its slots first
    u64_t deep_size;           // Total deep size
    u32_t bytes;               // New (upstream 57512d579), in memory only: encoded size when last saved or loaded, plus an
                               // estimate (gc_object_type_t.bytes) of each object attached since. A `node<T>` head takes
                               // no new node past a budget of them
    gc_block_slot_t *backend;  // Array of entries
};
```

**Layout change (upstream `57512d579`):** `cmp_deep_size`, `cmp_start`, `cmp_len`, `cmp_level` and `cmp_with_values` were removed, `deep_size` moved after the flag bits, the `cmp_*` bits were reordered and `bytes` added. Rebuild any library that reads block fields.

### Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `gc_block__is_stub` | `bool gc_block__is_stub(const gc_block_t *b)` | Check if the block is the program's stub (volatile placeholder) |
| `gc_block__object_attach` | `bool gc_block__object_attach(gc_block_t *b, gc_object_t **obj, gc_machine_t *ctx)` | Attach an object to this block (for persistence) |
| `gc_block__object_detach` | `void gc_block__object_detach(gc_block_t *b, gc_object_t *obj, gc_machine_t *ctx)` | Detach an object from this block |

### Usage Examples

These functions are low-level persistence primitives. SDK code normally touches them only when implementing custom node-storage operations; the snippets below mirror the runtime's own usage.

**Detect whether an object lives in a volatile stub block**

`gc_block__is_stub` returns `true` when a block is the program's volatile placeholder (`b->origin == UINT64_MAX`). Use it to decide whether an object is already persisted or still detached/program-literal before saving or re-parenting it.

```c
// Before persisting a stack value, only stub-backed objects are safe to save inline.
gc_object_t *obj = slot.object;
if (obj->block != NULL) {
    if (gc_block__is_stub(obj->block)) {
        // object is not yet attached to a real node block -> safe to serialize
        gc_slot__save(slot, slot_type, buf, ctx, false);
    } else {
        // already stored inside a node block: this is an illegal state here
        gc_machine__set_runtime_error(ctx, "object already stored in a node");
    }
}
```

**Attach an object to a block (with error handling)**

`gc_block__object_attach(gc_block_t *b, gc_object_t **obj, gc_machine_t *ctx)` takes a *pointer to* the object reference because it may rewrite it (e.g. a `String` literal is copied into a fresh attachable instance). It returns `false` if the object is already attached to another node or is volatile; on failure you must unwind your object mark and raise a runtime error.

The destination block is whatever block already backs the persistent slot you are writing into — for example the block reachable through an already-attached parent object (`parent->block`). The SDK does not expose a block-creation primitive; new blocks are produced internally by the node API (`gc_machine_native__node_set_at`), so reach for that when you need to add an entry, and use `gc_block__object_attach` only to re-home an object into a block you already hold.

```c
// Attach an object value into a block you already hold (e.g. the parent's block).
gc_block_t *block = parent->block; // a real, already-persisted node block

if (value_type == gc_type_object) {
    if (!gc_block__object_attach(block, &value.object, ctx)) {
        // attach failed: release the object mark and signal the error
        gc_object__un_mark(value.object, ctx);
        gc_machine__set_runtime_error(ctx, "failed to attach object to node block");
        return;
    }
    // gc_block__object_attach may have rewritten value.object (e.g. String literal
    // copied into a fresh attachable instance); release the mark we held on it.
    gc_object__un_mark(value.object, ctx);
}
```

**Re-parent an object: detach then attach**

`gc_block__object_detach(gc_block_t *b, gc_object_t *obj, gc_machine_t *ctx)` is a no-op when the object has no block or is stub-backed, so the canonical move-between-blocks idiom guards with `gc_block__is_stub` and always detaches before attaching.

```c
// Moving an object slot from current_block into new_block during a block split.
if (slot->value_type == gc_type_object) {
    gc_block_t *value_block = slot->value.object->block;
    if (value_block != NULL && !gc_block__is_stub(value_block)) {
        gc_block__object_detach(current_block, slot->value.object, ctx);
        gc_block__object_attach(new_block, &slot->value.object, ctx);
        new_block->contains_objects = 1;
    }
}
```


---

<a id="gcabi-h"></a>
## gc/abi.h — ABI (Application Binary Interface)

The ABI defines the binary wire format for GreyCat's type system — how types, attributes, and functions are described in a version-controlled binary format. It enables safe schema evolution and cross-version compatibility.

### Constants

| Constant | Value | Description |
|----------|-------|-------------|
| `GC_ABI_PROTO` | 4 | Protocol of the ABI file and the GCB header. **9.0: 3 → 4** (node tags regrouped: `nodeSet` after `nodeTime`, `nodeIndexSet` after `nodeIndex`); an ABI, store or GCB payload of protocol 3 (GreyCat 8.4) is **refused**. |
| `GC_ABI_HEADER_SZ` | 8 | ABI header size in bytes |
| `GC_ABI_FUNCTION_MAX_PARAMS` | 16 | Maximum parameters per function |

### Types

```c
typedef u32_t gc_symbol_t;  // Symbol reference
```

### Precision Enum

```c
typedef enum {
    gc_abi_precision_1            = 0,
    gc_abi_precision_10           = 1,
    gc_abi_precision_100          = 2,
    gc_abi_precision_1000         = 3,
    gc_abi_precision_10000        = 4,
    gc_abi_precision_100000       = 5,
    gc_abi_precision_1000000      = 6,
    gc_abi_precision_10000000     = 7,
    gc_abi_precision_100000000    = 8,
    gc_abi_precision_1000000000   = 9,
    gc_abi_precision_10000000000  = 10
} gc_abi_precision_t;
```

Used for numeric precision/quantization (e.g., storing a float as an integer with known precision).

**Signed `@precision` (new in 8.4, upstream `29c4a14c4`).** An attribute's `precision` byte is `0` for a plain float; otherwise its low bits are the step (`gc_abi_precision_t`) and `GC_ABI_PRECISION_SIGNED` tells the stored form: without the flag the field holds `vu64` of the truncated value × divider (every pre-flag store; no negatives), with it `vi64` (negatives allowed — `@precision` floats now take negative values). The compiler emits the flag; a stored descriptor keeps the form its objects were written in. Decode with the inline helpers:

```c
#define GC_ABI_PRECISION_SIGNED 0x40u
static inline u8_t gc_abi_precision__step(const u8_t precision) { return precision & ~(u8_t) GC_ABI_PRECISION_SIGNED; }
static inline bool gc_abi_precision__is_signed(const u8_t precision) { return (precision & GC_ABI_PRECISION_SIGNED) != 0; }
```

### ABI Symbols Table

```c
typedef struct {
    gc_buffer_t all;         // Concatenated symbol bytes
    i64_t *inverted_index;   // Inverted lookup table
    u32_t nb;                // Number of symbols
} gc_abi_symbols;
```

### ABI Attribute

```c
typedef struct {
    u32_t name;              // Attribute name (symbol offset)
    u32_t abi_type;          // ABI type ID
    u32_t prog_type_offset;  // Program type offset (computed on upgrade)
    u32_t mapped_any_offset; // Mapped any offset (computed on upgrade)
    u32_t mapped_att_offset; // Mapped attribute offset (computed on upgrade)
    u8_t sbi_type;           // Serialization Binary Interface type
    u8_t nullable;           // Whether the field is nullable
    u8_t mapped;             // Whether the field is mapped (computed on upgrade)
    u8_t precision;          // `@precision` byte (step | GC_ABI_PRECISION_SIGNED); 0 = plain float
} gc_abi_attribute_t;
```

### ABI Type

```c
typedef struct {
    u32_t module;                // Module name symbol
    u32_t name;                  // Type name symbol
    u32_t lib_name;              // Library name symbol
    u32_t generic_abi_type;      // Generic type ABI ID
    u32_t g1_abi_type_desc;      // First generic parameter type descriptor
    u32_t g2_abi_type_desc;      // Second generic parameter type descriptor
    u32_t parent_type_id;        // Parent type ABI ID (inheritance)
    u32_t companion_type_id;     // Companion type ABI ID
    u32_t attributes_len;        // Number of attributes
    u32_t attributes_offset;     // Offset into the attributes array
    u32_t mapped_prog_type_offset;  // (computed on upgrade)
    u32_t mapped_abi_type_offset;   // (computed on upgrade)
    u32_t masked_abi_type_offset;   // (computed on upgrade)
    u32_t nullable_nb_bytes;     // Bytes needed for nullable bitset
    u8_t is_native;              // Native C implementation
    u8_t is_abstract;            // Abstract type
    u8_t is_ambiguous;           // Ambiguous mapping
    u8_t is_enum;                // Enum type
    u8_t is_masked;              // Masked type
    u8_t is_volatile;            // Volatile type (not persisted)
} gc_abi_type_t;
```

### ABI Function

```c
typedef struct {
    u32_t module;
    u32_t type;
    u32_t name;
    u32_t lib_name;
    u32_t param_nb;
    u8_t param_nullable[GC_ABI_FUNCTION_MAX_PARAMS];  // Per-parameter nullable flags
    u32_t param_types[GC_ABI_FUNCTION_MAX_PARAMS];    // Per-parameter type descriptors
    u32_t param_symbols[GC_ABI_FUNCTION_MAX_PARAMS];  // Per-parameter name symbols
    u32_t return_type;           // Return type descriptor
    u8_t return_nullable;        // Whether return is nullable
    u8_t is_static;              // New in 9.0: declared `static`; a non-static fn of a type is a method,
                                 // called on a receiver passed before its parameters
} gc_abi_function_t;
```

### ABI Container

```c
typedef struct {
    gc_allocator_t *allocator;      // Allocator owning the internal arrays
    gc_abi_symbols symbols;         // Symbol table
    gc_abi_attribute_t *attributes; // Attribute array
    gc_abi_type_t *types;           // Type array
    gc_abi_function_t *functions;   // Function array
    u32_t attributes_len;
    u32_t types_len;
    u32_t functions_len;
    u32_t version;                  // ABI version counter (incremented on schema changes)
    u16_t magic;                    // Magic number for validation
    u64_t crc;                      // CRC checksum
} gc_abi_t;
```

### Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `gc_abi__create` | `gc_abi_t *gc_abi__create(gc_allocator_t *allocator)` | Allocate a new ABI instance bound to `allocator`. |
| `gc_abi__finalize` | `void gc_abi__finalize(gc_abi_t *abi)` | Free all ABI memory (uses the allocator stored on the ABI). |
| `gc_abi__finalize_ex` | `void gc_abi__finalize_ex(gc_abi_t *abi)` | **New in 8.2.** Releases everything a load allocated, but not `abi` itself — for callers that own the `gc_abi_t` inline (e.g. on the stack or embedded in another struct) rather than through `gc_abi__create`. |
| `gc_abi__save` | `void gc_abi__save(const gc_abi_t *abi, gc_buffer_t *output)` | Serialize the entire ABI to a buffer. |
| `gc_abi__load` | `bool gc_abi__load(gc_abi_t *abi, gc_buffer_t *input)` | Deserialize an ABI from a buffer. |
| `gc_abi__get_symbol` | `gc_string_t *gc_abi__get_symbol(const gc_abi_t *abi, gc_symbol_t symb)` | Retrieve a symbol string by its symbol ID. |
| `gc_abi__save_header` | `void gc_abi__save_header(const gc_abi_t *abi, gc_buffer_t *b)` | Write only the ABI header to a buffer. |
| `gc_abi__check_header` | `gc_abi_header_check_error_t gc_abi__check_header(const gc_abi_t *abi, gc_buffer_t *b)` | Validate an ABI header against the current ABI. |

### Header Check Errors

```c
typedef enum {
    gc_abi_header_check_error_none          = 0,  // No error
    gc_abi_header_check_error_wrong_proto   = 1,  // Protocol version mismatch
    gc_abi_header_check_error_wrong_magic   = 2,  // Magic number mismatch
    gc_abi_header_check_error_wrong_version = 3,  // ABI version mismatch
    gc_abi_header_check_error_truncated     = 4   // Truncated header bytes
} gc_abi_header_check_error_t;
```

### Usage Examples

The ABI is normally created once at host startup, bound to the global allocator, and then attached to a `gc_program_t`. The program owns the ABI for its lifetime and frees it at shutdown.

```c
// Host startup: create the ABI, hand it to the program (program.c keeps it).
gc_allocator_t *global_allocator = gc_alloc__create(true);

gc_abi_t *abi = gc_abi__create(global_allocator);
gc_program_t *program = gc_program__create(abi, global_allocator);

// ... run the host using `program` ...

// Shutdown: release every ABI-owned array (symbols, types, attributes,
// functions). Uses the allocator stored on the ABI, so no allocator arg.
gc_abi__finalize(abi);
```

**`gc_abi__finalize` vs. `gc_abi__finalize_ex` (new in 8.2).** `gc_abi__finalize` frees the `gc_abi_t` struct itself in addition to its owned arrays — use it for an ABI obtained from `gc_abi__create`. `gc_abi__finalize_ex` frees only what a load allocated *into* an existing `gc_abi_t`, leaving the struct itself untouched — use it when the ABI lives inline (stack-allocated or embedded in another struct) rather than heap-allocated via `gc_abi__create`:

```c
gc_abi_t abi = {0};   // inline / stack-owned, not from gc_abi__create
gc_abi__load(&abi, input_buf);
// ... use abi ...
gc_abi__finalize_ex(&abi);   // frees symbols/types/attributes/functions; `abi` itself is untouched
```

**Persisting the ABI to and from a buffer.** `gc_abi__save` writes the full
ABI (symbol table, types, attributes, functions, header) into a buffer;
`gc_abi__load` reconstructs it. `gc_abi__load` returns `false` on a malformed
or truncated buffer, so always check it.

```c
gc_buffer_t *buf = gc_buffer__create(global_allocator);

// Serialize the whole ABI to bytes (e.g. before writing the "abi" file).
gc_buffer__clear(buf);
gc_abi__save(abi, buf);
// buf->data / buf->size now hold the serialized ABI; persist as needed.

// Later: deserialize into a fresh ABI bound to an allocator.
gc_abi_t *loaded = gc_abi__create(global_allocator);
buf->current = buf->data;            // rewind read cursor
if (!gc_abi__load(loaded, buf)) {
    // corrupt / truncated / wrong version — bail out
    gc_abi__finalize(loaded);
    return false;
}
```

**Header validation on the wire.** Binary requests/responses are prefixed with
the ABI header. The receiver writes its own header with `gc_abi__save_header`
and the peer validates the incoming header with `gc_abi__check_header`, which
returns a `gc_abi_header_check_error_t`. Anything other than
`gc_abi_header_check_error_none` means the client's schema is incompatible.

The ABI is reachable from the public, fully-defined `gc_program_t` (`prog->abi`),
which you obtain from the host with `gc_host__program(host)` or from the machine
context with `gc_machine__program(ctx)`.

```c
// Sender side: prefix the response buffer with the current ABI header,
// then serialize the payload after it.
const gc_program_t *prog = gc_machine__program(ctx);
gc_buffer_t *out = gc_machine__get_buffer(ctx);
gc_abi__save_header(prog->abi, out);
gc_slot__save((gc_slot_t){.b = found}, gc_type_bool, out, ctx, false);

// Receiver side: validate an incoming header against the current ABI.
// `in` is a gc_buffer_t* whose read cursor sits at the start of the peer's header.
gc_abi_header_check_error_t check_err =
    gc_abi__check_header(prog->abi, in);
if (check_err != gc_abi_header_check_error_none) {
    // wrong_proto / wrong_magic / wrong_version / truncated
    gc_machine__set_runtime_error(ctx, "incompatible ABI header from peer");
    return;
}
```

**Resolving symbols.** Symbol IDs (`gc_symbol_t`) index into the ABI symbol
table. `gc_abi__get_symbol` returns the interned `gc_string_t *` for an ID.
Note symbol 0 is reserved, so iteration starts at 1.

```c
// Look up a symbol string by its ID, and resolve a name back to an ID.
gc_string_t *name = gc_abi__get_symbol(abi, symb);          // ID -> string
u32_t symb = gc_program__resolve_symbol(prog, "MyType", 6); // string -> ID (0 if absent)
```


---

<a id="gcio-h"></a>
## gc/io.h — File I/O

Basic file I/O operations with platform-aware path separators.

### Constants

| Constant | Value (Unix) | Value (Windows) | Description |
|----------|-------------|----------------|-------------|
| `GC_PATH_SEP` | `'/'` | `'\\'` | Path separator character |
| `GC_PATH_SEP_S` | `"/"` | `"\\"` | Path separator string |

### Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `gc_io_file__open_rdwr` | `i32_t gc_io_file__open_rdwr(gc_string_t *path, gc_machine_t *ctx)` | Open a file for read/write. Returns file descriptor, or -1 on error. |
| `gc_io_file__open_read` | `i32_t gc_io_file__open_read(gc_string_t *path, gc_machine_t *ctx)` | Open a file for read-only. Returns file descriptor, or -1 on error. |
| `gc_io_open` | `i32_t gc_io_open(const gc_string_t *path, i32_t flags, gc_machine_t *ctx)` | Open a file with custom flags. Returns file descriptor. |
| `gc_io_file__sync` | `void gc_io_file__sync(i32_t fp)` | Flush file data to disk (fsync). |
| `gc_io__write_all` | `bool gc_io__write_all(i32_t fd, const char *data, u64_t data_len, u64_t *written)` | Write all `data_len` bytes of `data` to `fd`, retrying partial writes and `EINTR`. Returns `true` on success; `false` on error with `errno` set (`EIO` when `write` returns 0). `*written`, if non-NULL, is advanced by the number of bytes written. |

### Usage Examples

**Open a file for reading, then close it**

`gc_io_file__open_read` is a thin wrapper over `gc_io_open` with `O_RDONLY | O_BINARY`. It returns a raw POSIX file descriptor (or `-1` on error, with the runtime error already set on `ctx`). The caller owns the descriptor and must `close()` it.

```c
// path is a gc_string_t* already resolved (e.g. from an object field)
i32_t fp = gc_io_file__open_read(path, ctx);
if (fp == -1) {
    // gc_io_open already called gc_machine__set_runtime_error_syserr(ctx).
    // To attach context, overwrite it with a descriptive static message instead:
    gc_machine__set_runtime_error(ctx, "could not open file for reading");
    return;
}

// stat / mmap / read from fp ... (standard POSIX fstat on the returned fd)
struct stat s;
if (fstat(fp, &s) != 0) {
    close(fp);
    gc_machine__set_runtime_error(ctx, "error while getting file stats");
    return;
}

close(fp);
```

**Open with custom flags (write / append / truncate)**

Use `gc_io_open` directly when you need explicit `open(2)` flags. For write/create flags (`O_RDWR`/`O_WRONLY`), `gc_io_open` auto-creates missing parent directories along the path. Always OR in `O_BINARY` for portability.

```c
// Truncate-or-create for a fresh write, append to extend an existing file
i32_t fp = append
    ? gc_io_open(path, O_WRONLY | O_CREAT | O_APPEND | O_BINARY, ctx)
    : gc_io_open(path, O_WRONLY | O_CREAT | O_TRUNC | O_BINARY, ctx);
if (fp == -1) {
    // ctx error already set by gc_io_open
    return;
}

// ... write bytes to fp ...

gc_io_file__sync(fp);   // flush buffered data to disk (fsync)
close(fp);
```

**Read/write descriptor with directory creation**

`gc_io_file__open_rdwr` opens with `O_RDWR | O_CREAT | O_TRUNC | O_BINARY`, so it creates the file (and any missing parent directories) fresh. Pair it with `gc_io_file__open_read` for round-trips such as staging then re-reading a downloaded artifact.

```c
i32_t out_fd = gc_io_file__open_rdwr(filepath, ctx);
if (out_fd == -1) {
    return; // error set on ctx
}
// ... write the payload, then make it durable ...
gc_io_file__sync(out_fd);
close(out_fd);

// later, read it back
i32_t in_fd = gc_io_file__open_read(filepath, ctx);
if (in_fd == -1) {
    return;
}
// ... consume ...
close(in_fd);
```

**Write a whole buffer with partial-write/`EINTR` handling**

`gc_io__write_all` is the robust counterpart to a raw `write(2)`: it loops until every byte of `data` is written, restarting on `EINTR` and resuming after partial writes. It returns `false` with `errno` set on error (`EIO` when `write` returns 0), and advances `*written` (if non-NULL) by the number of bytes actually written so the caller can track progress.

```c
i32_t out_fd = gc_io_file__open_rdwr(filepath, ctx);
if (out_fd == -1) {
    return; // error set on ctx
}

u64_t written = 0;
if (!gc_io__write_all(out_fd, buf->data, buf->size, &written)) {
    close(out_fd);
    gc_machine__set_runtime_error_syserr(ctx); // errno set by gc_io__write_all
    return;
}
gc_io_file__sync(out_fd); // flush buffered data to disk (fsync)
close(out_fd);
```


---

<a id="gcstream-h"></a>
## gc/stream.h — Streams (io::Stream C API)

**New in 8.4.** Public C API behind the GCL `io::Stream<T>` type (the GCL natives are thin wrappers over it; see [standard_library.md](standard_library.md#stream)). A stream is an append-only, per-user file — `files/<user>/streams/<name>.ndjson` (or `.csv` for `gc_stream_format_csv`), `/` in the name maps to directories — that absorbs high-rate concurrent writes and wakes an optional callback task at most `max_dephasing_us` after records reach the file. **Every stream buffers its writes** (upstream `8e00f444a`, breaking): records reach the file once `flush_size` bytes are pending, at the latest `flush_step_us` after the first of them, on `gc_stream__flush` / `gc_stream__last_written_pos` / `gc_stream__reader`, on a `GET`/`HEAD` of the file through `/files`, and at a clean shutdown — a killed/crashed process loses what is still buffered. `gc_stream__flush` is the durability point (the old per-append `durable` fsync is gone). The runtime's own `log`, `host_metrics`, `task_metrics` and `http_metrics` streams are registered as root at host init. Every function is `gc_sdk`-exported.

> **Not pulled in by `greycat.h`** — `#include "gc/stream.h"` explicitly (it includes `gc/buffer.h` and `gc/type.h`).

### Types & Constants

```c
/// A registered io::Stream. Opaque. Entries live for the host's lifetime and never move.
typedef struct gc_stream gc_stream_t;

/// The format of a stream's records: one JSON value per line (`.ndjson`), or one CSV line with the default
/// `CsvFormat` (`.csv`). Fixed values, converted to and from the entries of the GCL `StreamFormat` enum by name (9.0).
typedef enum gc_stream_format {
    gc_stream_format_ndjson = 0,
    gc_stream_format_csv = 1,
} gc_stream_format_t;

/// The buffer size `Stream<T>::new` takes when its `flush_size` is null, in bytes (64KB).
#define GC_STREAM_DEFAULT_FLUSH_SIZE 64000
/// The longest buffering `Stream<T>::new` takes when its `flush_step` is null, in microseconds (1s).
#define GC_STREAM_DEFAULT_FLUSH_STEP_US 1000000
```

### Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `gc_stream__register` | `gc_sdk gc_stream_t *gc_stream__register(gc_host_t *host, u32_t user_id, u64_t permissions, const char *name, u32_t name_len, u32_t type_id, u32_t callback_fn_off, i64_t max_dephasing_us, u64_t flush_size, i64_t flush_step_us, gc_stream_format_t format, gc_buffer_t *err)` | **Signature changed (upstream `8e00f444a` / `0136bf785`): `bool durable` replaced by `u64_t flush_size, i64_t flush_step_us, gc_stream_format_t format`.** Register `name` for `user_id` and return its entry. Re-registering the same (user, name) with the same `type_id` returns the existing entry **as is** — the first registration's callback, `max_dephasing_us`, flush settings and `format` stay in force, the new ones are silently ignored; a different `type_id` is an error. `callback_fn_off` 0 = no callback (drain deadline never armed). Records are buffered and written once `flush_size` bytes are pending, or at the latest `flush_step_us` after the first of them; `flush_size` 0 writes each record as it comes. `user_id`/`permissions` are **trusted** (in-process API — never feed it request input). Returns `nullptr` on error with the reason in `err` (cleared first). |
| `gc_stream__find` | `gc_sdk gc_stream_t *gc_stream__find(gc_host_t *host, u32_t user_id, const char *name, u32_t name_len)` | The entry registered in this process for (user_id, name), or `nullptr`. |
| `gc_stream__append` | `gc_sdk bool gc_stream__append(gc_host_t *host, gc_stream_t *s, const char *record, u64_t len)` | **Signature changed (upstream `e7630e693`): new leading `host` param** — the host the stream was registered on; its stop flag interrupts a blocked write and its registry arms the callback. Append one pre-serialized record (`len` bytes **ending with `'\n'`**) to the stream's buffer, whole. The caller guarantees it is one record of the stream's format (a JSON value, or a CSV line) + newline (not checked). Returns `false` with `errno` `EINVAL` when the last byte is not `'\n'`. A failed write of the buffer to the file drops the records it held: it is logged, reported by the next `gc_stream__flush`, and the file is truncated back to the last accounted byte, so a partial record never prefixes the next one. |
| `gc_stream__flush` | `gc_sdk bool gc_stream__flush(gc_host_t *host, gc_stream_t *s)` | **New.** Write the buffered records to the file and sync it to disk; once it returns `true`, every record appended before the call is on disk. `false` with `errno` set when the write or the sync failed, or when a write since the previous call dropped records (that failure is then cleared). After a failed sync the records stay in the file but may not be on disk. |
| `gc_stream__write` | `gc_sdk bool gc_stream__write(gc_stream_t *s, gc_slot_t value, gc_type_t type, gc_machine_t *ctx)` | Serialize `value` in the stream's format and append it, as `gc_stream__append` does. An object whose type is not exactly the stream's type is refused (runtime error on `ctx`, `false`), as is a value the format cannot serialize. |
| `gc_stream__last_written_pos` | `gc_sdk i64_t gc_stream__last_written_pos(gc_host_t *host, gc_stream_t *s)` | **Signature changed: new leading `host` param.** Write the buffered records to the file, then return its size in bytes — the upper bound `gc_stream__reader` uses. |
| `gc_stream__name` | `gc_sdk const char *gc_stream__name(const gc_stream_t *s, u32_t *len)` | Registered name; length through `*len`. |
| `gc_stream__path` | `gc_sdk const char *gc_stream__path(const gc_stream_t *s, u32_t *len)` | File path, cwd-relative, NUL-terminated; length through `*len`. |
| `gc_stream__type` | `gc_sdk u32_t gc_stream__type(const gc_stream_t *s)` | The stream's record type id. |
| `gc_stream__reader` | `gc_sdk gc_object_t *gc_stream__reader(gc_stream_t *s, i64_t from, gc_machine_t *ctx)` | A `JsonReader` (or, for a CSV stream, a `CsvReader`) object over `[from, last_written_pos at call time)` reading the stream's `T`. It is the **bare generic** — the GCL `reader()` returns a `JsonReader<T>` / `CsvReader<T>` (built in GCL and bound via `Stream::bind_reader`), so a GCL slot typed `Reader<T>` refuses the C one. Returned **marked** (like `gc_machine__create_object`): store it, then `gc_object__un_mark`. |

### Usage Example

**Append records from a native function, then hand back a reader.** `type_id` is the stream's record type (e.g. a nativegen-generated type constant); the user/permissions must come from trusted plugin state, never from request input.

```c
#include "gc/stream.h"

gc_host_t *host = gc_machine__get_host(ctx);
gc_buffer_t *err = gc_machine__get_buffer(ctx);
gc_stream_t *s = gc_stream__find(host, user_id, "ingest/events", 13);
if (s == nullptr) {
    s = gc_stream__register(host, user_id, permissions, "ingest/events", 13, type_id,
                            0 /* no callback */, 0, GC_STREAM_DEFAULT_FLUSH_SIZE,
                            GC_STREAM_DEFAULT_FLUSH_STEP_US, gc_stream_format_ndjson, err);
    if (s == nullptr) {
        gc_machine__set_runtime_error(ctx, "stream registration failed");  // reason is in err
        return;
    }
}
// Serialize an object of exactly the stream's type (error already set on ctx on failure)
if (!gc_stream__write(s, (gc_slot_t) {.object = event}, gc_type_object, ctx)) {
    return;
}
// Or append pre-serialized NDJSON: must end with '\n'
static const char rec[] = "{\"id\":1}\n";
if (!gc_stream__append(host, s, rec, sizeof(rec) - 1)) { /* errno set */ }
// Durability point: write the buffer and fsync (also reports records dropped since the last flush)
if (!gc_stream__flush(host, s)) { /* errno set */ }

gc_object_t *reader = gc_stream__reader(s, 0, ctx);   // marked
if (reader != nullptr) {
    gc_machine__set_result(ctx, (gc_slot_t) {.object = reader}, gc_type_object);
    gc_object__un_mark(reader, ctx);
}
```

---

<a id="gcnode-h"></a>
## gc/node.h — Node Resolution

Functions for resolving node references from their compact `u64_t` representation into full slot values, and for reading/writing entries on node-backed collections.

> **9.0:** two new node kinds, `nodeSet<V>` (`gc_type_node_set`) and `nodeIndexSet<K, V>` (`gc_type_node_index_set`), share the backend; their ids are `prog->core.nodeSet` / `prog->core.nodeIndexSet`. **`nodeList` became positional**: values are only appended (`add`) or removed (`remove` shifts later ones down), an index is a position `0..size()-1`, and `set` was removed. Its internal keys are no longer the positions, so `node_get` with an encoded index no longer reads a `nodeList` position (the runtime uses an internal position lookup); only `node_set_at(..., add_semantic = true, ...)` (append) is valid on a `nodeList`.

> **These functions are NOT specific to plain `node` — the same API drives every node-backed collection variant.** All of `node`, `nodeTime`, `nodeList`, `nodeGeo`, and `nodeIndex` are stored on the same Sorted-Block-Index (SBI) backend and are addressed by an opaque `u64_t node_ref` (a packed block-id + in-block offset). `gc_node__resolve`, `gc_machine_native__node_get`, `gc_machine_native__node_set_at`, and `gc_node_single_value__clear` all take that `node_ref` and work identically regardless of which variant produced it. The runtime's own implementations confirm this: `node.c`, `nodetime.c`, `nodelist.c`, `nodegeo.c`, and `nodeindex.c` are thin wrappers that all delegate to this one shared family. So a native function holding a `node_ref` for any variant can read, write, and resolve entries with these calls — **the only thing that varies per variant is how the GCL-level key is encoded into the raw `u64_t key`** (see *Key encoding per variant* below).

### Single-Value Result

```c
typedef struct {
    gc_slot_t key;         // Entry key
    gc_slot_t value;       // Entry value
    gc_type_t value_type;  // Value type tag
    gc_type_t key_type;    // Key type tag
    u32_t node_type;       // Node type id
} gc_node_single_value_t;
```

### Functions

All of these work on any node variant — `node`, `nodeTime`, `nodeList`, `nodeGeo`, `nodeIndex` (and the 9.0 set kinds).

| Function | Signature | Description |
|----------|-----------|-------------|
| `gc_node__resolve` | `gc_slot_t gc_node__resolve(u64_t node_ref, gc_type_t *result_type, gc_machine_t *ctx)` | Resolve a node reference to its stored slot value. Writes the resolved type to `*result_type`. Marks the value if it is an object (caller must `gc_object__un_mark` it). This is the plain-`node<T>` dereference, and also the per-entry resolve used by every variant. |
| `gc_node__type_fits` | `gc_sdk bool gc_node__type_fits(u64_t node_ref, u32_t expected_id, gc_machine_t *ctx)` | **New (upstream `9bafd68ea`).** Whether node `node_ref` fits type `expected_id`, a specialization of the node's kind (`node<Q>`, `nodeList<T>`, ...): the type its block records is `expected_id`, or a specialization whose arguments fit **covariantly** (`node<Sub>` fits `node<Base>` and `node<Base?>`; `node<T?>` does not fit `node<T>`). `true` for a node whose block does not load, and for one whose block records the kind alone (a node built by generic code: its arguments are not known). |
| `gc_node__type_fits_strict` | `gc_sdk bool gc_node__type_fits_strict(u64_t node_ref, u32_t expected_id, gc_machine_t *ctx)` | **New.** As `gc_node__type_fits`, except a node whose block records the kind alone fits only when `expected_id`'s arguments are `any` — what such a node holds was never checked, so code relying on its arguments must not take it. (The same strict rule as the `node_fits` opcode.) |
| `gc_machine_native__node_set_at` | `void gc_machine_native__node_set_at(u64_t node_ref, gc_slot_t key_value, gc_type_t key_type, bool add_semantic, gc_slot_t value, gc_type_t value_type, gc_machine_t *ctx)` | Insert/update the entry identified by the typed `key_value` on `node_ref`. When `add_semantic` is `true` the key is treated as an append/auto position (e.g. `nodeList.add`). Used by `setAt`/`set`/`add` (on a `nodeList`, append only since 9.0). |
| `gc_machine_native__node_get` | `gc_node_single_value_t gc_machine_native__node_get(u64_t node_ref, u64_t key, u32_t expected_type_id, gc_machine_t *ctx)` | **Exact-key** read of a single entry (`key`/`value`/types/node type) from `node_ref`. `key` is the already-encoded raw `u64_t` (see encoding table). `expected_type_id` is the node variant the caller expects — `prog->core.nodeTime` / `.nodeGeo` / `.nodeIndex` / `.node` (9.0 fields; std's own natives use the `gc_core_nodeTime` etc. `extern u32_t` symbols of their generated `nativegen.h`, which an out-of-tree plugin does not have); see *Type-id guard* below. Returns a null single if no entry matches exactly. Backs `nodeTime.getAt`, `nodeGeo.get` (not `nodeList.get` since 9.0). |
| `gc_node_single_value__clear` | `void gc_node_single_value__clear(gc_node_single_value_t *value, gc_machine_t *ctx)` | Release/unmark the contents of a `gc_node_single_value_t` returned by `gc_machine_native__node_get` (and the internal `node_first`/`node_last`/`node_resolve`). **Always call this** on the returned single once you have consumed its slots, or object values leak a GC mark. |

### Key encoding per variant

`node_set_at` takes a typed key slot (`key_value` + `key_type`), but `node_get` takes the **raw `u64_t` key** that the entry is physically sorted by. Each variant maps its GCL-facing key to that raw `u64_t` differently — this is the one place the variants are not interchangeable:

| Variant | GCL key type | Raw `u64_t` key passed to `node_get` |
|---------|--------------|--------------------------------------|
| `nodeList` | `int` (position) | **9.0: not addressable by `node_get`** — internal keys are not positions (see note above) |
| `nodeTime` | `time` (µs since epoch) | `(u64_t)(time + INT64_MIN)` — same offset-binary on the timestamp; `nodeTime.resolve()` uses the ambient `ctx->current_time_offset` |
| `nodeGeo` | `geo` (geohash/Morton code) | the `geo` value used directly as `.u64` (already an unsigned, order-preserving code) |
| `node` | none (single slot) | n/a — a plain `node<T>` holds one value; use `gc_node__resolve` to dereference it (there is no per-key `node_get`) |
| `nodeIndex` | typed / multi-field key | usually not a flat `u64_t`, so `node_set_at` (typed key slot) is the normal path; the one exception is a `nodeIndex` keyed by a node, where the key node's own `u64_t` ref is passed straight through (this is how the runtime's vector index reads its values) |

> **Type-id guard (8.1).** `gc_machine_native__node_get` takes an `expected_type_id` and refuses to read a block of any other type. The check is `gc_program__is_type(prog, block->type, expected_type_id)`, so declared subtypes pass. On mismatch — or on an unresolvable block id — the call sets a runtime error on `ctx` (`"resolved block <id> is of type 'X' while 'Y' was expected"`) and returns a null single, guarding against type confusion from a forged or stale `node_ref`. Pass the id matching the variant you were handed (`gc_machine__program(ctx)->core.nodeTime` etc.). Always check `ctx` for a runtime error after the call when the `node_ref` came from untrusted input.

> **Exact vs. floor lookup.** `gc_machine_native__node_get` is an *exact* match. The temporal/range "resolve" semantics (`nodeTime.resolve`/`resolveAt`, `nodeList.resolve`) — return the entry with the largest key ≤ the requested key — plus broader range helpers (first / last / size / range-size / remove) are powered by internal *floor* lookups declared in the runtime's internal `machine.h`, **not** in the public `gc/node.h` SDK header, so they are not guaranteed available to out-of-tree plugins. The functions documented above are the publicly exported, uniform-across-variants surface.

### Usage Examples

#### Dereference a plain `node<T>` with `gc_node__resolve`

`gc_node__resolve` reads the single slot a `node<T>` points at and writes the resolved type through `result_type`. If the value is an object it is returned **marked**, so the caller owns one reference and must `gc_object__un_mark` it once consumed (e.g. after handing it to the result, which takes its own mark).

```c
// node<T>.resolve(): this == the node_ref
const u64_t node_ref = gc_machine__this(ctx).u64;
gc_type_t result_type = gc_type_null;
gc_slot_t result = gc_node__resolve(node_ref, &result_type, ctx);

gc_machine__set_result(ctx, result, result_type);
if (result_type == gc_type_object) {
    gc_object__un_mark(result.object, ctx); // release the mark gc_node__resolve added
}
```

Resolving many node references in a loop follows the same mark/unmark discipline per element:

```c
for (u32_t i = 0; i < param->size; i++) {
    gc_type_t arr_slot_type;
    gc_slot_t arr_slot;
    gc_array__get_slot(param, i, &arr_slot, &arr_slot_type);
    if (arr_slot_type == gc_type_node) {
        gc_type_t resolved_value_type;
        gc_slot_t resolved_value = gc_node__resolve(arr_slot.u64, &resolved_value_type, ctx);
        gc_array__add_slot(result, resolved_value, resolved_value_type, ctx);
        if (resolved_value_type == gc_type_object) {
            gc_object__un_mark(resolved_value.object, ctx); // un-mark each resolved object
        }
    } else {
        gc_array__add_slot(result, (gc_slot_t) {.object = NULL}, gc_type_null, ctx);
    }
}
```

#### Exact-key read with `gc_machine_native__node_get` + `gc_node_single_value__clear`

`node_get` takes the **raw** `u64_t` key (already encoded per variant — see the encoding table above), the `expected_type_id` of the variant, and returns a `gc_node_single_value_t`. Always pair it with `gc_node_single_value__clear` to release any object slots it holds. For `nodeTime` the timestamp is converted to offset-binary with `+ INT64_MIN`:

```c
// nodeTime.getAt(exactTime) — same offset-binary encode on the microsecond timestamp
const u64_t node_ref = gc_machine__this(ctx).u64;
const u64_t to_get_key = ((u64_t) gc_machine__get_param(ctx, 0).i64 + INT64_MIN); // exactTime param

gc_node_single_value_t single = gc_machine_native__node_get(node_ref, to_get_key, gc_machine__program(ctx)->core.nodeTime, ctx);
gc_machine__set_result(ctx, single.value, single.value_type);
gc_node_single_value__clear(&single, ctx);
```

A `nodeGeo` lookup uses the `geo` code directly as the `.u64` key (no offset shift), but the read/clear shape is identical:

```c
// nodeGeo.get(geo) — geohash/Morton code is already an order-preserving unsigned key
const u64_t to_get_key = key.u64;
gc_node_single_value_t single = gc_machine_native__node_get(node_ref, to_get_key, gc_machine__program(ctx)->core.nodeGeo, ctx);
gc_machine__set_result(ctx, single.value, single.value_type);
gc_node_single_value__clear(&single, ctx);
```

#### Insert / update with `gc_machine_native__node_set_at`

`node_set_at` takes the key as a **typed slot** (`key_value` + `key_type`), not a pre-encoded `u64_t` — the runtime encodes it for the variant. Pass `add_semantic = false` for an explicit set/setAt (nodeTime, nodeGeo, nodeIndex), and `true` for append-style adds where the key slot is ignored (the only valid form on a `nodeList` since 9.0):

```c
// nodeList.add(value): append — add_semantic = true, key slot is a placeholder
const u64_t node = gc_machine__this(ctx).u64;
const gc_slot_t value = gc_machine__get_param(ctx, 0);          // value
const gc_type_t value_type = gc_machine__get_param_type(ctx, 0);
gc_machine_native__node_set_at(node, (gc_slot_t) {.i64 = 0}, gc_type_int, /*add_semantic*/ true, value, value_type, ctx);
gc_machine__set_result(ctx, value, value_type);
```

```c
// nodeTime.setAt(exactTime, value): typed time key, add_semantic = false
const u64_t node = gc_machine__this(ctx).u64;
const gc_slot_t key = gc_machine__get_param(ctx, 0);            // exactTime
const gc_type_t key_type = gc_machine__get_param_type(ctx, 0);
const gc_slot_t value = gc_machine__get_param(ctx, 1);          // value
const gc_type_t value_type = gc_machine__get_param_type(ctx, 1);
gc_machine_native__node_set_at(node, key, key_type, /*add_semantic*/ false, value, value_type, ctx);
gc_machine__set_result(ctx, value, value_type);
```


---

<a id="gccolumn-h"></a>
## gc/column.h — Column Codecs (columnar storage)

**New header (upstream `270b34068`), not included by `greycat.h`** — `#include "gc/column.h"` explicitly. Since then values are **stored in columns**: the values of a node-collection block, the `node<T>` of one type (which share blocks of up to 128, and no new node past 64 KB since upstream `57512d579`), and an `Array` or a `Table` column holding `GC_COLUMN_MIN` (16) or more values of one scalar type are written one column at a time, in pages of `GC_COLUMN_PAGE` values (layout 2). Integers use runs, runs of deltas, delta + frame of reference, or frame of reference (GCD-divided offsets when that saves bits); floats use runs, ALP, ALP-RD or the XOR (Gorilla) coder. A C program that decodes GCB payloads or slots must expect `Array` / `Table` values written as columns. None of these functions is `gc_sdk`; they are mainly for code that reads or writes the store/GCB format itself.

### Constants

| Constant | Value | Description |
|----------|-------|-------------|
| `GC_COLUMN_MAX` | `4096` | The most values of one column: a block's, or a page of an Array or a Table column. |
| `GC_COLUMN_PAGE` | `1024` | Values of a page of an Array or a Table column: each page is a column of its own. |
| `GC_COLUMN_MIN` | `16` | From this many values set, an Array or a Table column of a scalar type is written as columns. |
| `GC_COLUMN_PAD` | `8` | Values a column array holds past the column itself: the decoders write whole rows of 8 values, and the encoders read them. |

### Types

`GC_SBI_BLOCK_MAX_MAX` is runtime-internal (not in the public headers).

```c
/// Scratch arrays of the column codecs, `GC_SBI_BLOCK_MAX_MAX + GC_COLUMN_PAD` values each.
typedef struct {
    u64_t *a;
    u64_t *b;
    u64_t *c;
} gc_column_scratch_t;
```

### Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `gc_column__bound` | `u64_t gc_column__bound(u32_t n)` | The most bytes `gc_column__encode_ints` or `gc_column__encode_floats` write for `n` values, slack included. |
| `gc_column__encode_ints` | `u32_t gc_column__encode_ints(const u64_t *values, u32_t n, char *out, const gc_column_scratch_t *scratch)` | Writes the `n` (1..`GC_COLUMN_MAX`) integers of `values` to `out` with whichever integer codec fits; returns the bytes written. `values` is readable up to `n` rounded up to 8. |
| `gc_column__decode_ints` | `bool gc_column__decode_ints(u64_t *out, u32_t n, const char *in, u64_t len, u32_t *consumed, const gc_column_scratch_t *scratch)` | Reads `n` integers written by `gc_column__encode_ints` from the `len` bytes at `in` into `out`, which holds `n + GC_COLUMN_PAD` values. `false` on a truncated or malformed column; else `*consumed` gets the bytes read. |
| `gc_column__encode_floats` | `u32_t gc_column__encode_floats(const u64_t *values, u32_t n, char *out, const gc_column_scratch_t *scratch)` | Writes the `n` (1..`GC_COLUMN_MAX`) float bits of `values`: runs, ALP, ALP-RD or the XOR coder, the smallest (the XOR coder counted at 1.5x its size since it decodes several times slower); returns the bytes written. `values` is readable up to `n` rounded up to 8. |
| `gc_column__decode_floats` | `bool gc_column__decode_floats(u64_t *out, u32_t n, const char *in, u64_t len, u32_t *consumed, const gc_column_scratch_t *scratch)` | Reads what `gc_column__encode_floats` wrote, as `gc_column__decode_ints` does. |
| `gc_compressor__encode` | `u32_t gc_compressor__encode(const u64_t *values, u32_t size, char *data)` | XOR coding of 64-bit values (Gorilla); returns the bytes written. |
| `gc_compressor__decode` | `bool gc_compressor__decode(u64_t *values, u32_t size, const char *data, u64_t data_len, u32_t *consumed)` | Decode `size` values from the bitstream at `data` (at most `data_len` readable bytes). `false` on a truncated or malformed stream; on success `*consumed` gets the bytes read. `values` must have room for `size` entries — the count is the caller's to validate. |
| `gc_column__bits_set` | `u32_t gc_column__bits_set(const u8_t *bitset, u64_t n)` | Number of bits set among the first `n` bits of `bitset`, lowest bit of each byte first. |
| `gc_column__slot_type_fits` | `bool gc_column__slot_type_fits(gc_type_t type)` | Whether an Array or a Table column of `type` is written as columns when it holds no single value: bool, char, int, float, time, duration, geo, cubic, enum and node references. |
| `gc_column__of_slot` | `static inline u64_t gc_column__of_slot(gc_slot_t slot, gc_type_t type)` | The 64 bits a column stores for `slot` of `type`: 0 or 1 for a bool, the entry of an enum (`slot.tu32.right`), else `slot.u64`. |
| `gc_column__write_pages` | `void gc_column__write_pages(const u64_t *values, u32_t n, bool floats, gc_buffer_t *buffer, gc_allocator_t *allocator)` | Writes the `n` values of `values` (readable up to `n + GC_COLUMN_PAD`) to `buffer` in pages of `GC_COLUMN_PAGE`, each a float column when `floats`, else an integer column. |
| `gc_column__read_pages` | `bool gc_column__read_pages(u64_t *out, u32_t n, bool floats, gc_buffer_t *buffer, gc_allocator_t *allocator)` | Reads `n` values written by `gc_column__write_pages` into `out`, which holds `n + GC_COLUMN_PAD`. `false` on a truncated or malformed stream, or when out of memory. |
| `gc_column__load_slots` | `bool gc_column__load_slots(gc_slot_t *slots, u8_t *types, u32_t stride, u32_t room, u32_t n, const char *null_bitset, gc_type_t type, u32_t abi_type, gc_buffer_t *buffer, const gc_machine_t *ctx)` | Reads a column of `n` slots of `type` written as columns (layout 2): slot `i` at `slots[i * stride]`, its type at `types[i * stride]`; null where `null_bitset` (nullptr: none) has its bit set, else the next value of the stream. An enum of `abi_type` is checked against its entries. `slots` holds `room` slots: with `n + GC_COLUMN_PAD` of them, contiguous and no null, values are decoded in place. `false` on a malformed stream. |

### Example — round-trip an int column

```c
#include "gc/column.h"

// scratch arrays sized GC_SBI_BLOCK_MAX_MAX + GC_COLUMN_PAD each (allocated by the caller)
bool roundtrip(const u64_t *vals, u32_t n, gc_column_scratch_t *scratch, char *tmp, u64_t *out) {
    // tmp holds gc_column__bound(n) bytes; vals readable up to n rounded up to 8; out holds n + GC_COLUMN_PAD
    u32_t len = gc_column__encode_ints(vals, n, tmp, scratch);
    u32_t consumed = 0;
    return gc_column__decode_ints(out, n, tmp, len, &consumed, scratch) && consumed == len;
}
```
