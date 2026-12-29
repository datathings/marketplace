---
name: init
description: Initialize CLAUDE.md with generic GreyCat development guidelines
allowed-tools: Write, Read, Bash
---

# Initialize GreyCat Project Documentation

**Purpose**: Generate CLAUDE.md with generic GreyCat best practices.
**Run When**: New GreyCat project, or setting up Claude Code integration.

---

## Steps

1. **Check CLAUDE.md exists** — if yes, ask to backup or cancel.
2. **Detect features**:
   - Frontend: `app/` exists, or `package.json` has `vite-plus` / `@greycat/web` / `@awesome.me/webawesome`. A project with a `frontend/` directory or `lit` in `package.json` is on the old stack: say so and point to "Moving off the old stack" in `/greycat:upgrade`.
   - GreyCat version: parse `@library("std", ...)` from `project.gcl`.
3. **Check `.gitignore`** — create or append GreyCat entries if missing.
4. **Write CLAUDE.md** from the template below: replace `[One-line project description]` / `[version]`; drop the frontend sections (commands, stack, structure, coding style, testing, env) if there is no frontend; keep all backend sections.
5. **Report**: created files + next steps (replace placeholders, commit).

---

## CLAUDE.md Template

```markdown
# CLAUDE.md

[One-line project description]

## Behavioral Guidelines

Bias toward caution over speed. Use judgment for trivial edits; for `.gcl`, persistence, or `@expose` endpoints follow these strictly.

**1. Think Before Coding** — State assumptions explicitly. If multiple interpretations exist (`nodeIndex` vs `Map`, persisted vs `@volatile`), present them. Read `lib/std/*.gcl` for real examples — don't guess by analogy to Java/TypeScript.

**2. Simplicity First** — Minimum code that solves the problem. No speculative features, single-use abstractions, `@volatile` "for later", `try/catch` on internal helpers, or unused generics.

**3. Surgical Changes** — Touch only what's needed; match existing style (snake_case fields, camelCase functions). `Grep` before deleting any type/function/field; remove orphans your changes create. Regenerate (never hand-edit) `project.d.ts`.

**4. Goal-Driven Execution** — Define verifiable success: lint clean, `greycat test` green, endpoint returns expected shape. For multi-step tasks, state a brief plan with per-step verification.

---

## ⚠️ CRITICAL RULES

### 1. ALWAYS LINT AFTER EACH CHANGE
```bash
greycat lint  # Verify 0 errors after ANY change
```

### 2. VERIFY BEFORE DELETING
`Grep` for usages before removing any type/function/variable.

### 3. GOTCHAS
Don't write GCL by analogy to another language — check the **Common Pitfalls** table below first: String `slice`/`split(' ')`/`.chars()`, global `log(x)`/`sqrt(x)`, no `static fn <T>`, `Array<T> {}` (not `::new()`), `nodeIndex.set` (not `.add`), named `@volatile` returns, `abstract` from day 1, `T?` on persisted types, reserved words (`limit`/`skip`), generic-return erasure.

### 4. USE GREYCAT SKILL & REVIEW COMMANDS
**Mandatory** for GCL backend work: use the `/greycat` skill. Before releases / after refactors, run the two review hubs:
- **`/greycat:backend`** — dead code, anti-patterns, type safety, performance & concurrency, `@expose` API security, test coverage.
- **`/greycat:frontend`** — the web stack, performance, Lighthouse/SEO, type safety, testing (only if `app/` exists).

---

## Commands

```bash
# Backend
greycat lint              # Lint (after EVERY change!)
greycat fmt               # Format (default write mode; --mode=check for a CI gate)
greycat build/test/serve       # Build/test/serve (port 8080)
greycat run [function]         # Run function (default: main)
greycat codegen ts             # Generate project.d.ts
greycat install                # Install libraries

# Frontend (if exists)
vp install                     # install frontend deps (after greycat install, which fills lib/sdk_web)
vp check                       # format, lint, types (--fix corrects the first two)
vp build                       # build app/ -> webroot/
greycat dev                    # build watcher + serve API and assets on one origin (:8080)
greycat codegen ts             # regenerate project.d.ts after backend type/@expose changes
```

> Install `vp` once: `curl -fsSL https://vite.plus | bash`. It downloads and runs the pnpm that `package.json` pins: never call npm, npx or pnpm to install.

---

## Stack

- **Backend**: GreyCat [version] (GCL)
- **Frontend** (if exists) — four packages, and nothing else (no Lit, React, Shoelace, lucide, router, state, CSS, i18n or chart library):
  - **Vite+** (`vite-plus`) — install, format, lint, type-check, test, build
  - **TypeScript 7**, with JSX
  - **Web Awesome** (`@awesome.me/webawesome`, `wa-*`) — every visual element, layout utilities, icons, `--wa-*` tokens
  - **GreyCat SDK** (`@greycat/web`, from the `sdk_web` library) — typed backend calls, and the JSX runtime that turns JSX into DOM elements
- **Libraries**: `@library("std", "[version]")`, `@library("sdk_web", "[version]")` (if frontend), `@library("explorer", "[version]")`
- **Testing**: backend `@test`

**Frontend Setup**: `greycat install sdk_web`, then create `package.json`, `pnpm-workspace.yaml`, `vite.config.ts`, `tsconfig.json` and `app/` exactly as `lib/std/skills/reference/webapp.md` shows. Read it before any frontend work.

---

## Project Structure

```
.
├── project.gcl                # Entry point, libraries, permissions
├── src/<feature>/
│   ├── <feature>.gcl          # Data models + global indices + service
│   ├── <feature>_api.gcl      # @expose + @volatile views
│   ├── <feature>_reader.gcl   # CSV/JSON readers (optional)
│   └── <feature>_writer.gcl   # Writers (optional)
├── test/<feature>_test.gcl
├── app/                       # the entire frontend, if exists
│   ├── pages/                 # one index.html + index.tsx per page, path == URL
│   ├── components/            # functions returning elements (imported as ~/components/x)
│   ├── public/                # copied as-is into webroot/ (icons, llms.txt)
│   ├── session.tsx            # opens the session, or asks for a login
│   ├── web-awesome.d.ts       # types the wa-* tags in JSX
│   └── theme.css              # brand: --wa-* token overrides
├── package.json / pnpm-workspace.yaml / vite.config.ts / tsconfig.json   # Root level
├── project.d.ts               # generated by `greycat codegen ts` (ambient gc.* types, gitignored)
├── webroot/                   # Built frontend + greycat explorer (gitignored)
│   ├── robots.txt sitemap.xml site.webmanifest      # SEO discoverability
│   └── llms.txt               # LLM-friendly Markdown site index
├── lib/                       # Installed libs (gitignored)
├── gcdata/                    # DB storage (gitignored)
└── CLAUDE.md
```

**⚠️ Filename = module name.** Two `.gcl` files with the same basename collide at lint, regardless of folder. Convention: `src/orders/orders.gcl` (model + service), everything else gets a suffix (`orders_api.gcl`, `orders_reader.gcl`, …). On `Unknown type T` lint errors, disambiguate with FQN: `mod::T`.

---

## .gitignore Essentials

```gitignore
/gcdata /lib /webroot
project.d.ts project.gcp /project_types
/node_modules /.pnp .pnp.js
/dist /build /coverage /outputs /generated
.env .env.* /.parcel-cache
.DS_Store Thumbs.db
.vscode/ .idea/ *.swp *.swo
__pycache__/ *.pyc *.pyo
npm-debug.log* yarn-*.log* pnpm-debug.log*
.playwright-mcp/
```

---

## Coding Style

### Backend (GCL)

- **Documentation (REQUIRED)**: `///` on ALL functions/types with `@param`/`@return`/`@throws`/`@example`; section headers via `// ===`.
- **Services**: abstract types + static methods; `@volatile` for transient types; null-safe with `?`.
- **Error Handling (MANDATORY)**: try/catch on ALL `@expose`; typed errors only (no `throw "string"`); `error()` log + re-throw.
- **Invariants via `private`**: read-public, write-private — mutations only through methods on the type.
- **Collections**: `Array<T> {}`, `Map<K,V> {}`, `nodeIndex<K, node<V>>`. Initialize non-nullable collection fields in the object literal, or declare them nullable.
- **Naming**: snake_case fields, camelCase functions, `…View` suffix for `@volatile` API response types.

```gcl
// Typed error hierarchy — src/errors.gcl
@volatile abstract type AppError { code: String; message: String; }
@volatile type NotFoundError   extends AppError { id: String; }
@volatile type ValidationError extends AppError { field: String; }
@volatile type AuthError       extends AppError {}

@expose @permission("public")
fn document(id: String): Document {
  try {
    var doc = documents_by_id.get(id);
    if (doc == null) {
      throw NotFoundError { code: "NOT_FOUND", message: "...", id: id };
    }
    return doc.resolve();
  } catch (ex) {
    error("document(${id}) failed: ${ex}");
    throw ex;
  }
}
```

### Frontend — if exists

`lib/std/skills/reference/webapp.md` is the reference: config, login gate, components, theming. The rules that matter most:

- **Login gate**: every page goes through `start` of `app/session.tsx`. `gc.<module>.*` works only after `gc.sdk.init()` resolves.
- **JSX makes DOM elements, once**: no re-render. To update, keep the element and set its properties, or swap it with `replaceChildren`.
- **Components** are functions returning an element, one per `.tsx` file, with a CSS file of their own nested under one class. No class, decorator, custom element or shadow root.
- **Props are properties**: `className`, `attr:aria-label` for an attribute, `on<event>` with the exact event name (`onchange` on form controls, never `onwa-change`).
- **Web Awesome**: import each component on its own. Look there, then in the browser, before considering a package, and never add one without asking.
- **Tokens**: colors, spacing, radii and sizes come from `var(--wa-*)`, re-branded in `app/theme.css`.
- **Types**: `greycat codegen ts` after every backend type or `@expose` change. Never edit `project.d.ts` nor mirror a GreyCat type by hand; a stale client gets HTTP 422.
- **SEO**: `<html lang>`, unique `<title>`, meta description, Open Graph and JSON-LD in each `index.html`; `llms.txt` in `app/public/`. Fluid layout, no horizontal scroll at 360px.

### Testing

**Backend**: `@test` annotation, `test_function_scenario` naming, `Assert::`.
```gcl
@test fn test_search_validQuery() {
  var results = SearchService::search("test");
  Assert::notNull(results);
}
// Optional lifecycle: fn setup() / fn teardown() (detected by name, no annotation)
```

**Runner semantics**:
- Tests in the same module share state across `@test` fns (mutations visible to the next; NOT persisted to disk).
- `greycat test` runs the whole project in one process — a SEGFAULT/compile error poisons all tests.
- **Wipe `gcdata/` for clean runs**: `rm -rf gcdata && greycat test`.
- Single test: `greycat test <test_fn_name>` (a bare `@test` function name, e.g. `greycat test test_echo`; omit to run all). It is NOT a file path or directory.
- Cross-module helpers in `test/test_helpers.gcl` must be plain `fn` (not `private`).

**Exit codes**: `0`=success · `1`=generic CLI error (missing file / bad option) · `2`=compile/load error (all tests affected). A crash/timeout (segfault, killed) obviously invalidates the run.

**Test isolation patterns**: `EmailService::disable()` kill switches, redirect writes via `Uuid::v4()` scratch paths, `skipHeavyImportersForTests()` flag, `cleanTearDir()` teardown.

**Frontend**: `vp check` and `vp build` are the gate. Unit tests run with `vp test`, browser tests as in `lib/std/skills/reference/webapp-tests.md`, both optional.

---

## GreyCat Language Patterns

### Nullability
```gcl
var city: City?;                       // nullable
city?.name?.size();                    // optional chaining
city?.name ?? "Unknown";               // nullish coalescing
(answer as String?) ?? "default"       // ⚠️ parens for cast + coalescing
if (country == null) { return null; }
return country->name;                  // ✅ no !! after null check
```
**⚠️ NO TERNARY** — use if/else.

### Nodes (Persistence)
```gcl
type Country { name: String; code: int; }
var n = node<Country>{ Country { name: "LU", code: 352 }};
n->name;              // arrow: deref + field (read/write)
n.resolve();          // payload (or null)
*n;                   // unary deref
n.set(v);             // rebind primitive node (node<int>{0}.set(5))
```

**Node ownership** — an object belongs to exactly ONE node. To index by multiple keys, store the SAME `node<T>` ref:
```gcl
var item = node<Item>{ Item { id: 1, name: "x" } };
by_id.set(1, item);     // both indices point at
by_name.set("x", item); //   the same persistent node
```

**String dedup**: use `node<String>` instead of `String` when the same value repeats across many objects.

**Lazy init** for nullable collection attrs: `this.entries ?= nodeIndex<String, node<V>>{};`

**Polymorphism** works through node-wrapped values + abstract methods:
```gcl
abstract type Animal { abstract fn speak(): String; }
type Dog extends Animal { fn speak(): String { return "woof"; } }
animals.set("d", node<Animal>{ Dog {} });
animals.get("d")?->speak();             // dispatches to Dog
```
Concrete methods on `abstract type` CANNOT be overridden — declare `abstract` from day 1 if subtypes need different behavior.

### Indexed Collections
| Persisted | Key | In-Memory |
|-----------|-----|-----------|
| `nodeList<node<T>>` | int | `Array<T>` |
| `nodeIndex<K, node<V>>` | K | `Map<K,V>` |
| `nodeTime<node<T>>` | time | — |
| `nodeGeo<node<T>>` | geo | — |

**⚠️ CRITICAL**: Initialize non-nullable collection FIELDS on creation (`City { streets: nodeList<node<Street>>{} }`) or declare them nullable. Module-level `node*` collections auto-initialize; type fields do not.

---

## Concurrency & Tasks

**`await` fans out inside a task context.** An `@expose` HTTP call is already enqueued as a task, so `await(jobs)` fans out over an HTTP POST. The serial case is a one-shot `greycat run` script. To dispatch a long HTTP call as a *background* task (return `task_id` immediately, poll later), set the `task: true` header:
```bash
curl -H "task: true" -X POST -d '[]' http://localhost:8080/module::compute  # background task, returns task_id
./bin/greycat run compute                                                    # one-shot CLI run (jobs run serially)
```
**Don't** "fix" non-parallel HTTP via `System::exec` + `&; wait` — the second `System::exec` in a non-task HTTP request throws uncatchable `"terminated PID X"`.

**Request TTL kills + try/catch does NOT fire** — the request TTL (`--request_ttl` flag, `serve` only) defaults to 20s. Past that the runtime tears down the handler with no exception. For long endpoints, raise `--request_ttl` or move to a background task.

**Fork-join**:
```gcl
// Prefer `Array<Job>` over `Array<Job<T>>`; cast each `.result()` at the call site.
var jobs = Array<Job> {
  Job { function: jobs::compute, arguments: [100] },     // use real <module>::<fn>
};
await(jobs, MergeStrategy::strict);                       // 2nd arg required
var first = jobs[0].result() as int;                      // cast at collection time
```

**"Stale await state" error** — if a call-frame variable holds a node-backed value (resolved node, time, Array of payloads) when `await` runs, you get `"wrong state before await..."`. Fix: isolate `await` in its own helper and build the result Array AFTER it returns.

**Batch discipline**:
- Batch `await` jobs in **~120**, never full worker count. Leave ≥8 threads for the OS. No nested `await`.
- Pre-allocate shards in a sequential phase. Inside parallel jobs: only WRITE to existing nodes — no `node<T>{...}` constructors, no `nodeIndex` instantiation, no edges to shared parents. Global indices are read-only during parallel phases.

**Recurring tasks**:
```gcl
Scheduler::add(
  jobs::nightly_job,                                                // <module>::<fn>
  DailyPeriodicity { hour: 2, minute: 0, second: 0, timezone: TimeZone::UTC },
  PeriodicOptions { start: time::now(), max_duration: 1_hour }
);
```

**Task lifecycle**: `empty → waiting → running → await → ended | error | cancelled | ended_with_errors`.
- Status: `Task::is_running(task_id)` / `Task::running()` / `Task::history(offset, max)` (there is no `Task::info` RPC).
- Result: `GET /files/<user_name>/tasks/<task_id>/result.gcb?json`.

**Atomicity**: each `fn` invocation is one atomic transaction — an uncaught throw rolls back all graph mutations.

---

## API Routing (@expose)

| Route shape | Reachable at | Notes |
|-------------|--------------|-------|
| `POST /<module>::<fn>` | free-standing `@expose` fn | module = source file basename; body = JSON array of positional args |
| `POST /<module>::<Type>::<fn>` | `@expose` static fn on a type | three segments (full FQN), e.g. `/runtime::Identity::current_id` |
| `POST /` (JSON-RPC) | any `@expose` fn | `{ "method": "<module>.<fn>", "params": [...] }` — dots, not `::` |

**Rules**:
- Call the explicit `/<module>::<fn>` (or the JSON-RPC method) from clients — there is no bare `/<fn>` route.
- `/runtime::Identity::logout` works because `runtime` is a module name — there is NO literal `/runtime::` routing namespace.
- `@expose("path")` exposes the function at that exact arbitrary path (e.g. `@expose("api/users")`); it need NOT match the fn name. Whatever path you declare is what clients and the generated SDK must call.
- `@permission(public)` is invalid (identifier); use `@permission("public")` (quoted). A bare `@expose` already requires `api` (authenticated) — the recommended default.
- Declare roles in `project.gcl`: `@role("user", "public", "api");`.

---

## Stdlib Recipes

**Logging**: `info()/warn()/error()` for structured logs (CSV under non-TTY). `println()` for stdout. `pprint(obj)` to dump typed objects.

**Sort**: field-reference (no comparator lambdas):
```gcl
entries.sort_by(LeaderboardEntry::balance, SortOrder::desc);
```

**Downsampling** (modes: fixed, fixed_reg, adaptative, dense):
```gcl
var pts: Table<any?> = nodeTime::sample([series], start, end, 1000, SamplingMode::adaptative, null, null);
// Returns a Table; pivot to typed (time, float) pairs yourself if needed.
```

**Typed CSV**:
```gcl
// Use the Csv:: module (CsvFormat is non-generic). See lib/std/skills/reference/stdlib.md for full surface.
var fmt = CsvFormat {};                                  // configure separator, quote, header, etc.
var stats = Csv::analyze(["./data.csv"], fmt);           // schema inference
var table = Csv::sample(["./data.csv"], fmt, 1000);      // first 1000 rows into a Table
```

**Geo**:
```gcl
var box = GeoBox { sw: geo{49.0, 5.9}, ne: geo{50.2, 6.5} };
if (box.contains(geo{49.6, 6.1})) { /* ... */ }
// Iterate then test (nodeGeo has no `.filter()` method):
for (pos: geo, s in sensors) { if (box.contains(pos)) { /* ... */ } }
```

**Iterate nullable collection**: `for (i, v in maybe_list?) { /* ... */ }` (`?` propagates null through the head).

---

## Common Pitfalls

| ❌ Don't | ✅ Do |
|---------|-------|
| `String.substring()` | `String.slice(from, to)` |
| `String.split(" ")` | `String.split(' ')` (char) |
| `String.get(i)` | `.chars()` (NFKD+casefold) or Buffer |
| `x.log()` / `x.sqrt()` | `log(x)` / `sqrt(x)` (globals) |
| Delete without Grep | Grep first |
| Skip linting | Lint after EACH change |
| `static fn process<T>` | Remove static OR generics |
| `Array<T>::new()` | `Array<T> {}` |
| `nodeList<T>` for local | `Array<T>` for non-persistent |
| Missing @volatile on DTO | Always add @volatile |
| Uninitialized non-nullable collection field | Initialize `{}` or make nullable |
| `nodeIndex.add(k, v)` | `nodeIndex.set(k, v)` |
| `throw "string"` | `throw TypedError { code, message, id }` |
| @expose without try/catch | Always wrap + `error(...)` |
| Bare-name route | `/<module>::<fn>` |
| `@permission(public)` ident | `@permission("public")` quoted |
| Assuming `@expose("path")` = default route | Custom path overrides `<module>::<fn>` — call the declared path |
| Bare `id`/`ids` params | `documentId`/`partyIds` |
| Anonymous return structs | Named `@volatile` type |
| Override concrete on abstract | Make abstract from day 1 |
| `!!` to silence analyzer | Only on init-guaranteed registry lookups |
| Fresh `node<T>` on re-import | Look up prior, upsert |
| Same object in two indices | Same `node<T>` ref in both |
| Non-nullable field on persisted type | `T?` until backfilled |
| `time::new(n, seconds)` on raw epoch | Magnitude-route first |
| `x as T? ?? "default"` | `(x as T?) ?? "default"` |
| `Array<Job<T>>` | `Array<Job>` + cast `.result() as T` |
| `Array<Wrapper<T>>` generic return (erased at runtime) | Non-generic type + `value: any` + cast at call site |
| `var limit: int` (reserved word) | rename (e.g. `var k`) — `limit` / `skip` are reserved (sampling clause) |
| Background dispatch header `task:''` | `task: true` (truthy) header |
| Catching the 20s TTL kill | You can't — raise `--request_ttl` or move to task |
| Functions without `///` docs | Document ALL functions |

---

## Database

**No migrations.** Adding a non-nullable field **without a default** to a persisted type with existing data **fails to load** — add it as nullable (`T?`) until backfilled, or give it a default (a non-null field WITH a default auto-migrates). Removing a field auto-migrates (dropped on next save); **renaming** requires a reset (looks like remove + add). Dev reset: `rm -rf gcdata && greycat run import`.

**Production safe-rollback deploy**:
```bash
systemctl stop greycat
mv gcdata gcdata_bk           # rotate, don't delete
greycat run import            # replay importers
./bin/greycat defrag          # reclaim storage
systemctl start greycat
# rollback: rm -rf gcdata && mv gcdata_bk gcdata && systemctl restart greycat
```

**Upsert, never duplicate** on re-import. An importer that wipes a `nodeIndex`/`nodeTime`/`nodeGeo`/`nodeList` MUST reuse the prior `node<T>` per key:
```gcl
var prev = items;
items = nodeIndex<String, node<Item>>{};
for (i, row in rows) {                                  // Array iteration requires 2 params
  var existing = prev.get(row.id);
  if (existing != null) { existing->name = row.name; items.set(row.id, existing); }
  else { items.set(row.id, node<Item>{ Item { id: row.id, name: row.name } }); }
}
```

**Time ingest**: never `time::new(n, seconds)` blindly — feeds mix units. Magnitude-route:
```gcl
fn epochToTime(n: int): time {
  if (n < 100_000_000_000) return time::new(n, DurationUnit::seconds);        // <1e11
  else if (n < 100_000_000_000_000) return time::new(n, DurationUnit::milliseconds);  // <1e14
  else return time::new(n, DurationUnit::microseconds);
}
// Note: DurationUnit has no `nanoseconds` — caller must downscale.
```

---

## Production & Operations

- **Logs** — `info/warn/error` are **silently swallowed under non-TTY** (systemd, docker without `-t`). The backend writes every log line to **`files/root/log.csv`**: `tail -f files/root/log.csv`.
- **Security & rate limiting** — `std::Scheduler` has no throttle primitive; `@permission("public")` auth endpoints have NO in-process rate limiting. Mitigate externally: bind to loopback, front with nginx `limit_req_zone` keyed on `$binary_remote_addr`.
- **systemd** — use **project-local `./bin/greycat`** in `ExecStart` (host-wide `~/.greycat/bin/greycat` has been observed stale at `0.0.0`). Dev builds report `0.0.0` from `--version` — treat as "latest".

---

## Environment

```bash
# Backend (.env)
GREYCAT_PORT=8080
GREYCAT_WEBROOT=webroot
GREYCAT_CACHE=30000
```

## Auth & Permissions

**project.gcl**:
```gcl
@permission("app.admin", "admin permission");
@permission("app.user",  "user permission");
@role("admin", "app.admin", "app.user", "public", "admin", "api");
@role("user",  "app.user", "public", "api");
```

**Usage**: `@permission("app.user")`, `SecurityService::getLoggedUser()`.

---

## Development Workflow

1. Use the `/greycat` skill for backend work.
2. `greycat lint` after EVERY change (0 errors required); `greycat fmt` to format.
3. `Grep` before deleting; `greycat codegen ts` after backend type changes.
4. Test: `greycat test` (backend); `vp check && vp build` for frontend.
5. Before releases: `/greycat:backend` (full backend review) and, if `app/` exists, `/greycat:frontend`.

---

## Consistency Checklist

- [ ] `greycat lint` shows 0 errors; `greycat fmt` applied
- [ ] All `@expose` have try/catch + `error()` log; all thrown errors are typed
- [ ] All functions/types have `///` docs
- [ ] Transient/API types are `@volatile` (`…View` suffix)
- [ ] Non-nullable collection fields initialized in literal
- [ ] No `static fn <T>` (generic statics)
- [ ] `@expose` routes use explicit `/<module>::<fn>` from clients
- [ ] `greycat codegen ts` re-run after backend type changes
- [ ] Re-import path is upsert
- [ ] New fields on persisted types are nullable OR `gcdata/` reset planned
- [ ] Frontend dependencies are `vite-plus`, `typescript` 7, `@awesome.me/webawesome` and `@greycat/web` (`file:./lib/sdk_web`), nothing else; `autoInstallPeers: false`
- [ ] Every page goes through `app/session.tsx` before any `gc.<module>.*` call
- [ ] Web Awesome imported per component; icons served by the app; no hardcoded colors/sizes
- [ ] `vp check && vp build` pass
- [ ] Responsive: `viewport` meta, fluid layout, no horizontal scroll at 360px, adequate tap targets
- [ ] SEO head present (title, meta description, canonical, OG/Twitter, JSON-LD, `lang`)
- [ ] `robots.txt`, `sitemap.xml`, web manifest, and `llms.txt` shipped to `webroot/`
- [ ] Tests pass (`rm -rf gcdata && greycat test`)

---

## LSP

`greycat lsp` — autocomplete, hover, go-to-def, diagnostics, format, rename. Always run `greycat lint` before commit.

More: https://doc.greycat.io/
```
