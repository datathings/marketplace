---
name: greycat
description: Builds, runs, and edits GreyCat projects. GreyCat is a statically-typed language plus runtime for graph-persistent, time-series-aware applications. Use when reading or writing `.gcl` source, when the user mentions GreyCat / project.gcl / nodeTime / nodeList / nodeIndex / nodeGeo / @expose / @library, or when the task involves running `greycat <command>`, deploying a project, or reasoning about gcdata/, lib/, files/, webroot/.
---

# GreyCat

GreyCat is **one language and one runtime in one binary**. A project lives in a directory rooted at `project.gcl`. The `greycat` binary compiles it, runs it, serves it as an HTTP server, manages users, and stores its state in `gcdata/`. There is no separate database, queue, or web server.

`.gcl` source files are organized into projects with a single entrypoint named `project.gcl`, whose `@include` pragmas (valid in that file only) plus the `@library` pragmas of every module they reach form the closure of analyzed modules. Compiled and run by the `greycat` runtime; statically analyzed by `greycat lint` and formatted by `greycat fmt`.

Beyond the required `std`, GreyCat publishes optional **domain libraries** on its registry, `registry.greycat.io` (HTTP client, Kafka, MQTT, OPC UA, PostgreSQL, Parquet, S3, LLM inference, linear algebra, full-text search, and many more). Before hand-rolling a domain integration, search the registry for one that already fits and read its skill, as [reference/libraries.md](reference/libraries.md) shows, then pull it in with `greycat install <name>`, which writes the `@library` pragma and installs it. Let `greycat install --bump` (optionally `--branch=<name>`) resolve and write the version pins, and do not hand-edit them into `project.gcl`.

## Anti-hallucination rule

GreyCat is **not** Java, Rust, Kotlin, Python, or TypeScript. It has its own conventions and a small grammar. Before writing GCL by analogy to another language, check [`reference/idioms.md`](reference/idioms.md) — most "obvious" guesses are wrong (no `new`, no ternary, no `switch`, no `import`, `private` ≠ "hidden", `->` ≠ `.`, etc.).

When uncertain about a construct: read `lib/std/*.gcl` for real examples, then run `greycat run` against a minimal `project.gcl`. The runtime is the oracle.

## When to read which file

This file covers the 80% you need across language _and_ tooling. Drill into a reference file when the task touches its area:

**Language:**

- **[reference/syntax.md](reference/syntax.md)** — Complete grammar reference: every statement, every expression form, operator precedence, literals (string substitution, time `'…'`, typed-suffix numbers).
- **[reference/types.md](reference/types.md)** — Type system in depth: nullability, narrowing, generic covariance, casting, inheritance, `is`/`as`.
- **[reference/stdlib.md](reference/stdlib.md)** — Built-in types by category (collections, time/duration/geo, IO, Url, S3, Crypto). Method signatures.
- **[reference/nodes.md](reference/nodes.md)** — The graph-persisted node types: `node`, `nodeTime`, `nodeList`, `nodeIndex`, `nodeGeo`. Reads by key, time, position or point, loops and writes inside them, and `sample` / `info` of every node type.
- **[reference/node-sets.md](reference/node-sets.md)** — The node types holding distinct values: `nodeSet`, `nodeIndexSet`, `nodeTimeSet`, `nodeGeoSet`. Their pairs, reads and loops, an empty set at a time or point, keys past 32 values, and how concurrent tasks merge them.
- **[reference/tensors.md](reference/tensors.md)** — `Tensor` (numeric arrays: shape, elements, fill/append/slice/reshape, sums, complex parts), `TensorDistance` (`l2sq`, `euclidean`, `cosine`, hyperbolic) and `VectorIndex` (approximate nearest-vector search stored in the graph).
- **[reference/annotations.md](reference/annotations.md)** — Every annotation (`@expose`, `@permission`, `@reserved`, `@volatile`, `@format`, `@precision`, `@test`, `@tag`) and every modifier (`private`, `static`, `abstract`, `native`). Doc-comment tags like `@param`.
- **[reference/idioms.md](reference/idioms.md)** — Idiomatic patterns and common pitfalls (no ternary, no `void`, no `::new()`, `function` slot semantics, `private` semantics, generic covariance).

**Tooling / project / runtime:**

- **[reference/project.md](reference/project.md)** — Project model: entrypoint, `@library` / `@include` resolution, `lib/<name>/` layout, FQN, multi-project workspaces.
- **[reference/libraries.md](reference/libraries.md)**: finding a library before hand-rolling one: the libraries worth knowing, searching the registry (`app::kind_packages`), reading a library's skill before and after installing it, branches and versions, tiers and registry tokens.
- **[reference/cli.md](reference/cli.md)** — `greycat` CLI: every command (`run`, `serve`, `dev`, `build`, `test`, `install`, `codegen`, `user`, `backup`, `restore`, …), every option, the `.env` file.
- **[reference/lang.md](reference/lang.md)** — `greycat lint`, `greycat fmt`, `greycat lsp`, `greycat doc`: lint rules, suppression directives, formatter modes and pragmas, API reference. The pre-commit / definition-of-done tooling.
- **[reference/runtime.md](reference/runtime.md)**: what a running server holds, which file below documents each part, and a troubleshooting table.
- **[reference/http.md](reference/http.md)**: HTTPS (`--tls`, Let's Encrypt certificates with `--acme`), HTTP routes, JSON-RPC and path-RPC, authentication tokens, how arguments bind, response shapes and status codes.
- **[reference/tasks.md](reference/tasks.md)**: workers and task classes, background calls with the `task` header, task results (`Task::result`) and folders (`File::workingDir`), `await` jobs and merge conflicts, transactions, the scheduler, task events over SSE.
- **[reference/identity.md](reference/identity.md)**: users, roles, permissions, `@permission`, tokens, a sign-in without a password, grants, group identities, why `--user` must not be used.
- **[reference/files.md](reference/files.md)**: the `/files` API (upload, download, list, delete, ranges, content types), who may open a folder, `on_files_put` / `on_files_get`, `File` and `FileWalker`, `webroot/` and static assets.
- **[reference/storage.md](reference/storage.md)**: the graph store (`gcdata/`), what is persisted, ABI evolution, backups and restore, worlds (branches of the store).
- **[reference/observability.md](reference/observability.md)**: log levels, where log records go, `GREYCAT_METRICS` and the fields of `TaskMetric`, `HostMetric` and `HttpMetric`.
- **[reference/streams.md](reference/streams.md)**: `Stream<T>`, an append-only file of records that concurrent tasks write and a callback drains in batches. Registering, draining with a persisted offset, durability, the built-in `log` and metric streams, and following a stream of another server over HTTP with byte ranges.
- **[reference/workflow.md](reference/workflow.md)** — Operational recipes: bootstrap a project, add an endpoint, add a persisted type, write tests, evolve schemas, generate SDKs, deploy.
- **[reference/webapp.md](reference/webapp.md)** — Bundling a webapp: the one prescribed stack (VitePlus + MPA + Lit shadow-DOM components with `static styles` + Web Awesome `wa-*` components themed by `--wa-*` tokens + `app/theme.css` brand overrides — Web Awesome ships its own agent skills to load alongside this one), `app/` sources bundled into `webroot/` via `greycat dev`, and calling the backend through the headless `@greycat/web/sdk` (`greycat codegen ts`, which owns every type crossing the wire).
- **[reference/webapp-tests.md](reference/webapp-tests.md)** — End-to-end UI testing of a webapp with Playwright: `playwright.config.ts` driving `greycat dev`, authenticate-once via `storageState`, piercing the Lit/Web Awesome shadow DOM, and isolating specs from the persistent `gcdata/` store.

## File anatomy

A `.gcl` module is a flat sequence of declarations and pragmas. No top-level expressions. No imports — visibility is governed by the project graph.

```gcl
@library("std", "1.2.3");          // pragma: depend on std at this version

/// Doc comment for the type.
type Point<T> extends Shape {      // generic, inheriting
    x: T;                          // attribute (always terminated by ;)
    static ORIGIN_X: int = 0;      // only `static` attributes may have an initializer
    private label: String?;        // private attr = read-public, write-private

    fn distance(other: Point<T>): float {
        return sqrt((this.x - other.x) ^ 2 + (this.y - other.y) ^ 2);
    }

    static fn origin(): Point<int> {
        return Point<int> { x: 0, y: 0 };
    }
}

enum Color { red, green, blue }

var threshold: node<float?>;       // module-level var: must be node<T?>, nodeList<T>, nodeIndex<K, V>, nodeSet<V>, nodeIndexSet<K, V>, nodeTime<T>, nodeTimeSet<T>, nodeGeo<T>, nodeGeoSet<T>

@expose
fn ping(): String {
    return "pong";
}
```

## Project anatomy

```
my-project/
├── project.gcl              # @library + @include pragmas — the only file where @include is allowed
├── .env                     # optional GREYCAT_* config picked up at startup
├── bin/                     # `greycat install` populates with the pinned core binary
├── lib/                     # `greycat install` populates from @library pragmas
│   ├── std/                 # the stdlib
│   ├── ssl/                 # comes with std: the OpenSSL bin/greycat loads, its headers, openssl.cmake
│   └── project/native/      # `greycat build --native` writes it: the project compiled to native code
├── src/                     # @include("src"); — your code
├── test/                    # @include("test"); — *_test.gcl stripped by `greycat build`
├── files/                   # served at /files/<user_name>/... — user uploads
├── gcdata/                  # graph storage. DO NOT COMMIT. Back this up.
└── webroot/                 # public static assets, served at /
```

Everything in `bin/`, `lib/`, `gcdata/`, and usually `files/` is gitignored. The source of truth is `project.gcl` + `src/` + (optional) `test/`, plus `webroot/` when its assets are hand-authored - a `webroot/` generated by a frontend bundler is build output and is gitignored instead. See [reference/project.md](reference/project.md), [reference/storage.md](reference/storage.md) (`gcdata/`) and [reference/files.md](reference/files.md) (`files/`, `webroot/`) for the role of each directory.

## CLI in one minute

```sh
greycat install     # download libs + pinned core binary; --bump first rewrites @library pins
greycat serve       # build + run as long-lived HTTP server (port 8080 by default; --tls or --acme for HTTPS)
greycat dev         # serve + spawn a frontend watcher (vp/vite/--with=<cmd>)
greycat run [fn]    # build + run `fn` (default: `main`). One-shot.
greycat call fn a b # call `fn` on a running server as a task, print the answer
greycat repl        # prompt of calls on a running server, answers kept in variables
greycat test        # build + run every @test function
greycat build       # produce project.gcp (strips *_test.gcl)
greycat lint        # static analysis of the .gcl closure (--fix applies auto-fixes)
greycat fmt         # canonical formatting (--mode=check as a CI gate)
greycat lsp         # language server over stdio, for editors
greycat doc         # doc.json API reference: declarations, module docs, pages, checked links
greycat codegen     # generate typed client SDKs (c/ts/python/rust/java)
greycat user list   # admin LMDB-backed user database
greycat backup      # snapshot gcdata/ into ./backup/
greycat restore <archive>
```

Options can be flags (`--name=value`) or env vars (`GREYCAT_NAME=value`). `greycat <command> -h` lists the options that apply, with their currently-resolved values. See [reference/cli.md](reference/cli.md) for the full table.

## Declarations

```gcl
type T {}                         // open user type
private type T {}                 // visible cross-module only via mod::T
abstract type T {}                // cannot be instantiated; methods may lack body
native type T {}                  // runtime-implemented

type Sub extends Base {}          // single inheritance
type G<T, U> {}                   // generics

enum E { a, b(1), "c-with-dash" } // entries optionally carry a value
fn name(p: T): R {}               // function
fn name<T>(p: T): T {}            // generic function
var globalName: T;                // module-level variable (must have type; node-tag only)
```

Each can be prefixed with `///` doc comments and annotations.

### Type bodies

A `type` body contains attributes and methods. There is **no constructor syntax** — instances are built with object-init expressions (see "Construction" below).

```gcl
type User {
    /// Doc on the attribute.
    id: int;
    name: String;
    private password_hash: String;   // read-public; writable only through `this` or in the object literal
    static MAX_NAME_LEN: int = 64;   // static (class-level) attribute — readonly

    fn rename(new_name: String) {
        this.name = new_name;        // `this` is required: a bare `name` does not resolve
    }

    static fn validate_name(name: String): bool {
        return name.size() <= User::MAX_NAME_LEN;
    }

    native fn hash_password();       // body provided by runtime
    abstract fn validate(): bool;    // no body; calling it un-overridden throws
}
```

Every attribute ends with `;`; after a method body `;` is optional. Methods can omit return type (means "returns nothing").

Inside a method, the receiver's attributes and methods are reached through `this` only (`this.name`, `this.rename("x")`). A bare `name` or `rename("x")` is an `unresolved-name` error.

## Types

Everything is typed. Type references appear after `:` and inside generic brackets.

| Category                            | Names                                                                    |
| ----------------------------------- | ------------------------------------------------------------------------ |
| Primitives                          | `bool`, `int` (i64), `float` (f64), `char`, `String`                     |
| Native containers                   | `Array<T>`, `Map<K, V>`, `Tuple<T, U>`, `Buffer`, `Table<T>`, `Tensor`   |
| Native node types (graph-persisted) | `node<T>`, `nodeTime<T>`, `nodeList<T>`, `nodeIndex<K, V>`, `nodeSet<V>`, `nodeIndexSet<K, V>`, `nodeTimeSet<T>`, `nodeGeo<T>`, `nodeGeoSet<T>` |
| Native value types                  | `time`, `duration`, `geo`, `function`, `field`, `type`, `any`, `null`    |
| User-defined                        | Anything declared with `type` / `enum`                                   |

### Nullability

A type without `?` is **non-null**; appending `?` makes it nullable.

```gcl
var a: int = 0;        // ok
var b: int = null;     // ERROR — int is non-null
var c: int? = null;    // ok
var d: String? = "hi"; // ok — non-null value assigns into nullable slot
```

Operations on a nullable value require the lang to see the null possibility eliminated, either by `== null` / `!= null` narrowing or by `!!` (force non-null, throws at runtime if null).

```gcl
fn use(x: String?) {
    if (x != null) {
        println(x.size());        // narrowed to String here
    }
    println(x!!.size());          // force; runtime error if x == null
    println(x?.size());           // optional chaining — propagates null
    println((x ?? "default").size());  // nullish coalescing
}
```

### Construction

GreyCat has **no `new` keyword** and no `::new()` convention. Build with object-init expressions:

```gcl
// Field form (named): works for any user type.
var u = User { id: 1, name: "alice", password_hash: "..." };

// Positional form: only for Array, Map, node, geo.
var arr = Array<int> { 1, 2, 3 };
var g = geo { 49.6, 6.1 };        // (lat, lng)

// Array literal sugar: [..] is sugar for Array<inferred>{..}.
var xs = [1, 2, 3];               // Array<int>

// Tuple sugar: (a, b) is sugar for Tuple<any?, any?>{a, b}.
var pair = (1, "hi");             // Tuple<any?, any?>

// Node literals wrap a payload:
var n = node<User> { User { id: 1, name: "alice", password_hash: "" } };
var f = node { 3.14 };            // node<float>, inferred like an Array
```

`Array<T>::new()` and `Map<K,V>::new()` do **not** exist. Always use the brace form.

## Member access

Three distinct operators — pick by what's on the left:

| Form                                    | Meaning                                                                       | When                                                                                                                             |
| --------------------------------------- | ----------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `obj.field` / `obj.method()`            | Access the **value's own** field or method                                    | Always for user types and value types                                                                                            |
| `n->field`                              | **Deref then access**: resolves the node payload, then `.field` on the result | Only on `node<T>` and `nodeTime<T>`. Other node tags and user types cannot use it.                                               |
| `Type::member` / `Module::Type::member` | **Static / namespaced** access                                                | Static fields, static methods, enum entries, fully-qualified names                                                               |

```gcl
var u: User = expr;
u.name;                  // own field
u.rename("bob");         // own method

var nu: node<User> = expr;
nu.resolve();            // node<T>'s OWN method (the deref method)
nu->name;                // == nu.resolve().name — deref then field
nu->rename("bob");       // == nu.resolve().rename("bob")

User::MAX_NAME_LEN;        // static attr
User::validate_name("a");  // static fn
Color::red;                // enum entry
MathConstants::pi;         // module-qualified static (defined in std/core)
```

`->` is **not optional sugar for `.`** — it errors on any receiver other than `node` / `nodeTime` (on `nodeList`, `nodeIndex`, `nodeSet`, `nodeIndexSet`, `nodeTimeSet`, `nodeGeo` and `nodeGeoSet` it throws at runtime).

### Optional chaining

`?` propagates null along a chain:

```gcl
obj?.field               // null if obj is null, else obj.field
n?->field                // null if n is null, else n->field
arr?[i]                  // null if arr is null, else arr[i]
obj?.field = v           // assigns, nothing if obj is null (v not evaluated)
```

## Statements

```gcl
var x = 1;                        // type inferred from rhs
var x: int = 1;                   // type annotated
var x: int;                       // no init: reads as `null` until assigned, even for a non-null type (not checked)

if (cond) {} else if (cond) {} else {}
while (cond) {}
do {} while (cond);
for (var i = 0; i < n; i = i + 1) {}    // C-style; var declares the iterator

for (k, v in arr) {}                    // iterate Array (k=index), Map (k=key)
for (k, v in map) {}                    // unpack key/value pairs
for (t, v in node[from..to]) {}         // time-window query on nodeTime
for (k, v in idx) {}                    // iterate nodeIndex/nodeList
for (_, v in set) {}                    // iterate nodeSet: k and v both bind the value
for (k, v in multi) {}                  // iterate nodeIndexSet: once per (key, value) pair
for (t, v in events[from..to]) {}       // nodeTimeSet (nodeGeoSet: a box): once per (key, value) pair
for (k, v in c) {}                      // a node cursor: from the entry it stands on, forward
for (i, line in reader) {}              // a Reader: the number of each record from 0, and the record

return;          return expr;
throw error;
break;           continue;        breakpoint;    // breakpoint pauses the worker
try {} catch (e) {}                    // catch ident optional
at (targetTime) {}                          // time-aware-scope binding
```

There is **no ternary (`?:`)**, **no `switch`/`match`**, and **no `void` keyword**. A function with no `: T` return type "returns nothing"; using its call as a value yields `null`.

## Operators

```
Precedence (high to low):
  postfix:  . -> :: () []  ++  --  !!         // member, call, offset, increment
  ^                                           // power (right-associative)
  prefix:   -  !  *  ++  --                   // negation, deref, increment
  as                                          // cast
  * / %
  + -
  ??                                          // nullish coalescing
  is                                          // type test
  < <= > >=
  == !=
  &&
  ||
  =  ?=                                       // assignment statement (?= means "assign if null")
```

Notes:

- `as` binds tighter than arithmetic, so `a as float / b as float` casts each operand.
- `??` binds looser than arithmetic and tighter than comparisons: `x ?? d + v` is `x ?? (d + v)` and `count ?? 0 > 0` is `(count ?? 0) > 0`.
- `^` is right-associative - `2 ^ 3 ^ 2` is `2 ^ 9`.
- These need parentheses and are compile errors without them: `-a ^ b` (write `-(a ^ b)` or `(-a) ^ b`), `-a ?? b` (a prefix result is never null, write `-(a ?? b)`), `!a is T` (write `!(a is T)`), and chained comparisons such as `a < b < c`.
- Assignment is a statement, never an expression: `f(x = 1)` and `a = b = c` do not compile.
- `is T` and `as T` take a **type**, not an expression. `is` narrows on the then-branch.
- `?=` is "assign only if LHS is null".
- `++` / `--` exist in both prefix and postfix forms.
- The unary `*x` is the deref-op (different in context from binary `*`).

## Literals

```gcl
true   false   null   this

42                                  // int
3.14                                // float
1.5e-10                             // float (scientific)
1_000_000                           // int (underscores ignored)
42_time     42time                  // time literal (suffix form)
1.79e+308_f                         // float (typed suffix)
60s     2hour_42ms                  // duration (compound suffix)

'a'                                 // char
'\n'   '\0'   '\\'   'é'            // char escapes, and a UTF-8 char
'2025-05-22T16:47:42Z'              // time literal (ISO 8601 inside '...')

"hello"
"hello ${name}, total = ${count + 1}"   // template substitution
"line1\nline2"                      // escapes
```

## Annotations

Decl-level annotations modify the declaration that follows. Module-level pragmas (`@library`, `@include`, `@permission`, `@role`) appear standalone with a trailing `;`.

```gcl
@expose                             // expose this fn as an HTTP/RPC endpoint
@expose("renamed")                  // expose under a different path
@permission("admin")                // require this permission
@tag("openapi", "mcp")              // include in OpenAPI spec and MCP tool list
@reserved                           // server-only impl; not callable from GCL
fn admin_op() {}

@test                               // marks a test fn; discovered by `greycat test`
fn test_my_thing() {}

@volatile                           // type cannot be persisted to graph storage
type Cache {}

@format(DurationUnit::milliseconds) // JSON and CSV files hold ms instead of µs, a call ignores it
ttl: duration?;
```

Module pragmas (must terminate with `;`; `@include` **must appear in `project.gcl`**, the others may sit in any module):

```gcl
@library("std", "1.2.3");                     // bring std at this version into scope
@include("models");                           // include all .gcl under ./models/
@permission("audit", "read audit logs");      // declare a permission
@role("auditor", "public", "audit");          // declare a role
```

See [reference/annotations.md](reference/annotations.md) for the full list and semantics.

## Modifiers

| Modifier   | On decl                                                                | On attribute                                                        | On method                                               |
| ---------- | ---------------------------------------------------------------------- | ------------------------------------------------------------------- | ------------------------------------------------------- |
| `private`  | Cross-module access requires FQN (`mod::T`). Same-module unrestricted. | Read-public; writable only through `this` or in the object literal. | Not allowed (syntax error).                             |
| `static`   | —                                                                      | Class-level attribute (one shared value).                           | Class-level fn; access via `Type::name()`.              |
| `abstract` | Type cannot be instantiated.                                           | —                                                                   | Method has no body; concrete subtypes must provide one. |
| `native`   | Type/method body is implemented by the runtime.                        | —                                                                   | Body must be absent.                                    |

Modifier order is fixed: `private abstract native type T`, `static private attr: T`.

`private` is **not** "hidden." See [reference/annotations.md](reference/annotations.md) for the full semantics and a worked example.

## Project structure

Every project has a single entrypoint named `project.gcl`. `@include` pragmas **must** appear in this file. `@library`, `@permission` and `@role` are accepted in any module of the closure, but keep them in `project.gcl` too so the dependency set is readable in one place.

```gcl
// project.gcl
@library("std", "1.2.3");           // resolved against <project>/lib/std/ or GreyCat home
@include("src");                    // recursively loads .gcl files under <project>/src/
```

- `@library("name", "version")` resolves to `<project>/lib/<name>/`; the `std` library may also resolve under the GreyCat install's home.
- `@include("relative/dir")` resolves to `<project>/relative/dir/` and recursively loads `.gcl` there.
- The closure is computed transitively (each loaded module's pragmas are followed).
- **Never flat-walk a directory for `.gcl` files** — always start from the entrypoint.

See [reference/project.md](reference/project.md) for cross-module visibility rules and FQN resolution, and [reference/workflow.md](reference/workflow.md) for the bootstrap-to-deploy flow.

## Quick patterns

### HTTP endpoint

```gcl
@expose
fn add(a: int, b: int): int {
    return a + b;
}
```

Reachable at `POST /<module>::add` (path-RPC) and `"<module>::add"` via JSON-RPC. Without `@permission`, requires the `api` permission. See [reference/http.md](reference/http.md) for the request lifecycle.

### Time-series query

```gcl
fn readings(sensor: nodeTime<float>, from: time, to: time) {
    for (t, v in sensor[from..to]) {
        println("${t}: ${v}");
    }
}
```

### Graph-persistent record

```gcl
type Sensor {
    name: String;
    measurements: nodeTime<float>;
}

fn record(s: Sensor, v: float) {
    s.measurements.setAt(time::now(), v);
}
```

### Null-flow + narrowing

```gcl
fn label(u: User?): String {
    if (u == null) {
        return "anonymous";
    }
    return u.name;                  // narrowed: u: User here
}
```

### Scheduled background task

```gcl
fn backup_store() {
    Runtime::backup(); // a delta, or a full once a day by default (see storage.md)
}

@expose
@permission("admin")
fn install_schedule() {
    Scheduler::add(backup_store, FixedPeriodicity { every: 5min }, null);
}
```

## Common pitfalls

The most-bitten gotchas (full list in [reference/idioms.md](reference/idioms.md)):

1. **No ternary.** Write `if (c) { return a; } return b;`, not `c ? a : b`.
2. **No `void` keyword.** Omit the `: T` return-type clause.
3. **No `::new()`.** Always `Type {}` or `Type<G> {}`. Unless an explicit `Type { static fn new(): Type { /*...*/ } }` exists.
4. **`function` parameters are opaque.** Lambdas and static fn references carry their signature in source position (`var f = fn(a: int): int {...}` → `f: fn(int): int`), but once a value flows into a `function`-typed slot the signature is gone and calls through it are runtime-checked. Instance methods (`obj.method`, non-static `Foo::method`) are NOT first-class values; the workaround is a lambda that takes the receiver as a parameter (`fn (r: Foo) { r.method(); }`), since lambdas don't capture enclosing locals or `this`.
5. **Generics are covariant, and writes are checked at runtime.** `Array<Sub>` is assignable to `Array<Base>` and `Array<int>` to `Array<int?>`, never the reverse. The value keeps its own arguments: adding an `Other` or a `null` through the wider type throws.
6. **`->` is reserved for `node` and `nodeTime`.** Only `node<T>` and `nodeTime<T>` support `->`; on `nodeList`, `nodeIndex`, `nodeSet`, `nodeIndexSet`, `nodeTimeSet`, `nodeGeo` and `nodeGeoSet` it throws at runtime. User types cannot opt in — use `.` instead.
7. **`private` ≠ "hidden."** A `private type` is still visible across modules via its fully-qualified name; only bare-name lookup is blocked. A `private attr` is read-public, write-private. Never gate same-module access on `private`.
8. **No imports.** Visibility comes from the project graph (`@library` / `@include`), not from `import`/`use` statements.
9. **`as` is checked at runtime.** `x as T` throws unless `x is T` holds, and `int` <-> `float` converts. A cast to a generic parameter `T` checks against the type `T` is bound to (`any?` where it is not bound), and only a cast to `any?` goes unchecked. A JSON reader builds a raw `Map` for an object read into an `any?` slot, and a raw `Map` is not a `Map<String, any?>`, so cast it `as Map`.
10. **Trailing `;` after `}` is lint-rejected.** A method/function body's closing brace stands alone — `greycat lint` fires `warning[redundant-semicolon]` (auto-fixable) although `greycat build` accepts it.
11. **Don't commit `gcdata/`, `bin/`, or `lib/`.** They are runtime / install state, not source. `gcdata/` is the durable application state — back it up but never check it in.
12. **Default `@expose` to authenticated. `@permission("public")` requires user opt-in.** A bare `@expose` already requires the `api` permission (any authenticated caller). Reaching for `@permission("public")` because "the frontend doesn't have auth wired up yet" hands every anonymous caller on the network the same write access. Only add it when the user explicitly asks for an anonymous endpoint (typical examples: `login`, an unauthenticated health probe). If the answer is "I made it public so the demo would work," remove it and wire login instead. See [reference/idioms.md § HTTP / @expose patterns](reference/idioms.md).
13. **Never hand-edit a version pin you resolved with `curl`.** `greycat install --bump` (bound `patch` by default, `latest` to cross a `major.minor`) rewrites every `@library` pin in `project.gcl` and installs what it wrote, and `--branch=<name>` moves the whole project onto another branch. Query the registry only to *read* a version or to find a library. See [reference/libraries.md](reference/libraries.md).
14. **Never run `greycat serve --user=<name>` / `GREYCAT_USER=<name>`.** That flag makes every request — from anyone, anywhere on the network — execute as that user, with their full permission set. It is **not** a "dev convenience"; it removes auth entirely. If the user explicitly asks for it for a one-off local test, fine; never propose it yourself, never put it in a recipe, never bake it into a `.env`. The correct dev pattern is `Identity::login` from a script or the browser, or `greycat token --user=<name>` to mint a short-lived token and pass it via header as `Authorization: <TOKEN>` (**no `Bearer`**) / cookie. See [reference/identity.md](reference/identity.md).
15. **A container field created on first use breaks under concurrency.** A `Map` or other collection field that starts `null` and is created with `?=` conflicts when two tasks create it at once, and the commit fails with `incompatible fusion`. Create the container together with its node. Before setting `Task::set_merge_strategy(MergeStrategy::fusion_by_key_last_win)`, read [reference/tasks.md](reference/tasks.md#merge-conflicts-on-shared-nodes), since the strategy covers every write the task commits.

## Verifying syntax assumptions

When uncertain whether a construct is valid GreyCat:

1. **Run `greycat lint`** — fastest oracle, catches shape drift the runtime accepts silently (unused locals, unreachable branches, redundant null-checks, `->` on non-deref receivers, …). See [reference/lang.md](reference/lang.md).
2. Search the stdlib (`lib/std/*.gcl`) for real examples of the construct.
3. Run `greycat run` against a minimal `project.gcl` — the runtime is the oracle for valid programs.
   After any non-trivial `.gcl` edit, run `greycat fmt --mode=check` + `greycat lint` as the definition of done — `greycat build` happily produces a `.gcp` from code that still has warnings or formatting drift.
4. If still unsure, ask. Do not assume by analogy to TypeScript / Rust / Kotlin / Java — GreyCat has its own conventions (no `new`, no ternary, `->` vs `.`, `private` semantics).
