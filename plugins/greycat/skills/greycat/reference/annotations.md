# Annotations and modifiers

Every annotation, every modifier, with semantics and where each one is valid.

## Contents

- Module pragmas (`@library`, `@include`, `@permission`, `@role`, `@function_permission`, and `@generic_types` and `@specializations` of a library header)
- Declaration annotations (`@expose`, `@permission`, `@reserved`, `@test`, `@tag`)
- Type-shape annotations (`@volatile`)
- Attribute annotations (`@format`, `@precision`)
- Modifiers (`private`, `static`, `abstract`, `native`)
- `private` semantics in depth — the most-misused modifier

## Syntax

```gcl
@name                    // bare
@name("string")          // single string arg
@name("a", "b", "c")     // multiple string args
@name(123)               // numeric arg
@name(MyEnum::field)     // enum arg (e.g. @format)
```

Annotations precede the declaration they modify. Multiple annotations can stack (one per line is conventional):

```gcl
@expose
@permission("admin")
fn do_admin_things() {}
```

Module pragmas appear at module scope and **must** terminate with `;`:

```gcl
@library("std", "1.2.3");
```

## Module pragmas

### `@library("name", "version")`

Declares a dependency on a library named `name` at version `version`, looked up as [project.md](project.md#libraryname-version) describes.

Valid in any module of the closure; by convention declared in `project.gcl` (the entrypoint) so the dependency set is readable in one place.

```gcl
@library("std", "1.2.3");
@library("mylib", "0.1.0");
```

### `@include("path")`

Recursively loads every `.gcl` file under `<project_dir>/<path>/`. **MUST** appear in `project.gcl` (the entrypoint); anywhere else it is a syntax error.

```gcl
@include("src");
@include("models/user");
```

Include roots must not overlap: reaching the same module twice is a resolution error (module `<name>` is already declared). Loading order does not affect resolution — visibility is whole-graph.

### `@generic_types` and `@specializations`

Written by `greycat build --native --lib=<name>` at the top of the headers of a library, `lib/<name>/native/*.gcl`, and refused in any other module: never write them by hand. See [cli.md](cli.md#native-code).
### `@permission("name", "description")`

Declares a named permission that can be used by `@permission` annotations on functions.

```gcl
@permission("public", "Default permission, attached to anonymous callers");
@permission("admin", "Full administrative access");
@permission("api", "Access to exposed functions");
```

The std library declares these three and `world`, `files:read`, `files:write`, `tasks:read`, `tasks:cancel` (see [identity.md](identity.md#identity-and-permissions)). User code may add custom ones.

### `@role("name", "perm1", "perm2", ...)`

Declares a named role as a set of permissions.

```gcl
@role("public", "public");
@role("admin", "public", "admin", "api");
@role("user", "public", "api");
```

### `@function_permission("mod::fn", "perm1", ...)`

Grants permissions to an existing function, named by its FQN, from module level. Each permission must be declared by an `@permission` pragma.

```gcl
@permission("audit", "read audit logs");
@function_permission("mymod::read_logs", "audit");
```

## Declaration annotations

### `@expose` / `@expose("path")`

Makes a function reachable via HTTP / RPC. Without args, the path is the function's fully-qualified name: `<module>::<fn>` for a free-standing function, or `<module>::<Type>::<fn>` for a method on a type. With a string arg, the function is exposed at that path. A method that is not `static` is called on an instance the call passes as `this`: see [http.md, Calling a method on an instance](http.md#calling-a-method-on-an-instance).

```gcl
@expose
fn list_users(): Array<User> {}
// → POST /<module>::list_users

// A static method's path is its full FQN, so it has three segments:
type Session {
    @expose
    static fn current(): Session {}
}
// reachable at POST /<module>::Session::current
// (stdlib examples: /runtime::Identity::current_id, /openid::Openid::providers)

@expose("api/users")
fn list_users_renamed(): Array<User> {}
// → POST /api/users

@expose("initialize")
fn mcp_initialize(params: McpInitializeParams): McpInitializeResult {}
// stdlib uses this for the MCP protocol
```

A function with `@expose` is reachable from outside the runtime, even if no other code calls it. Without it, a function answers `404` over HTTP to every caller but one whose role holds `admin`, who may call any function: see [http.md, Calling a method on an instance](http.md#calling-a-method-on-an-instance). So `@expose` is what other callers can reach, not a way to keep a function from an admin.

An exposed function cannot be generic, nor can an exposed `static` function name a generic parameter of its type: no
request gives the type, so both are compile errors. Write the type out, as in `fn wrap(x: any?): Array`.

Its arguments bind from the request body or query and its result is written as JSON or GCB. A function that reads the
raw request takes a `runtime::HttpRequest`, and one that sets its own status, headers, content type or text body
returns a `runtime::HttpResponse`: see [http.md](http.md#reading-the-request-writing-the-response).

### `@permission("name")`

Gates the function on the named permission. The caller must hold that permission or the call is rejected, with a 401 when the caller is anonymous and a 403 otherwise. The check applies to calls over HTTP and MCP. A call from GCL code is not checked, so an `@expose`d function that calls an `admin` function (`Identity::create`, `Identity::grant`, ...) with untrusted input must check its own caller.

```gcl
@expose
@permission("admin")
fn restart_workers() {}                  // admins only

@expose
@permission("api")
fn current_user(): Identity {}            // any authenticated api caller

@expose
@permission("public")
fn ping(): String {}                      // anyone, including anonymous
```

Without `@permission`, an `@expose` function defaults to requiring `api` (authenticated callers). A caller holding `admin` passes every `@permission` over HTTP.

### `@reserved`

Marks a stdlib function the server answers from its HTTP thread, **without taking a task slot**, even for a call with a `task` header (the answer then carries the response header `task: none`). Some of them also have a native the VM runs when GCL code calls them (`Task::running`, `Task::cancel`, `Task::is_running`). The others raise a runtime error there. Typically paired with `@expose` + `native` on stdlib introspection / admin endpoints. Only the stdlib may use it: in any other code it is a compile error, since the server answers `500` for a `@reserved` function it has no handler for.

```gcl
@expose
@reserved
@permission("admin")
native fn cancel(task_id: int): bool;   // body lives in the server binary
```

Deprecated — prefer non-reserved alternatives where they exist.

### `@tag("name", ...)`

Attaches one or more named tags to an `@expose`d function. Tags drive runtime discovery for protocols layered on top of `@expose`:

```gcl
@expose
@tag("openapi")              // keeps the function in the spec even under --openapi=false
fn list_users(): Array<User> {}

@expose
@tag("mcp", "openapi")       // also expose as an MCP tool
fn echo(msg: String): String {
    return msg;
}
```

Recognized tag names:

| Tag       | Behavior                                                                                       |
| --------- | ---------------------------------------------------------------------------------------------- |
| `openapi` | Function appears in the OpenAPI v3 document returned by `OpenApi::v3()` even when `GREYCAT_OPENAPI=false`. Redundant under the default `GREYCAT_OPENAPI=true`, where every `@expose`d function is already in the document. |
| `mcp`     | Function appears in MCP `tools/list` and is callable via MCP `tools/call`.                     |

Tags are additive — stacking `@tag("mcp", "openapi")` is equivalent to `@tag("mcp")` + `@tag("openapi")`. Unknown tag names parse fine and are exposed reflectively, but have no built-in semantics.

`@tag` has no effect on functions without `@expose`: a function that is not exposed is in neither the OpenAPI document nor the MCP tools, whatever its tags.

### `@test`

Marks the function as a test. `greycat test` discovers `@test` functions, runs them, and reports pass / fail counts. Tests typically use the `Assert::*` helpers from stdlib.

```gcl
@test
fn test_double() {
    Assert::equals(double(2), 4);
}

fn double(x: int): int { return x * 2; }
```

**Convention: keep tests in `*_test.gcl` files.** `greycat build` (which produces the production `.gcp` package) strips every module whose filename ends in `_test.gcl`, so tests do not ship to production. A common project layout is:

```gcl
// project.gcl
@library("std", "1.2.3");
@include("src");
@include("test");                 // contains *_test.gcl files
```

Files outside `_test.gcl` are packaged normally.

#### `setup()` / `teardown()` lifecycle

A module may declare module-level `fn setup()` and `fn teardown()`. `greycat test` runs `setup()` once before the module's tests, then each `@test` in source-definition order, then `teardown()` once at the end. Each of them is a task, as an RPC call is, on a store of the module's own (see [cli.md § greycat test](cli.md#greycat-test-name)). **Tests share module state**: a write commits when its function returns, so what `setup()` writes to module-level node variables is read by every later test of the module, and what a test writes by the next ones.

```gcl
private var counter: node<int?>;

fn setup() {
    counter.set(100);
}

fn teardown() {
    println("final: ${counter.resolve()}");
}

@test
fn test_a() {
    Assert::equals(counter.resolve(), 100);
    counter.set(101);
}

@test
fn test_b() {
    Assert::equals(counter.resolve(), 101); // sees test_a's write
}
```

The store of the module, what a failed test leaves of it, and how a test passes or fails are in [cli.md](cli.md#greycat-test-name); a test that calls `await` or `spawn` is in [tasks.md](tasks.md#workers-tasks-and-jobs).

`greycat test` reports the lifecycle hooks alongside the tests (each appears in the output with `ok (Nus)`), so the count of "tests success" includes setup/teardown invocations.

Run a single test by name: `greycat test test_a`. Module qualification (e.g. `mymod::test_a`) also works.

## Type-shape annotations

These annotations modify how the type behaves in the language semantics.

### `@volatile`

Declares that instances of this type are **transient** — they cannot be stored in the graph. Mostly used for runtime / introspection types whose values represent live worker state.

```gcl
@volatile
type Log {
    level: LogLevel;
    time: time;
    /* ... */
}
```

A `@volatile` value cannot be stored anywhere in the graph: as a value of `node<T>`, `nodeList`, `nodeTime`, `nodeGeo` or `nodeIndex`, as a key of `nodeIndex` or of a stored `Map`, nor at any depth of a stored value (an attribute, an `Array` element, a `Map` entry, a `Table` cell). The write throws `volatile object can't be attached to any node` and leaves the node or object as it was, so a type holding a volatile value, such as a `Log?` attribute, cannot be stored while that attribute is set.

## Attribute annotations

### `@format(unit)`

How a `time` or a `duration` attribute is written to a JSON or CSV file or text, and read back: `JsonWriter`, `JsonReader`, `Json::to_string`, `Json<T>::parse`, `CsvWriter`, `CsvReader`, streams, and the JSON bodies the HTTP client sends.

**A call ignores it**, in its arguments and in its answer, so a client never depends on the `@format` of a field: see [http.md](http.md#time-and-duration-in-a-call). GCB ignores it too, and carries exact microseconds.

| `@format` | `time` | `duration` |
| --- | --- | --- |
| none | ISO 8601 text, `"2026-12-11T15:24:26.820887Z"` | number of microseconds |
| `@format(DurationUnit::seconds)`, or any other unit | number of seconds since 1970 | number of seconds |
| `@format("%d/%m/%Y")` | text in that strftime pattern | compile error |

```gcl
@volatile
type Config {
    created: time;                            // "2026-12-11T15:24:26Z"
    @format(DurationUnit::seconds)
    expires: time;                            // 1797089066
    @format("%d/%m/%Y")
    day: time;                                // "11/12/2026"
    @format(DurationUnit::milliseconds)
    ttl: duration;                            // 1500
}
```

A number keeps whole units only: with `DurationUnit::seconds`, `1.9s` is written `1`. Pick a smaller unit when the rest matters.

A pattern takes the time zone it is written in as a second argument:

```gcl
type Row {
    @format("%d/%m/%y %H:%M", TimeZone::"Europe/Paris") t: time;
}
```

On the way in, a number is in the unit of the field, and a `time` field without a pattern also reads an ISO 8601 text. Without a unit, JSON and CSV read an integer in epoch **microseconds** as everywhere else. `JsonReader.time_unit` and `CsvFormat.time_unit` change the unit of a whole file ([stdlib.md](stdlib.md#reading-epoch-timestamps)), and a unit named by `@format` wins over them.

### `@precision(step)`

Stores a `float` attribute truncated toward zero to a fixed decimal step. `step` is a float literal power of ten from `1.0` down to `0.0000000001`. A value already on the step is stored as written, and reads back equal after any number of writes and reloads.

```gcl
type Reading {
    @precision(0.01) value: float;   // Reading { value: 1.239 }.value == 1.23, { value: -1.239 } == -1.23, { value: 0.29 } == 0.29
}
```

The value times the inverse of the step must fit a signed 64-bit integer; a larger, infinite or NaN value is a runtime error on assignment, `<module>::Reading.value cannot store NaN at @precision(0.01)`, and the attribute keeps its value. Check a computed value before assigning it: `isNaN(v - v)` is true for NaN and both infinities. `null` assigns into a nullable `@precision` attribute as into any other. Changing the step of an existing attribute versions its type: objects already stored keep reading with the step they were written with, new writes use the new one.

## Modifiers

Modifiers precede the declaration keyword (or, for attributes, the attribute name). Their order is fixed: `private abstract native type T`, `static private attr: T`; any other order is a syntax error.

| Modifier   | On `type`                                                        | On `fn` / method                                                         | On attribute                   |
| ---------- | ---------------------------------------------------------------- | ------------------------------------------------------------------------ | ------------------------------ |
| `private`  | Visible cross-module only via FQN                                | Top-level fn: callable cross-module only via FQN. Not allowed on methods | Read-public, write-private     |
| `static`   | —                                                                | Class-level (no `this`); accessed via `Type::name`. Methods only         | Class-level (one shared value) |
| `abstract` | Cannot be instantiated; subtypes must implement abstract methods | Methods only. No body; subtypes must provide one. Not with `static`      | —                              |
| `native`   | Runtime-implemented; no body                                     | No body                                                                  | —                              |

### `private` — full semantics

This is the single most-misunderstood modifier. **It is NOT "hidden."**

#### `private` on a declaration

`private type Foo {}`, `private fn bar() {}`, `private enum Baz {}`, `private var globalThing: T;`

- **Cross-module:** bare-name lookup is blocked. You must use the fully-qualified name: `module::Foo`, `module::bar`.
- **Same-module:** identical to a public decl. No restriction whatsoever.

```gcl
// in module: mymod.gcl
private type Internal {}
fn build(): Internal { return Internal {}; }   // OK — same module

// in another module:
var x: Internal = ...;         // ERROR — bare name doesn't resolve
var x: mymod::Internal = ...;  // OK — FQN works
```

#### `private` on an attribute

`type Foo { private attr: int;}`

- **Reading:** unrestricted. Anyone, anywhere, can do `foo.attr`.
- **Writing:** allowed in the object literal and through `this` in the type's own methods. Any other write throws at runtime.
  - `Foo { attr: 1 }` — OK.
  - `this.attr = 2;` inside a method of `Foo` - OK.
  - `foo.attr = 2;` where `foo` is another instance, or from a top-level fn, `static fn` or lambda - ERROR (regardless of which module).

```gcl
type User {
    name: String;
    private password_hash: String;
}

var u = User { name: "alice", password_hash: "$2a$..." };   // OK
println(u.password_hash);                                   // OK — read is public
u.password_hash = "new_hash";                               // ERROR: not written through `this`
```

#### What `private` is NOT

- It is **not** "Java private" (same-class only).
- It is **not** "Rust pub(crate)" (since same-module access is unrestricted).
- It is **not** a way to hide member-shape from same-module callers.
- It is **not** a way to gate inherited members.

### `static`

Class-level. A `static` attribute is a single shared value across all instances and is **readonly** — assignment is rejected. Its initializer is a scalar literal (number, string, char, time, duration, `geo{lat, lng}`, `true`, `false`, `null`) or an enum entry. Any other expression is a compile error. A `static fn` has no `this` and is called via `Type::name(args)`:

```gcl
type MathLimits {
    static max_iterations: int = 10000;        // readonly: cannot be reassigned
    static fn check(n: int): bool {
        return n < MathLimits::max_iterations; // OK: read
    }
}

println(MathLimits::max_iterations);           // OK: read
MathLimits::max_iterations = 5000;             // ERROR: static attributes are readonly

if (MathLimits::check(42)) { /* ... */ }
```

Static methods cannot access instance attributes (no `this`).

### `abstract`

A type marked `abstract` cannot be instantiated directly. An `abstract fn foo();` method has no body; concrete subtypes are required to provide one. Calling it when no subtype overrides it throws `foo is abstract`.

```gcl
abstract type Shape {
    name: String;
    abstract fn area(): float;
    fn render() { println(this.name); }   // can have concrete methods too
}

type Circle extends Shape {
    radius: float;
    fn area(): float { return 3.14159 * this.radius ^ 2; }
}

// Shape { ... }   // ERROR — cannot instantiate abstract type
// Circle { ... }   // OK
```

Abstract types are how GreyCat models "interface-like" contracts. There is no separate `interface` keyword.

### `native`

The body is implemented by the runtime (in C). `native` type/functions are reserved to library authors.

```gcl
native type String {
    native fn size(): int;
    native fn lowercase(): String;
}
```

A `native fn` has no body in `.gcl`.

## Annotation ordering convention

```gcl
/// Doc comment first.
@expose
@permission("admin")
modifiers fn name(...)
```

- `///` doc comments come first.
- Annotations follow, one per line (idiomatic; same-line stacking parses fine but is less readable).
- Modifiers come last before the declaration keyword.

The formatter normalizes this order.

## Lint visibility

Several lint rules are tied to annotations:

- `@permission("name")` without a corresponding `@permission(...)` module pragma declaring that name is a compile error (`permission not defined`).

Run `greycat lint --list-rules` to see the current set.
