# Working with a GreyCat project

Reach for this file when the task is operational: starting a fresh project, evolving an existing one, adding an endpoint, running tests, shipping a build. The other reference files (`syntax.md`, `types.md`, `stdlib.md`, `cli.md`, `runtime.md` and the topics it routes to) cover the _what_; this one is the _how_.

## Contents

- Bootstrapping a new project
- The edit / install / run loop
- Definition of done (lint + fmt + build + test)
- Adding an HTTP endpoint
- Adding a graph-persistent type
- Writing and running tests
- Schema / type evolution
- Generating SDKs for external clients
- Deploying
- Common project chores

## Bootstrapping a new project

Install the toolchain once per machine. It lands in `~/.greycat`, and the script puts `~/.greycat/bin` on the `PATH` of new shells:

```sh
curl -fsSL https://registry.greycat.io/install.sh | bash -s dev    # Linux, macOS
```

```powershell
& ([scriptblock]::Create((irm https://registry.greycat.io/install.ps1))) -Branch dev    # Windows
```

The argument is a branch (`stable` when omitted) or an exact version such as `9.0.485-dev`. An agent on a machine with no GreyCat yet can start from `https://registry.greycat.io/SKILL.md`, which walks these steps and hands over to the skill installed with `std`. A machine that already has a GreyCat of another major needs [cli.md, Two majors on one machine](cli.md#two-majors-on-one-machine).

`greycat new my-app` scaffolds a project pinned to the newest `std` on the branch of the installed binary (see [cli.md](cli.md#greycat-new-name)). By hand, a minimum viable project is three files: a `project.gcl`, one source file, and a `.env` (optional). Take the version from `greycat new` or from [libraries.md](libraries.md#reading-a-version-without-touching-the-project):

```sh
mkdir my-app && cd my-app
```

```gcl
// project.gcl
@library("std", "9.0.485-dev");
@include("src");

fn main() {
    println("hello, greycat");
}
```

```gcl
// src/api.gcl
@expose
fn ping(): String {
    return "pong";
}
```

No `@permission` clause — `ping` requires the default `api` permission (any authenticated caller). Don't reach for `@permission("public")` to dodge auth during bootstrap; the boot URL printed by `serve` carries a `root` token, which is enough to exercise the endpoint.

First-time install + serve:

```sh
greycat install                 # downloads lib/std/ and bin/greycat
./bin/greycat serve             # or: greycat serve  (system binary auto-redirects to bin/)
```

The serve command prints the boot URL with the `root` user's token. Open it, then call `ping` with the token attached:

```sh
NAME="user_name" # eg. alice, root, etc.
VALIDITY="duration" # eg. 3day, 2hour, etc.
TOKEN=$(greycat token --user=$NAME --validity=$VALIDITY)
curl -X POST -H "Authorization: $TOKEN" "http://localhost:8080/api::ping"
```

For a frontend-bundled project, swap `serve` for `dev` to also spawn the VitePlus watcher. See [webapp.md](webapp.md) for the one prescribed stack (VitePlus + MPA + Lit + Web Awesome `wa-*` components), with `app/` sources bundled into `webroot/`.

## The edit / install / run loop

1. **Edit `.gcl`** under `src/` (or wherever your `@include` covers).
2. **`greycat lint`** — fastest signal. Catches `unused-local`, `possibly-null`, `arrow-on-non-deref`, `unreachable`, and dozens of other shape issues the runtime accepts silently. See [lang.md](lang.md).
3. **`greycat fmt`** — canonical formatting. The formatter is opinionated; per-module `@fmt_*` pragmas tune only line width, indent and the final newline (see [lang.md](lang.md)).
4. **Restart the server.** GreyCat does not currently hot-reload schema changes — `serve` rebuilds the project at startup. Save → `Ctrl+C` → `serve` again.
5. **`greycat install`** only when `project.gcl`'s `@library` pragmas change. Library cache lives in `lib/installed`. To move onto newer releases, `greycat install --bump` rewrites the pins for you - see [cli.md, `greycat install`](cli.md#greycat-install).
6. **`greycat codegen`** if external SDKs need to pick up new endpoint signatures.

For one-off scripts (data import, migration), use `greycat run [function]` — no server, just executes and exits.

## Definition of done

Before declaring a `.gcl` change finished (and before committing), run this gate:

```sh
greycat fmt --mode=check       # exit non-zero on formatting drift
greycat lint                   # exit non-zero on any diagnostic
greycat build                  # produce project.gcp
greycat test                   # run @test functions
```

`greycat build` is **not** a substitute for `greycat lint` — the runtime accepts code with unused locals, redundant null-checks, and other shape drift. Apply auto-fixes with `greycat fmt` (default `--mode=write`) and `greycat lint --fix`. See [lang.md](lang.md) for the rule list and suppression directives.

## Adding an HTTP endpoint

```gcl
// src/api.gcl
@volatile
type EchoRequest { msg: String; }

@volatile
type EchoResponse { echoed: String; at: time; }

/// Echoes the incoming message back, with a timestamp.
/// @param req The echo request
@expose
@tag("openapi", "mcp")
fn echo(req: EchoRequest): EchoResponse {
    return EchoResponse {
        echoed: req.msg,
        at: time::now(),
    };
}
```

Notes:

- `@expose` makes it reachable at `POST /<module>::echo` (here `/api::echo`) and via JSON-RPC method `"api.echo"`.
- Without `@permission`, the function requires the `api` permission (any authenticated caller) — that is the right default. Add `@permission("admin")` (or a custom permission declared in `project.gcl`) to narrow it further. **Do not** add `@permission("public")` unless the user explicitly asked for an anonymous-access endpoint; making a write-capable endpoint public exposes it to every caller on the network.
- `@tag("mcp")` exposes it as an MCP tool. `@tag("openapi")` pins it into the spec returned by `OpenApi::v3` — only needed under `--openapi=false`, since by default every `@expose`d function is in the spec.
- `/// @param <name> <description>` doc-comment lines surface in the generated OpenAPI / MCP schemas.
- Request/response types are **views shaped for the caller**, not graph records: give them `@volatile` so persisting one is a runtime error. Clients get them from `greycat codegen` and should never restate them by hand — see [webapp.md](webapp.md) "The backend owns the types".

## Adding a graph-persistent type

Persistent state is modeled with node-tag attributes. Plain types are also persisted as long as they are not `@volatile`.

```gcl
// src/models/sensor.gcl
type Sensor {
    name: String;
    measurements: nodeTime<float>;       // persistent time-series
}

// src/services/recording.gcl
fn record(s: Sensor, v: float) {
    s.measurements.setAt(time::now(), v);
}

fn window_avg(s: Sensor, from: time, to: time): float {
    var sum = 0.0;
    var n = 0;
    for (t, v in s.measurements[from..to]) {
        sum = sum + v;
        n = n + 1;
    }
    if (n == 0) { return 0.0; }
    return sum / n;
}
```

To make the sensor reachable from the graph root, declare a **module-level node variable** (these are the only kinds of module-level `var` allowed):

```gcl
// src/models/sensors.gcl
var sensors: nodeIndex<String, Sensor>;     // global, persisted, lazily created
```

`sensors` exists across restarts. First access creates it; subsequent calls read it back from `gcdata/`.

See [types.md](types.md) for nullability rules and [nodes.md](nodes.md) and [node-sets.md](node-sets.md) for the full node-tag API.

## Writing and running tests

```gcl
// test/api_test.gcl
@test
fn test_echo() {
    var resp = echo(EchoRequest { msg: "hi" });
    Assert::equals(resp.echoed, "hi");
}
```

Pin tests to a separate directory and include it from `project.gcl`:

```gcl
@library("std", "8.0.0");
@include("src");
@include("test");
```

```sh
greycat test                    # run every @test function
greycat test api_test           # run the tests of one module
greycat test api_test::test_echo  # run a single test
```

`greycat build` strips every `*_test.gcl` module from the production `.gcp` automatically.

### Creating users

`greycat user` and `greycat token` work on the project's store whether or not a server is running on it, and
create the store on a brand-new project (see [cli.md](cli.md) "Store commands"). So a login user is a few
commands, no setup wrapper needed:

```sh
greycat user add alice user                              # user "alice", role "user"
greycat run runtime::Identity::set_password alice s3cret # no server running
greycat call runtime::Identity::set_password alice s3cret  # a server running
greycat token --user=alice                               # mint their token
```

The role must already exist - `user` and `admin` are built in; declare custom ones with `@role` in
`project.gcl`. `greycat run` and `greycat call` bind the arguments after the function to its parameters (see
[cli.md](cli.md)), so any `runtime::Identity` function is one command away.

For several users at once, wrap the calls in a function and run that:

```gcl
@expose
@permission("admin")
fn setup_users() {
    Identity::create("alice", "user");
    Identity::set_password("alice", "...");
}
```

```sh
greycat run setup_users
```

Keep `@permission("admin")` on such a function. `Identity::create` is not permission-checked when GCL calls it, so without it any signed-in user could run it over HTTP. On an existing name, `create` sets the role and keeps the password.

The test harness in `test/server/` of this repo is a working reference.

### Letting visitors sign up

A sign-up form is called by an anonymous visitor, and `set_password` refuses that caller, also from GCL. `Identity::create_with_password` creates the identity with its password in one call and never touches an existing one, so a `@permission("public")` endpoint can forward the form to it:

```gcl
@expose
@permission("public")
fn signup(name: String, password: String): int {
    return Identity::create_with_password(name, "user", password).id;
}
```

The new identity signs in at once. A taken name, an empty password and an unknown role throw. Pick the role in the function and never take it from the caller.

## Schema / type evolution

The runtime stores an ABI snapshot in `gcdata/abi` next to the program. On rebuild, the compiler diffs the new program against the snapshot and migrates compatible changes:

| Change                                                           | Migrates automatically?                                                                                                                                                                                           |
| ---------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Add a nullable attribute                                         | Yes — existing instances read it as `null`.                                                                                                                                                                       |
| Add a non-null attribute with a default                          | Yes — existing instances get the default.                                                                                                                                                                         |
| Add a non-null attribute without default                         | No — load fails. Provide a default or write a migration.                                                                                                                                                          |
| Remove an attribute                                              | Yes — value is dropped on next save.                                                                                                                                                                              |
| Rename an attribute                                              | No — looks like remove + add.                                                                                                                                                                                     |
| Change an attribute's type to a wider one (e.g. `int` → `int?`)  | Yes.                                                                                                                                                                                                              |
| Change an attribute's type to a narrower one                     | No — load fails, except on a stored `null` (see below).                                                                                                                                                           |
| Change a node attribute's type argument (`node<A>` to `node<B>`) | Kept when the new argument is the old one, a supertype of it or `any`. Otherwise dropped: a nullable attribute reads `null`, a non-nullable one fails the load, a module variable starts over with an empty node. |
| Add/remove an enum entry                                         | Add: yes. Remove: only if no instance references it.                                                                                                                                                              |
| Rename a type                                                    | No — looks like a new type.                                                                                                                                                                                       |

Making a nullable attribute non-null (`T?` to `T`) loads, but a stored `null` stays as it is. Reading the attribute answers `null` in spite of its type, and calling a method on it throws (`type null has no function named get`). Fill the stored nulls once, before the non-null version serves requests, with a `greycat run` task. Run it while the attribute is still nullable, or after the change by reading the attribute through an `any?` local. A direct `== null` test on the non-null attribute does see the stored `null` at runtime, but `greycat lint` reports it as `decidable-condition` (always false) and its branch as unreachable.

When the runtime cannot migrate, it refuses to load and prints the offending shape diff. Either undo the source change, write a migration in `greycat run` mode (read the old graph, transform, save), or restore from backup.

## Generating SDKs

Run `greycat codegen` from the project root. The generator auto-detects the target from project sentinel files:

```sh
greycat codegen                # auto-detect (CMakeLists.txt, Cargo.toml, package.json, ...)
greycat codegen ts             # explicit target
```

Each codegen run reads the current `project.gcl` and emits typed clients for every public type and `@expose`d function, plus client-side proxies for the chosen language. Re-run after every API change.

## Deploying

A production GreyCat deployment is **one binary, one `gcdata/`, one `webroot/`, one `files/`.** No external services. Suggested checklist:

- [ ] `greycat fmt --mode=check` and `greycat lint` both exit `0` on the deploy commit. See [lang.md](lang.md).
- [ ] Build and ship the program with the whole `bin/`, `lib/` and `webroot/` (see [project.md](project.md#practical-layout)).
  - Interpreted: `greycat build` writes a `project.gcp`. Ship it or the sources (`project.gcl`, `src/`): a directory holding a `project.gcl` runs from it. With the sources, the deploy host may instead run `greycat install` once for `bin/` and `lib/`.
  - Native, for a GCL-heavy workload on macOS (arm64) or Linux (arm64, x64): `greycat build --native`, on the servers' OS and architecture with the greycat they run, compiles the functions into `lib/project/native/` and writes a `project.gcp` holding none of the project's bytecode. Ship that `project.gcp` without `project.gcl` or `src/`: it does not start without `lib/project/native/project.<ext>`. See [cli.md § Native code](cli.md#native-code).
- [ ] If `webroot/` is bundler output and therefore gitignored, build it on the deploy host or ship it as a
      separate artifact - it is not in the source tree. See [webapp.md](webapp.md).
- [ ] Provision a writable `gcdata/` (this is the durable state).
- [ ] Provision a writable `files/` if the app accepts uploads.
- [ ] Serve HTTPS from greycat itself: `GREYCAT_ACME=<domains>` on port 443 for a Let's Encrypt certificate, or
      `GREYCAT_TLS=true` with your own in `gcdata/security/tls/`. See [http.md](http.md#https), and
      [Port 443](http.md#port-443) for the systemd unit.
- [ ] Configure with `.env` (or systemd `Environment=`): `GREYCAT_PORT`, `GREYCAT_LOG`, `GREYCAT_CACHE`, `GREYCAT_STORE`, `GREYCAT_BACKUP_PATH`, `GREYCAT_TZ`.
- [ ] Schedule backups: either external (snapshot the `gcdata/` directory), or in-process via a scheduled `Runtime::backup()` (see [storage.md](storage.md#backups)).
- [ ] Run with `GREYCAT_METRICS=host,task` and chart the `HostMetric` and `TaskMetric` records of the `host_metrics` and `task_metrics` streams if the workload is heavy on memory or storage (see observability.md § Metrics stream).
- [ ] Add `http` to `GREYCAT_METRICS` to get one `HttpMetric` record per request (path, status, latency, bytes) when the traffic itself needs watching, for example `/files` downloads (see observability.md § HTTP request records).

## Common project chores

| Task                             | How                                                                                                           |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| Move every pin to the newest patch | `greycat install --bump` (add `--dry-run` to preview).                                                       |
| Move the project onto another branch | `greycat install --bump --branch=stable` (or `dev`). May move versions backwards - stable trails dev.     |
| Cross a major.minor              | `greycat install --bump=latest`. The default `patch` bound stays inside the declared `major.minor`.           |
| Pin one exact version            | Edit `@library("std", "X.Y.Z-branch")` in `project.gcl`, then `greycat install`.                              |
| Add a third-party library        | Add `@library("name", "version");` then `greycat install`. With a placeholder version, `--bump=latest`.       |
| Drop a library                   | Remove its `@library` pragma, then `greycat install --prune`.                                                 |
| Roll back to a known graph state | `greycat restore <archive>`. Stop the server first.                                                           |
| Inspect a `.gcb` file from disk  | `greycat print path/to/file.gcb` (use `--format=json` for JSON).                                              |
| Inspect the compiled bytecode    | `greycat bytecode`.                                                                                           |
| Reset everything                 | `rm -rf gcdata/ bin/ lib/` then `greycat install` + `greycat serve`. **Data loss.**                           |
| Add a new user                   | `greycat user add alice admin` then `greycat token --user=alice`. See "Creating users".                       |
| See what's running               | `Task::running()`, from GCL or as `POST /runtime::Task::running`: each task, its jobs and the worker of each. |
| Cancel a stuck task              | `Task::cancel(task_id)`.                                                                                      |
| Run a one-shot migration script  | Write a function, then `greycat run my_migration_fn`.                                                         |
