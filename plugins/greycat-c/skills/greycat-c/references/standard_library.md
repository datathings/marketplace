# GreyCat Standard Library (std)

## Overview

The GreyCat Standard Library provides essential data structures, I/O operations, runtime features, and utilities for GCL applications. Documentation tracks GreyCat SDK **9.0** (see [SKILL.md](../SKILL.md) for the change summary; `.gcl` signatures re-verified at upstream `a01c7a47a`). **Breaking in 9.0:** `ErrorCode`, `License` / `LicenseType`, `RuntimeInfo.license`, `IdentityGrantType`, `Identity.grants` and `Task::header` / `headers` / `uri` / `body` were removed; `@raw` is gone (an `@expose`d function takes `runtime::HttpRequest` / returns `runtime::HttpResponse` instead); `nodeList` is positional (`set` removed); grants are per-permission (`Identity::grant(name, target, permission)`); `Tensor.scale(value, inPlace: bool)`. **New:** `nodeSet<V>`, `nodeIndexSet<K, V>`, `nodeTimeSet<T>`, `nodeGeoSet<T>`, `Identity::sign_in(id, ttl)`, `Task::result(task_id)` + `Job` results kept on disk, `Task.worker_id` / `Task.jobs`, `Identity` tokens (`tokens` / `revoke_token(s)`, labels), `Runtime::program()`, `Tensor.mean/min/max`, `GeoBox.crosses_antimeridian/lobes`, permissions `files:read` / `files:write` / `tasks:read` / `tasks:cancel`. (8.4 moved S3/XML out of std into the `s3` / `xml` libraries — see [XML and S3 moved out of std](#xml-and-s3-moved-out-of-std).) The library is organized into four modules:

- **core** - Fundamental types and data structures (primitives, time/date, nodes, tensors, geo, error handling, math)
- **runtime** - Scheduled/recurring tasks (Scheduler + periodicities), background job processing (Task/Job/await), application logging, identity/authentication, system-information queries, raw HTTP request/response (`runtime::HttpRequest` / `runtime::HttpResponse`), OpenAPI export, MCP server endpoints
- **io** - File I/O & discovery, data serialization (Gcb/Json/Csv/Text), URL parsing, email/SMTP notifications, append-only batched write streams (`Stream<T>`)
- **util** - Data structures (Queue/Stack/SlidingWindow/TimeWindow), statistical analysis, data binning (quantizers), testing (Assert), monitoring (ProgressTracker), cryptography, UUID

> Signatures below are copied verbatim from the `.gcl` source. `native` means the implementation is provided by the runtime. `@expose` marks a function reachable over the API; `@permission("...")` is the required permission. `private` members are omitted.

## Table of Contents

### Modules
- [std::core - Core Types](#core-module-stdcore)
  - [Numbers & Strings](#numbers--strings) - int, float, String, Buffer, Chars
  - [Time & Duration](#time--duration) - time, duration, Date
  - [Containers](#containers) - Array, Map, Tuple, Table
  - [Nodes](#nodes) - node, nodeTime, nodeTimeSet, nodeList, nodeIndex, nodeGeo, nodeGeoSet, nodeSet, nodeIndexSet, VectorIndex
  - [Tensors](#tensors) - Tensor, TensorType, TensorDistance
  - [Geospatial Types](#geospatial-types) - geo, GeoCircle, GeoPoly, GeoBox
  - [Reflection](#reflection) - type, field
  - [Errors](#errors) - Error, ErrorFrame
  - [Math & Free Functions](#math--free-functions)
  - [Enumerations](#core-enumerations)

- [std::runtime - Runtime Features](#runtime-module-stdruntime)
  - [Scheduler & Periodicities](#scheduler--periodicities)
  - [Task & Job Management](#task--job-management)
  - [Logging](#logging) - log levels, Log, TaskMetric/HostMetric/HttpMetric streams
  - [System Information](#system-information)
  - [Current HTTP Request](#current-http-request) - runtime::HttpRequest / HttpResponse (9.0)
  - [Worlds](#worlds) - World, WorldMode, WorldInfo, WorldChangesReader, NodeReader (new)
  - [Identity & Security](#identity--security) - Identity, IdentityGrant, IdentityToken
  - [OpenAPI Integration](#openapi-integration)
  - [Model Context Protocol (MCP)](#model-context-protocol-mcp)

- [std::io - Input/Output](#io-module-stdio)
  - [Readers & Writers](#readers--writers) - Writer, Reader, GcbWriter/Reader, GcxWriter/Reader (new), TextWriter/Reader, BinReader
  - [JSON I/O](#json-io) - JsonWriter, JsonReader, Json
  - [XML and S3 moved out of std](#xml-and-s3-moved-out-of-std)
  - [CSV I/O](#csv-io) - CsvWriter, CsvReader, CsvFormat, Csv analysis
  - [File System](#file-system) - File, FileWalker
  - [HTTP Client](#http-client) - Url (`Http<T>` moved to the `http` library)
  - [Email](#email) - Email, Smtp
  - [Stream](#stream) - Stream<T>, StreamOptions, StreamFormat (new in 8.4)

- [std::util - Utilities](#util-module-stdutil)
  - [Collections](#collections) - Queue, Stack, SlidingWindow, TimeWindow
  - [Statistics](#statistics) - Gaussian, Histogram, HistogramStats, GaussianProfile
  - [Quantizers](#quantizers) - Quantizer, Linear, Log, Custom, Multi
  - [Utilities](#utilities) - Random, Assert, ProgressTracker, Crypto, Uuid

### Additional Sections
- [Usage Guidelines](#usage-guidelines)
- [Best Practices](#best-practices)
- [Common Patterns](#common-patterns)

---

## Core Module (std::core)

### Numbers & Strings

#### int / float
`int` is signed 64-bit; `float` is IEEE 754 64-bit.
```gcl
// int::min, int::max, float::min, float::max
var s = int::to_string(1234567, '_');                 // "1_234_567"
var f = float::to_string(3.14159, '.', null, 2, false);
```

#### String
Immutable UTF-8 string with rich query/transform/similarity methods.
```gcl
// native fns: compare, startsWith, endsWith, contains, get(int): char,
//   indexOf(char), indexOfFrom, lastIndexOf, slice(from, to), trim,
//   lowercase, uppercase, size, replace(s, s2), indexOfString,
//   indexOfStringFrom, split(c: char): Array<String>, chars(): Chars,
//   jaro, jarowinkler (similarity), levenshtein, nfkd_casefold,
//   nfkd_casefold_chars(): Chars (new)
var parts = "a,b,c".split(',');
var d = "kitten".levenshtein("sitting");   // 3
```
**8.4 behaviour changes (upstream `5b869f03d`):** `chars()` returns the code points **as they are** (`"Éa ﬁ"` → `É`, `a`, ` `, `ﬁ`; throws on invalid UTF-8) — the old decomposed/case-folded output is now `nfkd_casefold_chars()`. `get(i)` returns the character starting at byte `i` (U+FFFD inside a character), not the raw byte. `uppercase()` / `lowercase()` map non-ASCII letters (`size()` may change). `indexOf` / `indexOfFrom` / `lastIndexOf` / `split` work with non-ASCII `char`s. All functions treat a NUL byte as content (`contains`, `replace`, `startsWith`, `compare`…); a String holding NUL is refused where it reaches the OS (file paths, `System::exec`/`spawn`, `getEnv`, `Identity::create`). `int::parse` / `float::parse` / `parseNumber` take the whole string (trailing whitespace only).

#### Chars
```gcl
type Chars {
  codepoints: Array<char>;
  // native fn to_string(): String;
}
```

#### Buffer
Mutable binary blob builder.
```gcl
// native fns: add(any?), add_and_pad(v, max, pad: char), get(i): char,
//   size(): int, clear(), toString(): String
var b = Buffer {};
b.add("hello");
println(b.toString());
```

### Time & Duration

#### duration
```gcl
// static native fn new(v: int, unit: DurationUnit): duration
// static native fn newf(v: float, unit: DurationUnit): duration
// native fns: to(unit): int, tof(unit): float, add(value, unit), subtract(value, unit)
var d = duration::new(5, DurationUnit::minutes);
```

#### time
Universal precise instant. Created with `time::new(...)` or a literal (`'2025-05-06T16:47:42Z'`).
```gcl
// static fields: time::min, time::max
// static: current() (time of the innermost running `at` block, called functions included; `time::max` outside any -- wall clock is now()), now(), new(epoch, unit), parse(value, format?),
//   isLeap(year), totalDaysInYear(year), totalDaysInMonth(month, year)
// instance: to(unit), floor(unit), calendar_add(value, unit: CalendarUnit, tz?),
//   calendar_floor(unit: CalendarUnit, tz?), calendar_ceiling(unit, tz?),
//   dayOfYear(tz?), dayOfWeek(tz?), weekOfYear(tz?), daysInMonth(tz?),
//   startOfWeek(tz?), endOfWeek(tz?), toDate(tz?): Date, format(format, tz?)
var t = time::now();
var d: Date = t.toDate(null);
var s = t.format("%+", null);                 // ISO8601
var tomorrow = t.calendar_add(1, CalendarUnit::day, null);
```

#### Date
A moment in the human calendar. Built from a `time` (not via `Date::now()`).
```gcl
type Date {
  year: int; month: int; day: int;     // month 1-12, day 1-31
  hour: int; minute: int; second: int;
  microsecond: int;                    // 0..999_999
  // static native fn from_time(time: time, tz: TimeZone?): Date
  // static native fn parse(value: String, format: String?): Date
  // native fn to_time(tz: TimeZone?): time
  // native fn to_nearest_time(tz: TimeZone): time
}
var date = Date::from_time(time::now(), TimeZone::"Europe/Luxembourg");
var back = date.to_time(null);
```

### Containers

#### Array<T>
```gcl
// native fns: fill(size, default), add(value), add_all(values), get(i), set(i, value),
//   swap(i, j), sort(order: SortOrder), sort_by(field, order), size(),
//   index_of(value), remove(i): T, remove_first(): T, remove_last(): T,
//   set_capacity(value), range_equals(start, end, v)
```
**Sort semantics (8.4, breaking):** `sort` / `sort_by` put null elements (or null field values) **last whatever the order**, keeping their relative order (they used to go first in both orders). A mix of `int` and `float` sorts numerically as floats (ints beyond 2^53 lose precision in the comparison only) instead of by raw bits. **9.0:** any other mix sorts by type group — numbers, then Strings, then each other type — each by value (other objects by identity); descending reverses the groups too (same for `Table.sort`).

#### Map<K, V>
```gcl
// native fns: set(key, value): V, get(key): V?, contains(key): bool,
//   remove(key), size(): int, values(): Array<V>
```

#### Tuple<T, U>
```gcl
type Tuple<T, U> { x: T; y: U; }
var pair = Tuple<String, int> { x: "count", y: 42 };
```

#### Table<T>
Two-dimensional structure of values of any type.
```gcl
// native fns: cols(), rows(), set_cell(row, col: any, value), get_cell(row, col: any),
//   set_row(row, v: T), get_row(row): T, add_row(v: T), remove_row(row),
//   sort(col: any, order: SortOrder), sort_by(col: any, cell_field: field, order),
//   init(rows, cols)
// @expose @permission("admin") static native fn applyMappings(table, mappings: Array<TableColumnMapping>): Table
type TableColumnMapping { column: int; extractors: Array<any>; }
```
`sort(col, order)` (8.4): rows with a null cell go **last whatever the order**, keeping their relative order; mixed `int`/`float` cells sort numerically as floats; a nullable single-typed column keeps sorting as that type (one null used to demote the whole column to a raw-bits comparison).

### Nodes

Persistent graph node primitives. All are `native` and stored to disk.

- **`node<T>`** - singleton boxed value. `resolve(): T`, `set(value: T)`, static `resolve_all(n: Array<node?>): Array<any?>`.
- **`nodeTime<T>`** - temporal series. `resolve()`, `resolveAt(time)`, `resolveAtWithin(time, duration)`, `resolveTimeAt`, `resolveTimeValueAt`, `getAt`, `containsKey(exactTime: time): bool` (new; true when the time holds a value, null included), `removeAt`, `setAt(time, value)`, `setAll(time, values, delta)`, `rangeSize(from, to)`, `size`, `firstTime`/`first`/`lastTime`/`last`, `prev(time)`/`next(time)`, `removeAll`, static `sample(...)`, static `info(...)`.
- **`nodeList<T>`** - **positional list (breaking, 9.0)**: values are appended with `add(value)` (at position `size()`) and removed with `remove(index): bool` (later values shift down; `false` outside `0..size()-1`), **never written at an index — `set(index, value)` was removed**. An index is a position `0..size()-1`; concurrent appends are all kept (merge order). `get(index)` (null outside the range), `resolve(index)` (value at the position, the **last** value past the end, null if negative/empty), `resolveEntry(index): Tuple<int,T>?`, `rangeSize(from, to)` (positions holding a value), `firstIndex()` = 0 / `lastIndex()` = `size()-1` (null when empty), `first`/`last`, `removeAll`, static `sample`/`info`.
- **`nodeIndex<K, V>`** - keyed map, O(log n). `set(key, value)` (**throws on a null key**, upstream `57512d579`; `get` / `containsKey` / `remove` of null find nothing), `get(key)`, `containsKey(key: K): bool` (new; true when the key holds a value, null included), `remove(key)`, `search(key, max): Array<SearchResult<K,V>>`, static `search_closest`, static `sample`/`info`.
- **`nodeGeo<T>`** - geo-indexed series. `get(geo)`, `containsKey(index: geo): bool` (new), `set(geo, value)`, `resolve(geo)` (the entry at the point, else the closest **before** it on the curve a `for` loop walks — not the nearest in space; null if none), `rangeSize(from: geo, to: geo)`, `firstIndex`/`lastIndex` (first / last key on the curve, **not** the SW / NE corners), `search(center: geo, max: int): Array<SearchResult<geo,T>>`, etc. **8.4:** a range `for (g, v in idx[a..b])` and `rangeSize(a, b)` cover **only the box** spanned by any two opposite corners (they used to walk the whole curve stretch between them, outside the box too); `idx[b..a]` walks it backwards. Static `sample(refs, from, to, maxRows, mode)` returns no row outside the box (a `null` corner = the world's).
- **`nodeSet<V>`** (**new in 9.0**, `@iterable`) - persistent set of unique values compared by deep equality, membership in O(log n). `size(): int`, `add(value: V): bool` (true if new; throws on null), `contains(value: V): bool`, `remove(value: V)`, `removeAll()`, static `sample(refs: Array<nodeSet>, from: any?, maxRows: int, mode: SamplingMode): Table`, static `info(nodes: Array<nodeSet>): Array<NodeInfo>` (both `@expose @permission("admin")`). Concurrent merges never conflict (adds/removes of both sides apply).
- **`nodeIndexSet<K, V>`** (**new in 9.0**, `@iterable`) - persistent multimap: per key a set of distinct values (keys compare as `nodeIndex` keys, values by deep equality; a key past 32 values spills into its own `nodeSet`). `size(): int` (number of pairs), `add(key: K, value: V): bool` (throws on a null key or value), `get(key: K): Array<V>?` (**null** if none; was an empty Array before upstream `57512d579`), `contains(key: K, value: V): bool`, `containsKey(key: K): bool` (new; the key holds a value), `remove(key: K, value: V)`, `removeKey(key: K)`, `removeAll()`, static `sample` / `info` (as nodeSet). Merges pair by pair, never conflicts; `removeKey`/`removeAll` remove only the pairs the task saw.
- **`nodeTimeSet<T>`** (**new in 9.0**, `@iterable`) - time series where each timestamp holds a **set** of distinct values (deep equality). `size(): int` (number of (time, value) pairs, an empty set counts none), `add(exactTime: time, value: T): bool` (true if that time did not hold it yet; throws on null), `addKey(exactTime: time): bool` (new; gives the time an **empty set**: it stays, whatever values come and go, until `removeKey` / `removeAll`; true when not given one yet), `getAt(exactTime: time): Array<T>?` (empty Array for an empty set, **null** when the time is not there), `contains(exactTime: time, value: T): bool`, `containsKey(exactTime: time): bool` (new; holds a value or an empty set), `remove(exactTime: time, value: T)` (the time goes with its last value unless given an empty set), `removeKey(exactTime: time)` (**renamed from `removeAllAt`**, upstream `57512d579`; drops the values and the empty set), `removeAll()`, `resolve(): Array<T>?` (at the enclosing `at` scope time), `resolveAt(reqTime: time): Array<T>?` / `resolveAtWithin(reqTime: time, max_dephase: duration): Array<T>?` (closest previous timestamp; an empty Array = it landed on an empty set, never on an earlier time's values), `resolveTimeAt(reqTime: time): time?`, `resolveTimeValueAt(reqTime: time): Tuple<time, Array<T>>?`, `rangeSize(from: time, to: time): int` (pairs), `firstTime(): time?` (an empty set counts as a time, also for `lastTime` / `prev` / `next`) / `first(): Array<T>?` / `lastTime(): time?` / `last(): Array<T>?`, `prev(v: time): time?` / `next(v: time): time?`; `@expose @permission("admin")` static `sample(refs: Array<nodeTimeSet>, from: time?, to: time?, maxRows: int, mode: SamplingMode, maxDephasing: duration?, tz: TimeZone?): Table` (a time + value column per node; `dense`/`adaptative` give a row per pair, a time repeated per value; `fixed`/`fixed_reg` align rows on the grid, a grid point giving as many rows as the most values a node carries there, `null` padding, one row of `null` where no node carries a value; `fixed_reg` does not interpolate — reads as `fixed`; at most `maxRows` rows) and static `info(nodes: Array<nodeTimeSet>): Array<NodeInfo<time>>`. Merges pair by pair like nodeIndexSet.
- **`nodeGeoSet<T>`** (**new in 9.0**, `@iterable`) - a nodeGeo where each point holds a **set** of distinct values (deep equality); a range `for (g, v in idx[a..b])` walks the box spanned by `a` and `b`, as for nodeGeo. `size(): int` (pairs), `add(index: geo, value: T): bool` (throws on null), `addKey(index: geo): bool` (new; gives the point an empty set, as nodeTimeSet), `get(index: geo): Array<T>?` (empty Array for an empty set, **null** when the point is not there), `resolve(index: geo): Array<T>?` (at the point, else the closest before it on the curve, not in space), `contains(index: geo, value: T): bool`, `containsKey(index: geo): bool` (new), `remove(index: geo, value: T)`, `removeKey(index: geo)` (**renamed from `removeAllAt`**), `removeAll()`, `rangeSize(from: geo, to: geo): int` (pairs in the box), `firstIndex(): geo?` / `first(): Array<T>?`, `lastIndex(): geo?` / `last(): Array<T>?` (first / last point on the curve, not the SW / NE corners); `@expose @permission("admin")`: static `sample(refs: Array<nodeGeoSet>, from: geo?, to: geo?, maxRows: int, mode: SamplingMode): Table` (point + value column per node, same row rules as nodeTimeSet), static `info(nodes: Array<nodeGeoSet>): Array<NodeInfo<geo>>`, `search(center: geo, max: int): Array<SearchResult<geo, T>>` (at most `max` values nearest `center`, one result per value). Merges pair by pair like nodeIndexSet.
- **Cursors** (`@volatile`; upstream `fe5bb1e21` added all but `nodeTimeCursor`) - `cursor()` on a keyed node or a `nodeList` returns one, walking entry by entry in `for` order, both ways; a set type stops once per (key, value) pair. `nodeTimeCursor<T>`, `nodeTimeSetCursor<T>`, `nodeListCursor<T>`, `nodeIndexCursor<K, V>`, `nodeSetCursor<V>`, `nodeIndexSetCursor<K, V>`, `nodeGeoCursor<T>`, `nodeGeoSetCursor<T>`; also built with `nodeTimeCursor<T> { n: series }`.
  - Place: `first()`, `last()`, `lessOrEq(k)`, `greaterOrEq(k)` (new; `nodeListCursor` has `seek(index: int)` instead of both). A new cursor stands nowhere until placed. Ordered seeks throw on hashed (`String`, object) and `float` keys; geo cursors follow the Z-order curve.
  - Move: `next()`, `previous()`, `skip_values(nb: int)` (throws on a negative `nb`); `nodeTimeCursor` also `skip_duration(d: duration)`, which interpolates `int` / `float` / `time` / `duration` values.
  - Read: `isValid(): bool`, `currentKey()` (time / key / geo, 0-based position on a list, the value on a `nodeSet`), `current()`; both null past an end. **Breaking: `nodeTimeCursor.currentTime()` was renamed `currentKey()`.**
  - `for (k, v in cursor)` walks forward from the entry it stands on (a new cursor: from the first) and moves the cursor; a range `c[a..b]` throws. Since upstream `a01c7a47a` the body of a loop over a node or a cursor can `await`: it goes on from the entry it stood on once the jobs merged, and ends at the last key the node held at its first `await`. Adding or removing keys of the node while a cursor stands on an entry throws `concurrent modification`.

```gcl
type NodeInfo<T> { size: int; from: T?; to: T?; }
type SearchResult<K, V> { key: K; value: V; distance: float; }   // @volatile
```

#### VectorIndex<T>
Persistent approximate nearest-neighbour index (HNSW graph whose vertices are nodes). Vectors are `f32`/`f64` tensors of finite elements, all of one size and type (compared element by element whatever their shape). 9.0 clarified: `add` throws for an empty/uninitialized tensor, NaN/inf, wrong type/size, and re-adding a node indexes it twice; `search(query, wanted)` returns nearest first (1 when `wanted` null, all when above `size()`, throws when `wanted < 1`); private `rng` left null is now a clock-seeded `Random {}` (set `Random { seed: 1 }` for reproducible graphs); `distance` defaults to `TensorDistance::l2sq`.
```gcl
// native fn add(vector: node<Tensor>, value: T)
// native fn search(query: Tensor, wanted: int?): Array<SearchResult<Tensor, T>>
// native fn size(): int
// native static fn wrap(values: Array<float>, type: TensorType): Tensor
```

### Tensors

#### Tensor
N-dimensional numeric structure.
```gcl
// native fns include: init(etype: TensorType, shape: Array<int>), get(pos), set(pos, value),
//   getImag/setImag, add(pos, value), append(value), fill(value), setCapacity(value),
//   sum(): float, mean(): float, min(): any, max(): any   (mean/min/max new in 9.0; throw on empty/complex),
//   size(): int, type(): TensorType, shape(): Array<int>, dim(): int,
//   initPos(): Array<int>, incPos(pos): bool, reshape(shape),
//   scale(value: any, inPlace: bool): Tensor   (9.0: inPlace was mistyped `float`; ints scale as float then truncate),
//   slice(pos, size): Tensor, slide(steps), copyElementsFrom(...), distance(v, d: TensorDistance): float,
//   reset(), toTable(): Table, toString(): String,
//   to_complex_tensor(), get_real_tensor(), get_imaginary_tensor(),
//   get_absolute_tensor(), get_phase_tensor(inDegrees: bool)
// static native fn wrap_1d(etype: TensorType, values: Array): Tensor
```
9.0 semantics (documented, mostly unchanged): a new tensor has no shape (`dim()` 0, `size()` 0, `type()` i32) until `init`; `init` with an empty shape gives **one** element; positions out of the shape throw; `int`/`float` stored into `i32`/`i64` truncates toward zero (NaN → 0, `int` beyond 32 bits wraps for i32), but `fill(Tensor)` rounds to nearest-even; `sum()` is compensated (exact sum rounded once, order-independent); `reset()` keeps memory; `toString()` → `{"dim":2,"shape":[2,3],"type":TensorType::i64,"data":[[...]]}`.

```gcl
enum TensorType { i32(4); i64(8); f32(4); f64(8); c64(8); c128(16); }
enum TensorDistance { euclidean; l2sq; cosine; lorentz; poincare; }
// euclidean aka l2; lorentz = Lorentz/hyperboloid model (full hyperboloid coords, index 0 = time
// component); poincare = Poincaré ball model (ball coords, norm < 1); both curvature fixed at -1
```

### Geospatial Types

#### geo
A precise location given by latitude/longitude. Created with a literal: `geo{49.5964, 6.1287}` (NOT `geo::new`).
```gcl
// static: geo::min, geo::max, distance_to_segment(point, a, b): float, meters_per_deg_lon(lat): float
// instance: lat(): float, lng(): float, distance(value: geo): float,
//   bearing(value: geo): float, toString(): String, toGeohash(): String
var hq = geo{ 49.59640167862028, 6.128662935665594 };
var meters = hq.distance(geo{ 49.6, 6.13 });
```

#### GeoCircle
```gcl
type GeoCircle {
  center: geo;
  radius: float;        // meters
  // native fn contains(point: geo): bool
  // native fn sw(): geo; native fn ne(): geo;
}
```

#### GeoPoly
```gcl
type GeoPoly {
  points: Array<geo>;
  // native fns: contains(point): bool, sw(), ne(), bbox(): GeoBox, is_closed(): bool,
  //   perimeter(): float, area(): float, centroid(): geo?, mean_centroid(): geo?,
  //   interpolate(step: float): Array<geo>
}
```

#### GeoBox
```gcl
type GeoBox {
  sw: geo;
  ne: geo;
  // static native fn from_point(center: geo, radius: float): GeoBox
  // native fns: contains(point): bool, intersects(other): bool, union(other): GeoBox,
  //   intersection(other): GeoBox?, expand(margin: float): GeoBox, center(): geo,
  //   width(): float, height(): float, split(rows, cols): Array<GeoBox>,
  //   crosses_antimeridian(): bool, lobes(): Array<GeoBox>   (new in 9.0)
}
```
**9.0 antimeridian semantics:** a box spans east from `sw.lng()` to `ne.lng()`; `sw.lng() > ne.lng()` crosses the antimeridian (`GeoBox { sw: geo { -10.0, 170.0 }, ne: geo { 10.0, -170.0 } }` is the 20° box around 180°). `lobes()` splits it into non-crossing boxes, each usable as a `nodeGeo` range `idx[lobe.sw..lobe.ne]`; `union` / `intersection` / `expand` / `split` honour crossing boxes. `GeoCircle.sw()/ne()` span every longitude for a circle crossing the antimeridian or holding a pole.

### Reflection

```gcl
native type type {
  // static: all(): Array<type>, of(v: any?): type (with the type arguments an object or a node was created with:
  //   `node<float>`, not `node` -- test the kind with `n is node`), enum_by_offset/name<T>, enum_name(x), enum_offset(x),
  //   fields_set_from(dst, src, clone), field_set(target, offset, value), field_get(target, offset)
  // instance: nb_fields(): int, fields(): Array<field>, field_by_name(name): field?,
  //   field_offset_by_name(name): int?, nb_enum_values(): int, enum_values(): Array,
  //   has_parent(parent): bool, create_instance(): any?
}
native type field {
  // native fns: name(): String, type(): type, is_nullable(): bool, offset(): int
}
```

### Errors

```gcl
type Error      { message: String?; stack: Array<ErrorFrame>; }
type ErrorFrame { module: String?; function: String; line: int; column: int; }
```
`throw v` raises an `Error` whose `message` is the text of `v`. This holds for a caught `Error` too: `throw e` raises a **new** `Error` whose `message` is `e` serialized (`Error{message:"...",stack:Array<ErrorFrame>{...}}`) and whose frames are those of the `throw e` — by design, there is no rethrow that passes `e` on unchanged. `throw e.message` passes the text alone, without the original frames.

**`enum ErrorCode` was removed in 9.0** (breaking): the error code is now a C-only `gc_error_code_t` (none 0, interrupted 1, await 2, timeout 3, forbidden 4, runtime_error 5 — also the CLI exit status). GCL code naming `ErrorCode::*` no longer compiles.

### Math & Free Functions

Module-level functions (called without a type prefix):
```gcl
// logging (write to the task/console log if level allows):
println(v); pprint(v); print(v); error(v); warn(v); info(v); trace(v);   // perf(v) removed in 8.4 (compile error)
// values:
valueOf(en: any): any?;        // value of an enum field
parseNumber(value: String): any;   // int or float, throws on failure
parseHex(value: String): int;
clone<T>(v: T): T;
// math: exp, cos, sin, tan, sqrt, floor, ceil, cosh, sinh, tanh, acos, asin, atan,
//   atan2(y, x), log, log2, log10, pow(x, y), trunc, round, abs<T>, min<T>, max<T>,
//   isNaN(v: float): bool, roundp(x: float, p: int): float
type MathConstants { /* static: e, log_2e, log_10e, ln2, ln10, pi, pi_2, pi_4, m1_pi,
                        m2_pi, m2_sqrt_pi, sqrt2, sqrt1_2 */ }
```

### Core Enumerations

#### FloatPrecision
`p1`(1.0), `p10`(0.1), `p100`(0.01), ... down to `p10000000000`(1e-10).

#### CalendarUnit
`year`(0), `month`(1), `day`(2), `hour`(3), `minute`(4), `second`(5), `microsecond`(6).

#### DurationUnit
`microseconds`(1), `milliseconds`(1e3), `seconds`(1e6), `minutes`(60e6), `hours`(3600e6), `days`(86400e6).

#### SamplingMode
`fixed`(0), `fixed_reg`(1), `adaptative`(2), `dense`(3).

#### SortOrder
`asc`, `desc`.

#### TensorType / TensorDistance
See [Tensors](#tensors).

#### TimeZone
Large enum of IANA timezone names (e.g. `TimeZone::"UTC"`, `TimeZone::"Europe/Luxembourg"`, `TimeZone::"America/New_York"`).

## Runtime Module (std::runtime)

### Scheduler & Periodicities

`Scheduler` manages recurring tasks; each function may have at most one scheduled task (identified by function-pointer equality, so re-adding the same function replaces it).
```gcl
type Scheduler {
  // @expose @permission("admin"):
  // static native fn add(function: function, periodicity: Periodicity, options: PeriodicOptions?)
  // static native fn list(): Array<PeriodicTask>
  // static native fn find(function: function): PeriodicTask?
  // static native fn activate(function: function): bool
  // static native fn deactivate(function: function): bool
}
```

#### Basic Usage
```gcl
fn backup_database() { /* ... */ }

fn schedule_backups() {
  Scheduler::add(backup_database, DailyPeriodicity { hour: 2 }, null);  // 2 AM daily
}
```

#### Periodicity Types
`Periodicity` is an `abstract type`; use a concrete subtype.

**FixedPeriodicity** - fixed interval
```gcl
type FixedPeriodicity extends Periodicity { every: duration; }
FixedPeriodicity { every: 5min }
```

**DailyPeriodicity** - a time-of-day (all fields optional, default midnight)
```gcl
type DailyPeriodicity extends Periodicity {
  hour: int?; minute: int?; second: int?; timezone: TimeZone?;
}
DailyPeriodicity { hour: 14, minute: 30 }   // 2:30 PM
```

**WeeklyPeriodicity** - selected weekdays at a `daily` time
```gcl
type WeeklyPeriodicity extends Periodicity {
  days: Array<DayOfWeek>;
  daily: DailyPeriodicity?;
}
WeeklyPeriodicity {
  days: [DayOfWeek::Mon, DayOfWeek::Fri],
  daily: DailyPeriodicity { hour: 9 }
}
```

**MonthlyPeriodicity** - days of month (negatives count from end) at a `daily` time
```gcl
type MonthlyPeriodicity extends Periodicity {
  days: Array<int>;            // 1..31, or -1..-31 from end of month
  daily: DailyPeriodicity?;
}
MonthlyPeriodicity {
  days: [1, 15, -1],
  daily: DailyPeriodicity { hour: 9, minute: 30 }
}
```

**YearlyPeriodicity** - specific calendar dates each year
```gcl
type YearlyPeriodicity extends Periodicity {
  dates: Array<DateTuple>;
  timezone: TimeZone?;
}
type DateTuple { day: int; month: Month; }
YearlyPeriodicity {
  dates: [ DateTuple { day: 1, month: Month::Jan }, DateTuple { day: 25, month: Month::Dec } ],
  timezone: TimeZone::"Europe/Luxembourg"
}
```

#### PeriodicOptions
```gcl
type PeriodicOptions {
  immediate: bool?;       // run immediately, default true
  activated: bool?;       // default true
  start: time?;           // default time::now()
  max_duration: duration?;// force-cancel after this; null = unlimited
  task_class: TaskClass?; // worker class each run executes in; default medium
  world: String?;         // world each run executes in; default `main`; a run is skipped while its world does not exist (new)
}
Scheduler::add(health_check, FixedPeriodicity { every: 5min },
  PeriodicOptions { start: time::now() + 1hour, max_duration: 30s });
```

#### PeriodicTask & Management
```gcl
type PeriodicTask {
  function: function;
  periodicity: Periodicity;
  options: PeriodicOptions;
  is_active: bool;
  next_execution: time;
  execution_count: int;
}

var ptask = Scheduler::find(health_check);          // PeriodicTask?
Scheduler::deactivate(backup_database);             // bool
Scheduler::activate(backup_database);               // bool
var all = Scheduler::list();                        // Array<PeriodicTask>
```

#### DayOfWeek / Month enums
```gcl
enum DayOfWeek { Mon(0); Tue(1); Wed(2); Thu(3); Fri(4); Sat(5); Sun(6); }
enum Month { Jan(0); Feb(1); Mar(2); Apr(3); May(4); Jun(5);
             Jul(6); Aug(7); Sep(8); Oct(9); Nov(10); Dec(11); }
```

### Task & Job Management

#### Task
```gcl
enum TaskStatus {   // ordinals used by native code (= gc_task_status_t); only ever appended, removed/reordered in a major release only
  empty; waiting; running; await; cancelled;
  error; ended;
  ended_with_errors;   // deprecated, removed in v9.x: never produced (a task whose jobs failed ends `ended` or `error`); kept for ordinals
  breakpoint;
  committing;          // new: code returned, result being written + transaction committed/rolled back; still in flight, past cancellation
  cancelling;          // new: cancel accepted while running (or picked, not started); ends `cancelled` (`error` when a request's ttl ran out)
  await_cancelling;    // new: cancel accepted while suspended in `await`; its jobs are cancelled, torn down once they end, code not resumed
}

type Task {
  user_id: int;
  user_name: String;
  task_id: int;
  mod: String?;
  type: String?;
  fun: String?;
  creation: time;
  start: time?;
  completion: time?;
  status: TaskStatus;
  progress: float?;
  task_class: TaskClass?;   // class the task runs in after fallback; null when read from history
  world: String?;           // world the task reads/commits to, `main` for main; null when read from history
  worker_id: int?;          // new in 9.0: worker running it (numbered small, then medium, then large); null while waiting/suspended and in history
  jobs: Array<Task>?;       // new in 9.0: the not-yet-ended jobs of its await (task_id = index in the awaited array); only `running` fills it
  // static native fns:
  //   expected_steps(total_expected_steps: int)
  //   add_steps(steps: int)
  //   parentId(): int
  //   id(): int
  //   task_class(): TaskClass             (class the current task/job runs in, after fallback; new)
  //   no_history(v: bool)   (true: no record in gcdata/history; `result` still answers from the last 256 such tasks kept in memory)
  //   set_merge_strategy(strategy: MergeStrategy)   (new; current task only, not inherited by what it spawns)
  //   (header/headers/uri/body REMOVED in 9.0 -- take a runtime::HttpRequest, see Current HTTP Request)
  //   running(): Array<Task>             (@expose @reserved; 9.0: caller's own, all with role `tasks:read`, or per tasks:read grant)
  //   history(offset, max): Array<Task>  (@expose @reserved; newest first from gcdata/history; offset counts every user's entries;
  //                                       a negative offset/max or one past the end answers 400)
  //   events()                           (@expose @reserved; new in 8.4 — SSE, see below)
  //   cancel(task_id): bool              (@expose @reserved; own, role `tasks:cancel`, or grant; false once committing/ended)
  //   result(task_id: int): any?         (@expose @reserved; new in 9.0: value a top-level task returned once ended; throws 404 unknown /
  //                                       409 not ended / 410 past --task_retention (24h) / its error (400) / cancellation (503);
  //                                       `Accept: application/octet-stream` returns the GCB file)
  //   is_running(task_id): bool          (@expose @reserved)
  //   live(ids): Array<bool>             (@expose; one bool per id, false for unknown/inaccessible)
  //   tasks(ids): Array<Task?>           (@expose; null entries for unknown/inaccessible tasks)
}
```

**`Task::events()` (new in 8.4)** — Server-Sent Events stream served on `GET /runtime::Task::events` (`Content-Type: text/event-stream`), authenticated callers only. **Only the caller's own tasks are streamed** (**breaking**, upstream `dccdde5c0`: whatever the role or grants; use `running` / `history` / `live` to watch others). Every root task the caller created emits one `event: task-started` frame when its code starts running (not again on resume from `await`), `event: task-progress` frames while it reports progress, `event: task-breakpoint` / `event: task-resumed` when it pauses on a `breakpoint` and goes on, and one `event: task-complete` frame when it ends; each frame's `data:` line is the `Task` as JSON (base64 GCB with `Accept: application/octet-stream`). `: ping` comments keep the connection alive. Open streams are capped by `--max_sse` (2048) and `--max_sse_per_user` (16) — past either the caller gets `429`. Not available on Windows.

**RPC calls are tasks (upstream `a5c27b348`).** Every path-RPC / JSON-RPC call runs as a (small-class) task: it has an id, appears in `Task::running()` / `Task::history`, emits SSE task events, and can be stopped with `Task::cancel`; an `await` inside it suspends it like any task. `--request_ttl` (default `20s`) cancels an RPC still queued or running and answers `503`. Worker pools: `--workers_small` / `GREYCAT_WORKERS_SMALL` (formerly `--req_workers`; RPC tasks, added to `--workers`) and new `--workers_large` / `GREYCAT_WORKERS_LARGE` (how many of `--workers` serve the large class). `File::workingDir()` is the task's working dir for RPC calls too (9.0: `gcdata/tasks/<task_id>/work/`, private, kept `--task_retention`).

**Task classes (new, upstream `e7630e693`).** `small` workers (`--workers_small`) serve RPC calls, `large` ones (`--workers_large`) heavy work, the rest `medium` (**`regular` renamed `medium`**, upstream `dccdde5c0`: `TaskClass::medium`, `gc_task_class_medium`, `HostMetric.medium`, `--task_class medium`); a worker also drains lighter classes, and a class with no workers runs in the nearest one that has some. Pick it with `Job.task_class`, `PeriodicOptions.task_class`, or the RPC `task` header (`task: large`; `task: true` stays `medium`; unknown value → `400`; the `greycat call` CLI sends `--task_class`, default `medium`). `Task.task_class: TaskClass?` reports the class a live task runs in (`null` when read back from history). The workers' object cache (3/4 of `--cache`) is split by class: medium = 1 unit, small = `--cache_ratio_small` (0.4), large = `--cache_ratio_large` (3). A task request for a `@reserved` function is answered without a task (marked `task: none`), and a reserved stub called from GCL raises. **RPC arguments over `--max_args_memory` (default 1 MiB)** are streamed to the task's arguments file (an `HttpRequest` handler then gets `body_file` instead of `body`).
```gcl
enum TaskClass { small; medium; large; }
```

**Merge strategy (new, upstream `14cd9a918`).** `Task::set_merge_strategy(s)` chooses how the current task's commit resolves a conflict (two writes of the same key/field, both changed from the same origin); a task starts with the default and nothing it spawns inherits it. **A `Map` now merges key by key** (writes to different keys all land; a plain-object value merges field by field), and a concurrent change of an `Array` / `Map` attribute now **conflicts** where it was silently overwritten by the last commit.
```gcl
enum MergeStrategy {
  fusion_by_key_fail_on_conflict,   // default: nodes/objects merge key by key; a key/field both sides changed differently fails (`incompatible fusion` for a field or Map key, `fusion error` for a key of a structured node)
  fusion_by_key_last_win,           // same, but a conflicting key/field takes this task's value
  no_fusion_fail_on_conflict,       // a structured node (nodeTime/nodeTimeSet/nodeIndex/nodeList/nodeGeo/nodeGeoSet/nodeSet/nodeIndexSet) changed by both fails the commit (or the await merge); plain fields still merge
}
Task::set_merge_strategy(MergeStrategy::fusion_by_key_last_win);
```

#### Job<T> & await
```gcl
type Job<T> {
  function: core::function;
  arguments: Array<any?>?;
  task_class: TaskClass?;   // null: medium for spawn, the awaiting task's class for await (new)
  world: String?;           // world a spawn runs in (`main` = main store); null: the spawning task's world.
                            //   An await job always runs in the awaiting task's world; naming another one is an error (new)
  // private task_id: int?; private job_id: int?;   (new in 9.0: locate the result file; null until an await ran the job)
  // native fn result(): T   (9.0: read from the awaiting task's files each call -- keep the value; throws before the
  //                          await ran the job and once that task ended; a fan-out reads one result at a time)
}
// native fn await(jobs: Array<Job>)   // no strategy param; see Task::set_merge_strategy below
// 9.0: jobs also run in parallel under `greycat run` (serially only under `greycat test`); the task is suspended while
// they run, and a writer opened before the await truncates its file if written again after -- reopen with `append: true`.
// nodeSet / nodeIndexSet / nodeTimeSet / nodeGeoSet changes merge without conflicts (pairs merge as nodeSet elements;
// removeKey / removeAll remove only the pairs the task saw).
```

### Logging

Logging is done with the **module-level functions** `error(v)`, `warn(v)`, `info(v)`, `trace(v)` (see [Math & Free Functions](#math--free-functions)). **`perf(v)` and `LogLevel::perf` were removed in 8.4** (compile error; `--log=perf` is invalid) — use `info` / `trace`, and `--metrics` for runtime metrics. `Log` itself is a `@volatile` data record produced for log parsing — not a callable namespace. **As of 8.4 it is the record shape of the `log` [stream](#stream) — `files/root/streams/log.ndjson`, one JSON object per line — which replaced `files/root/log.csv`** (see the C-API skill's `gc/log.h` / `gc/stream.h` notes).
```gcl
enum LogLevel { error; warn; info; trace; }

@volatile
type Log {
  level: LogLevel;
  time: time;
  user_id: int?;
  task_id: int?;            // Task::id; for an await job, the awaiting task (was `id`)
  job_id: int?;             // job's index in its await; null for the task itself (was `id2`)
  src: function?;            // innermost non-native frame, qualified name (e.g. `project::emit`)
  data: any?;
}

info("Application started");
error("Failed to connect: ${error_message}");
trace("Processing item ${id}");
```

Read the log back as root with `Stream<Log>::get("log").reader(from)`, or with any `JsonReader<Log>`. `src`, `user_id`, `task_id` and `job_id` are null for records the runtime emits outside any task. Objects in `data` are written with their `_type` and read back as that type (or as a `Map` when the reader does not define it / it no longer matches; see `JsonReader::type_tag`). **Breaking (upstream `e7630e693`):** `Log.id` / `Log.id2` renamed `task_id` / `job_id`, in the stream JSON too. A record whose `src` names a function the reading program no longer defines fails to parse — when writer and reader are different programs, read the file as `JsonReader<Map<String, any?>>`:
```gcl
var r = Stream<Log>::get("log").reader(0);          // as root
while (r.can_read()) { var rec = r.read(); }
var raw = JsonReader<Map<String, any?>> { path: "files/root/streams/log.ndjson" };
```
Log records are **buffered** (8.4): they reach the file once `--log_flush_size` (64KB) is pending, at the latest `--log_flush_step` (1s) after the first, when the file is read through `/files`, and at once on an `error` record with `--log_flush_on_error`; a killed/crashed process loses what is still buffered. **Breaking in 8.4:** `files/root/log.csv` is no longer written, and `Log.time` lost its `@format(DurationUnit::microseconds)` annotation (8.3's `CsvReader<Log>` + `CsvFormat { string_delimiter: '\0' }` recipe no longer applies).

#### TaskMetric / HostMetric / HttpMetric (metric streams)
**Breaking (8.4, upstream `7580ac70c` / `99b9ebb08` / `2d08dd123`):** the `perf` log level is gone and metrics no longer ride on the `log` stream. `TaskPerf` → **`TaskMetric`**, `HostPerf` / `HostPerfClass` / `HostPerfZones` → **`HostMetric`** / **`HostMetricClass`** / **`HostMetricZones`** (`HostPerfUser`, `top_out` / `top_in` / `top_files`, `http_max_in` / `_out` / `_file` dropped). Each metric is its own **CSV stream** under `files/root/streams/` (default `CsvFormat`, no header; nested `small` / `medium` / `large` / `zones` spread one column per field), switched on by `--metrics` / `GREYCAT_METRICS` (comma list of `host`, `task`, `http`; unset → none; `--log` does not enable them): `host_metrics.csv` (`HostMetric` every `--metrics_host_step`, default 60s; formerly `--host_perf_step`, earlier `--usage_step`), `task_metrics.csv` (`TaskMetric` per task and per `await` job, once ended and committed), `http_metrics.csv` (`HttpMetric` per HTTP request). Each stream buffers: `--metrics_{host,task,http}_flush_size` (64KB) / `_flush_step` (1s). Earlier (upstream `e7630e693`): `LogDataUsage` → per-task record; `RuntimeUsage`, `WorkerUsage`, `ZoneUsage`, `Runtime::usage()`, `RuntimeUsage::collect()`, `runtime::usages` removed.
```gcl
@volatile
type TaskMetric {   // one per task and per await job, once ended and committed
  time: time; user_id: int?; task_id: int?; job_id: int?; src: function?;   // new: identify the record (no Log wrapper)
  world_id: int;   // new: WorldInfo.id the task read/committed to, 0 = main; an await job runs in its awaiting task's world
  wait: duration; exec: duration; run: duration; suspended: duration; commit: duration;
  awaits: int; jobs: int; fusion_conflicts: int; catches: int;
  read_bytes: int; read_hits: int; read_wasted: int; write_bytes: int; write_hits: int;
  dirty_blocks: int; dirty_evictions: int;
  cache_bytes: int; cache_hits: int; cache_misses: int; cache_evictions: int; cache_blocks: int;
  memory: int; cache_budget: int;
  task_class: TaskClass; borrowed: int; queued: int;   // task_class was `String` before upstream `6070615de`
  args_bytes: int; result_bytes: int; status: TaskStatus;
  write_wait: duration?;   // new, last column: part of `run` waiting for its own writes of evicted blocks; null with --io_threads=0
}

@volatile
type HostMetric {   // every --metrics_host_step; counters cover `period`, the rest are point values
  time: time; period: duration; cores: int; load: float; cpu_user: duration; cpu_system: duration;
  os_memory_total: int; os_memory_used: int;
  process_resident: int; process_virtual: int; process_shared: int;
  malloc_total: int; memory_drift: int;
  io_read: int; io_write: int; store_read: int; store_write: int;
  disk_free: int; disk_meta: int; tasks_live: int;
  http_connections: int; sse_subscribers: int; http_bytes_in: int; http_bytes_out: int;
  files_served: int; files_pushed: int;
  small: HostMetricClass; medium: HostMetricClass; large: HostMetricClass;
  zones: HostMetricZones;
}
@volatile type HostMetricClass { workers: int; busy: float; queued: int; idle: int;
  ended: int; errors: int; cancelled: int; timeouts: int; memory: int; cache_budget: int; }
@volatile type HostMetricZones { count: int; used: int; size: int; committed_blocks: int;
  reserved_blocks: int; written_blocks: int; bin_cache: int; worst_zone: int; worst_ratio: float;
  defrag_selected: int; defrag_waiting: int; }

enum HttpMetricKind { file; upload; rpc; task; sse; other; }
@volatile
type HttpMetric {   // one per HTTP request, once its response ended (new)
  time: time; user_id: int;              // 0 = anonymous
  ip: String?; forwarded_for: String?; user_agent: String?;   // personal data: only if named in --metrics_http_fields
  method: runtime::HttpMethod?;          // null when the request line could not be read
  path: String;                          // without query string
  kind: HttpMetricKind; status: int;     // 0 = no response sent
  ttfb: duration; duration: duration; request_bytes: int; response_bytes: int;
  task_id: int?;                         // joins an rpc/task record with its TaskMetric
  aborted: bool;
}

var r = Stream<TaskMetric>::get("task_metrics").reader(0);   // as root; a CsvReader<TaskMetric>
```
`read_bytes` / `read_hits` include the reads the IO threads (`--io_threads`) run ahead of the task's node walks; `read_wasted` = alignment, blocks cut at the end of a read, and blocks already cached; `write_hits` counts batches, one per 8 MB write slot for a larger batch.

Signals: `wait + exec` = caller latency; `exec = run + suspended`; `dirty_evictions` / `cache_evictions` > 0 → cache budget too small; `HttpMetric.duration - ttfb` = transfer time.

### System Information

#### Runtime / RuntimeInfo
```gcl
@volatile
type RuntimeInfo {
  version: String;
  program_version: String?;
  arch: String;
  timezone: TimeZone;
  io_threads: int;        // (9.0: `license: License` removed)
  mem_total: int;       // --cache; mem_workers = the part the task workers share, the rest backs the store zones
  mem_workers: int;
  small: RuntimeInfoClass; medium: RuntimeInfoClass; large: RuntimeInfoClass;
  disk_data_bytes: int;
}
// @volatile type RuntimeInfoClass { workers: int; mem_worker: int; cache_ratio: float; }   // per worker class
// (breaking, upstream `dccdde5c0`: bg_threads / fg_threads removed, mem_worker -> mem_workers + per-class mem_worker)

type Runtime {
  // @expose @permission("admin"): info(): RuntimeInfo, root(): any   (usage() removed upstream `e7630e693`)
  // @expose @reserved @permission("api"): abi()
  // @expose @reserved @permission("admin"): program()   (new in 9.0: the running program as `gcdata/program` holds it,
  //   `.gcp` format, every type/function with code; HTTP only, caller needs admin)
  // static native fns: sbi_tree(node: any?): Array<Tuple<int, int>>?, sleep(d: duration), defrag(),
  //   on_files_put(handler: function?), on_files_get(handler: function?)   (handler(path: String): path relative to the
  //   project, eg. `files/alice/x.csv`, which `File` and the readers open as is)
  // @expose @permission("admin"): export_store(): String   (new; every node, as the task sees the store, to a `.gce` file
  //   under the backup dir, returns its path. A .gce is a gcx file (see GcxWriter): info Map (format, next_key, time, world),
  //   root object with the module vars, then per node in reference order a node-begin record (tag 25: handle + type) and
  //   its entries; a nodeIndexSet / nodeTimeSet / nodeGeoSet writes a pair per value, a spilled key's too, and
  //   `(key, null)` for a time / point given an empty set (addKey). Survives program changes; lasts at least as long as store_stats)
  // @expose @permission("admin"): backup(): String   (breaking, upstream `fe5bb1e21`: replaces backup_full() and backup_delta();
  //   the one to schedule. Returns the archive path: `delta-<from>-<to>.gcbkp`, what main and the worlds committed since the
  //   newest archive, while its chain holds fewer than GREYCAT_MAX_BACKUP_DELTAS (287) deltas; else, or when that archive is of
  //   another store or from before a restore, `full-<to>.gcbkp`. With no change since the newest archive, writes nothing and
  //   returns it. Keeps the GREYCAT_MAX_BACKUP_FULLS (3) newest fulls, each with its deltas)
  // @expose @permission("admin"): store_stats(): StoreStats  (new; live blocks/bytes by type vs file bytes on disk, damaged blocks,
  //   unreadable zones; reads every live block, as long as a full backup)
}
// StoreStats.live_blocks now counts blocks reachable from main's index *or any world's* (a shared block counts once);
// new StoreStats.worlds: Array<StoreWorldStats>? (in World::list order):
// type StoreWorldStats { name: String; mode: WorldMode; entries: int; own_blocks: int; own_bytes: int; meta_bytes: int; }
//   entries = index entries; own_blocks/own_bytes = live blocks it holds that main does not (a block other worlds
//   also reference counts in each); meta_bytes = size of its block index

var info = Runtime::info();
println("Version: ${info.version}, arch: ${info.arch}");
Runtime::sleep(1s);
```

### Current HTTP Request

#### runtime::HttpRequest / runtime::HttpResponse (new in 9.0)
**Breaking:** `Task::header` / `headers` / `uri` / `body` and the `@raw` annotation were **removed**. An `@expose`d function now reaches the raw request by taking a non-null `runtime::HttpRequest` as its **only** parameter (the server fills it instead of binding arguments), and writes its own response by returning `runtime::HttpResponse` (nullable or not). OpenAPI, MCP and the SDK generators know both shapes.
```gcl
type HttpRequest {               // runtime::HttpRequest (distinct from the `http` library's client type)
  method: HttpMethod;
  uri: String;                   // request target as sent (path + query, percent-encoding intact)
  query: Map<String, String>;    // decoded query params; a repeated key keeps its last value (uri has them all)
  headers: Map<String, String>;  // names lower-cased; `authorization` and `cookie` left out; repeats joined with ", "
  body: String?;                 // exact bytes, when it fits in --max_args_memory; null if none or in body_file
  body_file: File?;              // larger body, in the task folder; deleted when the task ends unless moved
}
type HttpResponse {              // runtime::HttpResponse
  status: int?;                  // null -> 200
  content_type: String?;         // null -> text/plain; charset=utf-8 for body, the extension's type for body_file
  headers: Map<String, String>?; // one value per name; replaces a server header (not Content-Length / Transfer-Encoding)
  body: String?;                 // at most one of body / body_file
  body_file: File?;
}

@expose
@permission("public")
fn on_event(req: runtime::HttpRequest): runtime::HttpResponse {
  var sent = req.headers.get("x-signature");
  if (sent == null || req.body == null) { return runtime::HttpResponse { status: 401, body: "unsigned request" }; }
  var expected = Crypto::sha256_hmac_hex(req.body!!, System::getEnv("SHARED_SECRET") ?? "");
  if (!Crypto::equals_constant_time(sent, expected)) { return runtime::HttpResponse { status: 401, body: "bad signature" }; }
  handle(req.body!!);
  return runtime::HttpResponse { body: "ok" };   // text/plain, replaces the old @raw
}
```
Verify signatures over `req.body`, never a re-serialized object (different bytes).

#### System
```gcl
type System {
  // static native fn exec(path: String, params: Array<String>): String   // 9.0: returns stdout AND stderr combined; a non-zero exit throws naming the code with the last 4 KB of output; a cancel of the task stops the command
  // static native fn spawn(path: String, params: Array<String>): ChildProcess   // own process group, no signal blocked, SIGPIPE at its default
  // static native fn tz(): TimeZone
  // static native fn getEnv(key: String): String?
  // @expose @permission("admin") static native fn get_all_envs(): Array<Tuple<String, String?>>
}

var out  = System::exec("/usr/bin/ls", ["-la"]);
var tz   = System::tz();
var home = System::getEnv("HOME");        // String?
```

#### ChildProcess
```gcl
type ChildProcess {
  // private pid: int;
  // native fn wait(): ChildProcessResult
  // native fn kill()     // SIGKILL: `code` is then 137
}
// code: exit code, or 128 + the signal that ended it (137 SIGKILL, 143 SIGTERM; was 1 before upstream `57512d579`)
type ChildProcessResult { code: int; stdout: String; stderr: String; }
// Lifetime (upstream a01c7a47a): the child outlives its handle and a task that ends on its own, but a cancel of that task
// (Task::cancel, --request_ttl) and the stop of the server stop it and its own children: SIGTERM, SIGKILL 5 s later (at once on Windows)

var child  = System::spawn("/usr/bin/sleep", ["10"]);
var result = child.wait();    // ChildProcessResult
```

### Worlds

**New (upstream `214249d24`).** A world is a named branch of the store: tasks running in it read and commit to the world's own block index instead of its base's, so what they write stays out of main. Worlds share every block they have in common — a world costs only what it writes plus its index. Main is world `0`; the name `main` is reserved. Merging a world back into main is not available. Pick the world with `Job.world` (spawn), `PeriodicOptions.world`, the RPC `world` header, or `greycat run|call --world=<name>` (`GREYCAT_WORLD`; unknown name fails before running / `400`). Backups hold main and every world (`backup_full` must run in main); defrag moves world blocks along with main's.

**Breaking (upstream `6070615de`):** `WorldMode { full; light; }` → `{ snapshot; overlay; standalone; }`; `World::create` gained `base: String?` (worlds can be based on another world; at most 8 overlays per chain; a base cannot be removed while a world is based on it); `create` / `remove` (and later `reset`) now need the new **`world`** permission (in the `admin` role) instead of `admin`, `remove` by a non-creator still needs `admin` (checked from GCL too); `list` has no `@permission` and returns only the worlds the caller may use (`Identity.worlds`; `admin` sees all). `create` / `remove` log the `WorldInfo` at `info`.
```gcl
enum WorldMode {   // how a world relates to its base (main or another world); snapshot/overlay have a base, standalone none
  snapshot;    // sees its base as of creation, nothing committed later; copies the base's block index (O(#blocks)); over an
               // overlay, also writes the nodes the overlay chain modified, as the overlay reads them
  overlay;     // reads its base for every node it has not modified, as the base holds it now (base commits keep reaching it);
               // an overlay over an overlay reads through it (one more index lookup per level). Created at once
  standalone;  // sees nothing but its own writes, like a new store; module vars start as its own empty nodes, committed by the
               // first task running in it. Created at once
}
type WorldInfo {   // as World::list reports it, and as the `info` records of create/remove/reset carry it
  id: int; name: String; mode: WorldMode; created: time;
  user_id: int?;   // creator; null if created as no user or before the store recorded it
  removed: time?;  // new: set in the `info` record World::remove logs; always null in list()
  reset: time?;    // new (`a53de07ad`): set in the `info` record World::reset logs; null in any other record and in list()
  base: String?;   // new: world it was created from, `main` for main; null for standalone
}

type World {
  // @expose @permission("world") static native fn create(name: String, mode: WorldMode, base: String?): int
  //     (base: `main`/null = main store, or another world; standalone takes none. Caller must be allowed to use the base,
  //      becomes WorldInfo.user_id and may use the world whatever Identity.worlds says)
  // @expose @permission("world") static native fn remove(name: String)
  //     (fails while a task reads it, while another world is based on it, and for a non-creator without `admin`)
  // @expose @permission("world") static native fn reset(name: String)                          // new (`a53de07ad`)
  //     (empties it of what its tasks wrote, as when created: overlay reads its base again, snapshot re-copies the base's
  //      index as it is now, standalone holds nothing / module vars empty again; keeps id, name, creator, allowed identities;
  //      WorldChangesReader then lists nothing. Logs WorldInfo with `reset` at `info`. Same failure rules as remove,
  //      including from a task in the world itself)
  //                              static native fn id(name: String): int?
  //                              static native fn current(): String                            // `main` for the main store
  // @expose                      static native fn list(): Array<WorldInfo>   // caller's usable worlds, creation order, main excluded
}

World::create("what-if", WorldMode::overlay, null);        // returns the world id
World::create("what-if-2", WorldMode::snapshot, "what-if"); // snapshot of what the overlay reads
var id = spawn(Job { function: project::simulate, world: "what-if" });   // runs in "what-if"
// await([Job { ..., world: "what-if" }]) from main is an error: await jobs always run in the awaiting task's world
```

**`WorldChangesReader` (new, upstream `2ef3c3a93`).** Lists the nodes the current world modified (world version ≠ its **base's** current version, among the blocks the world wrote), each once, in node-reference order, as committed when the task started. A `node<T>` set back to the base's value is not listed; a structured node whose tree the world rewrote is. In a snapshot world, a node the base changed later is also listed when it shares a head block with a node the world modified; a standalone world lists every node it holds, module vars included. Fails in a task running in main.
```gcl
type WorldChangesReader {
  pos: int?;                      // nodes already read; a restored reader (suspend/resume) recomputes and skips them
  // native fn can_read(): bool
  // native fn read(): any        // a node<T> / nodeTime / nodeTimeSet / nodeIndex / nodeIndexSet / nodeList / nodeGeo / nodeGeoSet / nodeSet handle; fails past the end
  // native fn available(): int
}
var r = WorldChangesReader {};
while (r.can_read()) { var n = r.read(); }
```

**`NodeReader` (new, upstream `6070615de`).** Every node the store holds as the current task sees it (root slot of every head block of the index, reachable from a module var or not), in node-reference order, as committed when the task started. In a world, the world's view (an overlay adds main's nodes it did not modify). Reads every block header: a full scan lasts about as long as `Runtime::store_stats`.
```gcl
type NodeReader {
  type: type?;   // exact node type (`nodeTime<float>`, `node<Sensor>`) or node kind (`nodeTime`); null = every node; other types fail
  last: any?;    // last node read; a restored reader (suspend/resume) resumes after it
  // native fn can_read(): bool
  // native fn read(): any        // a node<T> / nodeTime / nodeTimeSet / nodeIndex / nodeIndexSet / nodeList / nodeGeo / nodeGeoSet / nodeSet handle; fails past the end
}
var r = NodeReader {};             // every node; set `type` to filter
while (r.can_read()) { var n = r.read(); }
```
**`WorldDiffReader` (new, upstream `d0bfe2ca7`).** The keys of one node whose value differs between the current world and its base, as committed when the task started (not the task's pending writes), in the node's key order (time for nodeTime/nodeTimeSet, position for nodeList, encoded key for nodeIndex/nodeIndexSet/nodeSet/nodeGeo/nodeGeoSet, hash order for a non-scalar nodeIndex key). Deep-equal values are not listed; a standalone world reports every key as `added`. The base is read as it is now, down its overlay chain. Loads each internal block once and only the differing leaves. Fails in main and when `node` is not a node. **9.0:** nodeSet / nodeIndexSet / nodeTimeSet / nodeGeoSet supported (a pair of a nodeIndexSet / nodeTimeSet / nodeGeoSet is only ever `added`/`removed`, a spilled key's pairs too; the empty set of a nodeTimeSet / nodeGeoSet key is one more pair whose `base` and `world` are both null, only `kind` tells it); a nodeList value keeps its identity as positions shift — `removed` at its base position, `added`/`changed` at its world position.
```gcl
enum WorldDiffKind { added; removed; changed; }
type WorldDiff {
  kind: WorldDiffKind;
  key: any?;     // index key / time / list position / geo / nodeSet element / nodeIndexSet pair key / nodeTimeSet pair time / nodeGeoSet pair geo; null for a node<T>
  base: any?;    // null when added (both null: the empty set of a nodeTimeSet / nodeGeoSet key)
  world: any?;   // null when removed
}
type WorldDiffReader {
  node: any;          // node<T> / nodeTime / nodeTimeSet / nodeIndex / nodeIndexSet / nodeList / nodeGeo / nodeGeoSet / nodeSet handle to compare
  last: WorldDiff?;   // last entry read; a new or restored reader resumes after it (exact if no commit in between)
  // native fn can_read(): bool
  // native fn read(): WorldDiff   // fails past the end
}
var r = WorldDiffReader { node: project::readings };
while (r.can_read()) { var d = r.read(); }
```
Names take 1 to 128 of `[A-Za-z0-9_.-]`; ids are never reused. Full reference: the `greycat` skill's `runtime.md` § Worlds.

### Identity & Security

The security model is `Identity` / `IdentityGrant` (+ `IdentityToken`, 9.0). Anonymous callers are id `0`, the identity `public`. **Breaking in 9.0:** grants are **per permission** on what an identity owns (its `files/<name>/` folder and its tasks) — `IdentityGrantType` and the `Identity.grants` field are gone. The runtime gives meaning to `files:read` (list/download), `files:write` (upload/delete), `tasks:read` (see tasks, results, events), `tasks:cancel`; any other `@permission` the program declares can be granted and checked with `Identity::has_grant`. A caller holds a permission on what `<name>` owns through its role (opens every identity; `admin` holds the four), by being `<name>`, or via a grant of `<name>` to it (identity grantee) or to the holders of a permission its role holds (`grant_permission`). `public` holds only `files:read` / `tasks:read` on its own things. Grants are not transitive and are dropped at start when the program no longer declares the permission.

```gcl
@volatile
type Identity {
  id: int;            // 0 = anonymous/public user
  name: String;       // unique login name
  role: String;       // role name -> permission flags at login
  // (9.0: `grants: Array<IdentityGrant>` field removed -- use Identity::grants(name, offset, max))
  world: String?;           // new: default world for a client to send in its `world` header (null = main, or removed since);
                            //      the server never applies it: a call without a `world` header runs in main
  worlds: Array<String>?;   // new: worlds its calls may run in besides main (null = every world); a call landing in an
                            //      unlisted world fails, except one it created; `admin` may use every world

  // @expose @permission("public") static native fn current_id(): int   (cheap, lock-free)
  // @expose                       static native fn current(): Identity  (requires auth)
  // @expose @permission("admin")  static native fn get_by_id(id: int): Identity?
  // @expose @permission("admin")  static native fn get_by_name(name: String): Identity?
  //     (exact name, else the one that reads the same under NFKC + Unicode case folding: `Alice@Corp.com` names
  //      `alice@corp.com`, `Straße` names `strasse`; accents count. null if none, or several read as it.
  //      Every call taking an identity name -- login, create, set_password, set_role, grant, remove, ... -- reads it this way)
  // @expose @permission("admin")  static native fn all(): Array<Identity>
  // @expose @permission("admin")  static native fn create(name: String, role: String): Identity
  //     (on an existing name: takes `role` and is returned; password, grants and open sessions are now *kept* -- fix, upstream `a538bbb66`)
  //     (a new name is the folder files/<name>/: 1-255 UTF-8 bytes, no control/format/invisible/private-use/unassigned char,
  //      none of / \ * ? " < > |, no leading/trailing space, not `.`/`..`/ending in `.`/a Windows device name (con, nul.txt);
  //      `:` (SSO names `<provider>:<sub>`) refused on Windows only; stored NFC; throws if its folder holds files (9.0: an empty folder is removed))
  // @expose @permission("admin")  static native fn create_with_password(name: String, role: String, password: String): Identity
  //     (new; throws if name taken or breaks the new-name rules of `create`, password empty, or role undeclared; never changes an existing identity -- the sign-up call:
  //      a @permission("public") function may forward a visitor's name/password, choosing `role` itself)
  // @expose                       static native fn token(id: int, ttl: duration?, label: String?): String   (9.0: + label; non-admin: self only)
  // @expose                       static native fn tokens(name: String, offset: int, max: int): Array<IdentityToken>   (new; live tokens by id; self or admin)
  // @expose                       static native fn revoke_token(name: String, id: int): bool       (new; the token then runs as anonymous, its SSE streams close)
  // @expose                       static native fn revoke_tokens(name: String, keep_current: bool): int   (new; returns how many)
  // @expose @permission("public") static native fn login(login: String, password: String): String   (case-insensitive login, as get_by_name)
  //                               static native fn sign_in(id: int, ttl: duration?): String   (new; signs the call in as identity `id` without a password and
  //      returns a session token as `login` does: label `login`, `Set-Cookie: greycat=<TOKEN>`; holds for `ttl`, null = server's
  //      `default_validity_duration`. Not exposed, checks no permission -- the @expose'd caller must have authenticated the visitor
  //      (e.g. an emailed link). Throws if no identity has the id, and for the `public` identity)
  //                               static native fn one_shot_token(id: int, ttl: duration, label: String?): String   (for a sign-in link; authenticates no request)
  //                               static native fn peek_token(token: String): IdentityToken?     (reads a one-shot token without spending it; null if invalid/expired/redeemed)
  //                               static native fn redeem_token(token: String): IdentityToken?   (spends it, once; then `sign_in` with its `identity`)
  // @expose                       static native fn logout()   (9.0: revokes the call's token, not just the cookie)
  // @expose @permission("public") static native fn permissions(): Array<String>
  //                               static native fn has_permission(permission: String): bool   (role of the caller)
  //                               static native fn has_grant(owner: String, permission: String): bool   (new; via role, ownership or grant; false if undeclared; throws if no owner)
  // @expose                       static native fn set_password(name: String, pass: String): bool   (empty pass removes the password; an empty password never signs in)
  // @expose                       static native fn set_grants(name: String, grants: Array<IdentityGrant>)   (replaces all; throws on an undeclared permission)
  // @expose                       static native fn grants(name: String, offset: int, max: int): Array<IdentityGrant>      (new; identity grantees by id, then holder grants)
  // @expose                       static native fn granted_to(name: String, offset: int, max: int): Array<IdentityGrant>  (new; owners granting to `name` itself)
  // @expose                       static native fn grant_of(name: String, target: String): Array<String>   (new; permissions target holds on name's things via grants)
  // @expose @permission("admin")  static native fn set_role(name: String, role: String): bool
  // @expose @permission("admin")  static native fn remove(name: String): bool   (new; public/root cannot be removed)
  //     (changed upstream `6070615de`: also drops grants others extend to it; open sessions end at once (token -> anonymous);
  //      id never reused; its tasks are cancelled (but the caller's), streams stop, Task::events close; files/<name>/ is now
  //      *deleted* with its files (a name that isn't one path segment keeps it; throws if deletion fails, identity already gone))
  // @expose @permission("admin")  static native fn repair_names(): Array<String>   (new, upstream a01c7a47a: drops and returns the names whose id is
  //      now another identity's or nobody's, as an old `greycat restore` left; [] when sound, safe to call at every start from `main`)
  // @expose @permission("admin")  static native fn grant(name: String, target: String, permission: String): bool    (9.0 signature; false if already held)
  // @expose @permission("admin")  static native fn revoke(name: String, target: String, permission: String): bool   (9.0 signature; false if not held)
  // @expose @permission("admin")  static native fn grant_permission(name: String, holders: String, permission: String): bool    (new: grant to every role holding `holders`)
  // @expose @permission("admin")  static native fn revoke_permission(name: String, holders: String, permission: String): bool   (new)
  // @expose @permission("admin")  static native fn set_world(name: String, world: String?)        (new; null/"main" = main; not checked against `worlds`)
  // @expose @permission("admin")  static native fn set_worlds(name: String, worlds: Array<String>?)  (new; null lifts the restriction, [] = main only)
  //     (both throw if no such user or world; like create/set_role/remove/grant/revoke, not permission-checked when called from GCL)
}

var me        = Identity::current();
var caller_id = Identity::current_id();   // 0 if unauthenticated
var token     = Identity::login("alice", "secret");
```

**Permissions / roles (`runtime.gcl`).** Permissions: `public`, `admin`, `api` (exposed functions, not webroot files), `world` (create worlds, remove/reset the ones one created), and **new in 9.0** `files:read`, `files:write`, `tasks:read`, `tasks:cancel` (on every identity's files/tasks when the role holds them, else per grant). Roles: `public` = public; `admin` = public, admin, api, world, files:read, files:write, tasks:read, tasks:cancel; `user` = public, api. **Breaking (upstream `a01c7a47a`): the `debug` permission is gone**; what it guarded (`sample` / `info` / `search` of the node types, `node::resolve_all`, `Table::applyMappings`, `Runtime::info` / `root` / `program`) needs `admin`, and a `@role` or `@permission` still naming `debug` fails to build. A caller holding `admin` may call any function over HTTP, exposed or not.

```gcl
Identity::create("team-grid", "public");                     // a group: no password, its folder is shared
Identity::grant("team-grid", "alice", "files:read");
Identity::grant("team-grid", "alice", "files:write");
Identity::grant_permission("team-grid", "api", "files:read"); // every signed-in user / admin
```

#### IdentityGrant & IdentityToken
```gcl
@volatile
type IdentityGrant {
  name: String;                  // grantee identity, or the permission whose holders get it when `holders`;
                                 //   in granted_to: the identity that grants it
  holders: bool?;                // true: `name` is a permission (holder grant); false/null: an identity
  permissions: Array<String>;    // permissions granted on what the owner owns
}
@volatile
type IdentityToken {             // new in 9.0, listed by Identity::tokens
  id: int;                       // for revoke_token
  identity: int;                 // id of the identity it signs in as
  label: String?;                // label given to Identity::token, `login` for a login session, null for none
  created: time; expires: time;
  current: bool;                 // the token of the call reading the list
  one_shot: bool;                // issued by Identity::one_shot_token: authenticates no request, redeemed once
}
```

**License Management removed in 9.0:** `License`, `LicenseType` and `RuntimeInfo.license` are gone (and the C `gc_license__level`).

### OpenAPI Integration

`OpenApi` exposes a single static method that exports exposed functions as an OpenAPI v3 spec.
```gcl
type OpenApi {
  // @expose @permission("public") static native fn v3(): OpenApiV3
}
var spec = OpenApi::v3();
```
**As of 8.4:** with `GREYCAT_OPENAPI` / `--openapi` (default `true`) every `@expose`d function is included, not just `@tag("openapi")` ones (set it `false` to narrow back). Paths — and the `components/schemas` they pull in — are filtered by the **caller's permissions**, like MCP `tools/list`: anonymous callers see only `@permission("public")` functions, `user` sees `api`, `admin` sees everything. `greycat run` has every permission bit, so a build-time spec is complete.

### Model Context Protocol (MCP)

`@expose`d module-level handlers implement an MCP server endpoint. All are `@permission("public")` (no auth required):
```gcl
@expose("initialize")  @permission("public") native fn mcp_initialize(params: McpInitializeParams): McpInitializeResult;
@expose("tools/list")  @permission("public") native fn mcp_tools_list(params: McpToolsListParams?): McpToolsListResult;
@expose("tools/call")  @permission("public") native fn mcp_tools_call(params: McpToolsCallParams): any;
@expose("prompts/list")   @permission("public") native fn mcp_prompts_list(params: McpPromptsListParams?): McpPromptsListResult;
@expose("resources/list") @permission("public") native fn mcp_resources_list(params: McpResourcesListParams?): McpResourcesListResult;
@expose("tasks/get")    @permission("public") native fn mcp_tasks_get(params: McpTasksGetParams): any;
@expose("tasks/result") @permission("public") native fn mcp_tasks_result(params: McpTasksResultParams): McpToolsCallResult;
@expose("tasks/list")   @permission("public") native fn mcp_tasks_list(params: McpTasksListParams?): McpTasksListResult;
@expose("tasks/cancel") @permission("public") native fn mcp_tasks_cancel(params: McpTasksCancelParams): McpTask;
```
Supporting `@volatile` types include: `McpInitializeParams` / `McpInitializeResult`, `McpClientCapabilities` / `McpServerCapabilities` (with prompts/resources/tools/tasks sub-capabilities), `McpImplementation`, `McpTool` (+ `McpToolExecution`), `McpToolsCallResult`, content blocks `McpTextContent` / `McpImageContent` / `McpAudioContent` / `McpResourceContent`, and task types `McpTask` / `McpTaskCreateParams` (**breaking**, upstream `57512d579`: `McpTask.ttl`, `McpTask.pollInterval` and `McpTaskCreateParams.ttl` are `int?` milliseconds, were `duration?`) / the `McpTasks*Params`/`*Result` family. Enums: `McpContentType` (text, image, audio, resource_link, resource), `McpRole` (user, assistant), `McpPriority` (MostImportant(1), LeastImportant(0)), `McpTaskSupport` (forbidden, required, optional), `McpTaskStatus` (working, input_required, completed, failed, cancelled).

## I/O Module (std::io)

### Readers & Writers

`Writer<T>` and `Reader<T>` are `abstract type`s; use a concrete implementation. `Writer` has `write(v: T)` and `flush()`; `Reader` has `read(): T`, `can_read(): bool`, `available(): int` and a public `pos: int?`.

**`for` over a Reader (new, upstream `fe5bb1e21`).** `for (i, rec in reader)` walks a `TextReader`, `CsvReader`, `JsonReader`, `GcbReader` or `GcxReader` (also typed `Reader<T>`) from where it stands: `i` numbers the records from 0, `rec` is what `read()` returns. After a `break`, `read()` goes on past the last bound record; the body can `await`; a range throws. Since upstream `a01c7a47a` it also walks a `NodeReader`, `WorldChangesReader`, `WorldDiffReader` and `FileWalker`. `BinReader` does not iterate: loop on `can_read()`.

#### GcbWriter<T> / GcbReader<T>
GreyCat Binary (ABI-encoded) serialization.
```gcl
var writer = GcbWriter<MyType> { path: "/data/output.gcb" };
writer.write(my_object);
writer.flush();

var reader = GcbReader<MyType> { path: "/data/output.gcb" };
while (reader.can_read()) { process(reader.read()); }
```
The file may come from anyone (upstream `a01c7a47a`): `read` throws on damaged bytes, on a value that does not fit `T` or the types it declares, and on one nested deeper than 512 objects or containers (which `GcbWriter` still writes).

#### GcxWriter<T> / GcxReader<T> (new, upstream `6070615de`)
GreyCat exchange format (`.gcx`): a self-describing binary stream of values that does **not** depend on the ABI, so a program whose types changed, or a tool outside GreyCat, can still read it. Type / field / enum-entry names go once into a dictionary at the end of the file, written by `close()` — **the file is readable only once closed** (a never-closed file is rejected).
```gcl
type GcxWriter<T> {           // not a Writer<T>: no flush()
  // private path: String; private append: bool? (keep an existing closed file's values, write after them); private opened: bool?
  // native fn write(v: T)
  // native fn close()          // writes the dictionary; further writes fail, a second close does nothing
}
type GcxReader<T> extends Reader<T> {   // matches types/fields/enum entries by name to the current program
  // native fn read(): T; native fn can_read(): bool; native fn available(): int
}
var w = GcxWriter<Person> { path: "people.gcx" };
w.write(Person { name: "Ada", age: 36 });
w.close();
var r = GcxReader<Person> { path: "people.gcx" };
while (r.can_read()) { var p = r.read(); }
```
Schema drift: a field the type no longer has is skipped; a field missing from the file reads as null (error if not nullable); an unknown type / enum entry / field / function is an error naming it. A writer whose task was suspended (`await`) refuses further writes rather than restart the file; `GcxReader` resumes at its `pos`. Max nesting 512. Layout: `"GCX\0"` + u16 version `1`, tagged values (tags 0–24: null, false, true, int `vi`, float, char, time, duration, geo, String, Buffer, node kinds 11–15 (node, nodeTime, nodeIndex, nodeList, nodeGeo), enum, object (non-null fields only), Array, Map, Table, Tensor, type, field, function; then 26 nodeSet, 27 nodeIndexSet, 28 nodeTimeSet, 29 nodeGeoSet), then the name dictionary, then u64 dictionary length + `"GCXE"`; node references are raw (meaningful only in the writing store). Full byte layout: upstream `lib/std/gcx.md`.

#### TextWriter<T> / TextReader
UTF-8 text, line oriented. `TextWriter` adds `writeln(v: T)`. `TextReader` reads one line per `read()` (trims trailing `\r` and null bytes; throws when exhausted); `skip_lines_with_prefix(prefix: String): int` moves past the leading lines starting with `prefix` and returns how many.
```gcl
var writer = TextWriter<String> { path: "/logs/output.txt" };
writer.writeln("Line 1");
writer.flush();

var reader = TextReader { path: "/logs/output.txt" };
while (reader.can_read()) { println(reader.read()); }
```

#### BinReader
Typed binary reader (not generic).
```gcl
type BinReader {
  pos: int?;
  // native fns: read_i32(): int, read_i64(): int, read_f32(): float, read_f64(): float,
  //   read_tensor(etype: TensorType, shape: Array<int>): Tensor,
  //   can_read(): bool, available(): int
}
```

### JSON I/O

#### JsonWriter<T> / JsonReader<T>
NDJSON (one JSON value per line). `JsonWriter` adds `writeln(v: T)`.

**`type_tag` (new, upstream `e7630e693`).** `JsonWriter.type_tag: bool?` — when true every object (nested included) is written with `"_type":"<fqn>"`, not only subtypes. `JsonReader.type_tag` / `Json<T>::parse_tagged(data, type_tag)` — read tagged objects as that type where `any` is expected (null: read as `Map`; where a concrete type is expected `_type` is ignored, as are undeclared fields).
```gcl
enum JsonTypeTag {
  lenient;  // never throws on `_type`: an object that does not read as the named type is a Map (`_type` kept)
  strict;   // throws when `_type` is not a string, names a native type/enum, or the object does not parse as it
}
var r = JsonReader<any> { path: "files/root/streams/log.ndjson", type_tag: JsonTypeTag::lenient };
```
```gcl
var writer = JsonWriter<Person> { path: "/data/people.json" };
writer.writeln(person1);
writer.flush();

var reader = JsonReader<Person> { path: "/data/people.json" };
while (reader.can_read()) { process(reader.read()); }
```
**Integer times are microseconds (breaking, upstream `57512d579`).** An integer read into a `time` from JSON or CSV is in microseconds (was milliseconds, so epoch ms now read as January 1970 **without an error**). Set `JsonReader.time_unit: DurationUnit?` / `CsvFormat.time_unit` (any depth, default `DurationUnit::microseconds`), or `@format(DurationUnit::milliseconds)` on the field, which wins. `JsonWriter` / `Json::to_string` / `CsvWriter` write a `time` field whose `@format` names a unit as a number in that unit. **Calls ignore `@format`** (RPC, MCP, task results and events, `greycat run` / `call` arguments): a `time` is ISO 8601 out, ISO 8601 or µs in, a `duration` is µs.

#### Json<T>
Parse / serialize JSON strings.
```gcl
type Json<T> {
  // static native fn parse(data: String): T                                  (now static: `Json<T>::parse(data)`, builds no instance; breaking. Throws past 1024 nested objects / arrays / maps, 512 where `any` is expected)
  // static native fn parse_tagged(data: String, type_tag: JsonTypeTag): T    (replaces the `type_tag` field; see JsonReader::type_tag)
  // static native fn to_string(value: any?): String
}
var obj  = Json<Person>::parse("{\"name\":\"Alice\",\"age\":30}");
var text = Json::to_string(obj);
```

### XML and S3 moved out of std

**Breaking (8.4, upstream `51646da7e`).** `XmlReader<T>` and the S3 client (`S3`, `S3Bucket`, `S3Object`, `S3BasicCredentials`) are no longer part of `std::io`; the C sources, native registrations and `gc_io_xml_reader_t` struct are gone from the runtime.

- **XML** — `XmlReader<T>` moved unchanged (`read` / `can_read` / `available`) into the `xml` library, which also adds a `select` field, an `XmlElement` tree API (`XmlElement::parse(source)` / `XmlElement::load(path)`) and `Xml<T>` (`parse` / `load`). Call sites only need `@library("xml", ...)` in `project.gcl`.
- **S3** — rewritten as the pure-GCL `s3` library (over `http` + `xml`); names do **not** line up, so code must be rewritten: `S3` → `s3::Client`, `S3Bucket` → `s3::Bucket`, credentials → `sigv4::Credentials` (`access_key_id` / `secret_access_key`), `list_objects` takes a request object, `get_object(bucket, key, filepath)` → `get_object_to_file`. Adds multipart upload, presigned URLs, copy, head, batch delete.

### CSV I/O

#### CsvWriter<T> / CsvReader<T>
Auto-generates headers from `T`'s fields when `format.header_lines > 0`. `CsvWriter` also has `write_line(line: String)`. `CsvReader` has `last_line(): String?` and `set_path(path: String)` (re-uses buffers across files).
```gcl
var format = CsvFormat { header_lines: 1, separator: ',', string_delimiter: '"' };

var writer = CsvWriter<Employee> { path: "/data/employees.csv", format: format };
writer.write(emp1);     // headers lazily written on first write
writer.flush();

var reader = CsvReader<Employee> { path: "/data/employees.csv", format: format };
while (reader.can_read()) { process(reader.read()); }
```

#### CsvFormat
```gcl
type CsvFormat {
  header_lines: int?;          // null/0 = none
  separator: char?;
  string_delimiter: char?;     // e.g. '"'
  decimal_separator: char?;
  thousands_separator: char?;
  trim: bool?;                 // default false. 9.0: into a nullable column, an unquoted empty/blank/`null` (any case) field reads as null
                               //   whatever trim says; quoted, it reads as its text (CsvWriter quotes such Strings)
  format: String?;             // date format, default ISO8601 / epoch timestamp in `time_unit`
  time_unit: DurationUnit?;    // new: unit of an epoch timestamp read as a `time`, default microseconds (was ms); a field's
                               //   `@format` wins; readers only (a writer writes ISO8601 a `time` without `@format`)
  tz: TimeZone?;
  strict: bool?;               // strict null checking
  null_in_quotes: bool?;       // a quoted field can still read as null / be inferred through its quotes, default false
  nested: CsvNested?;          // how a nested object maps to columns
  nearest_time: bool?;         // fall back to nearest valid time, default false
}
```

#### CSV Analysis
```gcl
type Csv {
  // @expose static native fn generate(stats: CsvStatistics): String
  // @expose static native fn analyze(paths: Array<String>, config: CsvAnalysisConfig?): CsvStatistics
  // @expose static native fn sample(reader: CsvReader, max_lines: int?): Table
}

var config = CsvAnalysisConfig { row_limit: 1000, enumerable_limit: 50 };
var stats  = Csv::analyze(["/data/sales.csv"], config);   // paths are Array<String>
var type_code = Csv::generate(stats);                     // generated GCL types

var reader = CsvReader<any> { path: "/data/sales.csv" };
var sample = Csv::sample(reader, 100);                     // Table
```
`CsvStatistics` (`header_lines?`, `separator?`, `string_delimiter?`, `decimal_separator?`, `thousands_separator?`, per-`CsvColumnStatistics` `columns`, `line_count`, `fail_count`, `file_count`), `CsvColumnStatistics` (`name?`, `example?`, type counts, `date_format_count`, `enumerable_count`, `profile: Gaussian`), `CsvAnalysisConfig` (`header_lines?`, `separator?`, `string_delimiter?`, `decimal_separator?`, `thousands_separator?`, `row_limit?`, `enumerable_limit?`, `date_check_limit?`, `date_formats?`; static `enumerable_limit_default`/`date_check_limit_default` = 100), and `CsvSharding` (`id`, `column`, `modulo`) round out CSV support.

### File System

#### File
```gcl
type File {
  path: String;
  size: int?;                // null for directories
  last_modification: time?;
  // static native fns: baseDir(): String, userDir(): String,
  //   workingDir(): String   (9.0: gcdata/tasks/<task_id>/work/ -- the awaiting task's for a job, created lazily, NOT served
  //                           over HTTP, removed --task_retention (24h) after the task ends; userDir() outside a task),
  //   open(path): File?, delete(path): bool, rename(old, new): bool, copy(src, target): bool,
  //   mkdir(path): bool, ls(path, ends_with: String?, recursive: bool): Array<File>,
  //   chmod(path, mode: String, recursive: bool): bool   (octal digits, eg. "640", "2750"; throws on Windows),
  //   chgrp(path, group: String, recursive: bool): bool  (call before chmod; throws on Windows)
  // native fns: isDir(): bool, name(): String, extension(): String?, sha256(): String?
}

var csv_files = File::ls("/data", ".csv", true);   // recursive
var file = File::open("/data/input.txt")!!;
println("Size: ${file.size}, ext: ${file.extension()!!}, sha: ${file.sha256()!!}");
File::copy("/data/src.txt", "/data/dst.txt");
File::mkdir("/data/archive");
```

#### FileWalker
```gcl
type FileWalker {
  private path: String;   // set in the literal, not readable afterwards
  pos: int?;              // entries already read; a restored walker (suspend/resume) lists again and skips them
  // native fn can_read(): bool   // throws when `path` is not a folder that can be listed
  // native fn read(): File       // next file or folder; a folder's path ends with `/`, its size is null; throws past the end
}
for (_, f in FileWalker { path: "/data" }) {   // binds the entry number from 0 and its File; the body can await
  if (!f.isDir()) { println(f.path); }
}
```
One folder, not recursive, no particular order. **Breaking (upstream `a01c7a47a`):** `isEmpty()` / `next(): File?` were replaced by `can_read()` / `read(): File`.

### HTTP Client

**Moved out of std (breaking).** `Http<T>` and its client types `HttpRequest` / `HttpResponse<T>` / `HttpMethod` are no longer part of `std::io`; they live in the separate `http` library (`greycat install http`, `@library("http", ...)` in `project.gcl`), documented there. Only `Url` stays in `std::io`. The server-side `runtime::HttpRequest` / `runtime::HttpResponse` (see [Current HTTP Request](#current-http-request)) are different types.

#### Url
```gcl
type Url {
  protocol: String?; host: String?; port: int?; path: String?;
  user: String?; password: String?; params: Map<String, String>?; hash: String?;
  // static native fn parse(url: String): Url
  // static native fn encode(value: any): String   // x-www-form-urlencoded
}
var url = Url::parse("https://api.example.com:8080/users?active=true#top");
println("${url.protocol} ${url.host} ${url.port} ${url.path}");
```

### Email

#### Email & Smtp
There is **no** `attachments` field on `Email`. **Breaking (9.0):** `body`/`body_is_html` were replaced by `text: String?` and `html: String?`; set one or both (`Smtp::send` throws with neither). With both, the mail is `multipart/alternative` (text first) — prefer sending both, as some servers drop HTML-only mail. `from`/`to` accept `a@b.c` or `Name <a@b.c>`.
```gcl
type Email {
  from: String;
  subject: String;
  text: String?;
  html: String?;
  to: Array<String>;
  cc: Array<String>?;
  bcc: Array<String>?;
}

type Smtp {
  host: String;
  port: int;
  mode: SmtpMode?;
  authenticate: SmtpAuth?;
  user: String?;
  pass: String?;
  // native fn send(email: Email)
}

enum SmtpMode { plain(0); ssl_tls(1); starttls(2); }
enum SmtpAuth { none(0); plain(1); login(2); }

var smtp = Smtp {
  host: "smtp.gmail.com", port: 587,
  mode: SmtpMode::starttls, authenticate: SmtpAuth::login,
  user: "sender@example.com", pass: "app_password"
};
smtp.send(Email {
  from: "sender@example.com",
  to: ["recipient@example.com"],
  subject: "Monthly Report",
  text: "Report",
  html: "<h1>Report</h1>"
});
```

### Stream

#### Stream<T> (new in 8.4)
An append-only buffer that absorbs a high-rate, concurrent write stream of `T` values and hands them to GreyCat in batches, at a bounded pace, instead of one graph transaction per write. Records live in `files/<user>/streams/<name>.ndjson` (one JSON line each; `.csv` with `StreamFormat::csv`, one CSV line each, default `CsvFormat`, no header) and survive restarts; the registry is in-memory, so **register again at startup** (re-registering a name whose file already holds records reattaches and fires the callback once). Names are unique per user; `/` separates hierarchy levels (empty, `.`, `..` segments, leading/trailing `/`, and `\` are rejected). The consumer owns its checkpoint: persist the offset next to the data it produced, and keep the callback idempotent (a re-run may see already-processed values). C API: `gc/stream.h` (see the C-API skill's api_runtime_storage.md).
```gcl
enum StreamFormat { ndjson, csv, }
type StreamOptions {
  format: StreamFormat?;   // ndjson when null
  flush_size: int?;        // buffered bytes that trigger a write to the file; 64KB when null, 0 = write each value at once
  flush_step: duration?;   // longest time a value stays buffered; 1s when null
}
type Stream<T> {
  native fn last_written_pos(): int;       // writes the buffer to the file, then returns the offset just past the last value
  native fn name(): String;
  native static fn new(name: String, callback: function, max_dephasing: duration, options: StreamOptions?): Stream<T>;   // T from the call: Stream<Event>::new(...); throws on negative flush_size/flush_step
  native static fn get(name: String): Stream<T>;   // Stream<Event>::get(name); T must match registration; a bare `Stream` raises
  native fn format(): StreamFormat;
  native fn bind_reader(reader: Reader<T>, from: int): Reader<T>;   // used by reader(); throws if reader is not of the stream's format
  fn reader(from: int): Reader<T>;         // JsonReader<T> (ndjson) or CsvReader<T> (csv) over [from, last_written_pos() at call time)
  native fn write(value: T);               // appends to the buffer; concurrent-safe; an object must be exactly T (no subtype)
  native fn flush();                       // writes the buffer and fsyncs: the durability point; throws on failure or on values dropped since the last flush
}
```
- **Breaking (8.4, upstream `8e00f444a`): every stream buffers its writes and `durable: bool` is gone** — the 4th `new` param is now `options: StreamOptions?` (`Stream<Event>::new(name, cb, 500ms, null)` takes every default). Values reach the file once `flush_size` bytes are pending, at the latest `flush_step` after the first, on `reader()` / `last_written_pos()` / `flush()`, on a `GET`/`HEAD` of the file through `/files` (so `Range: bytes=<offset>-` polling sees every value written so far), and at a clean shutdown. A killed/crashed process loses buffered values; a machine crash loses unsynced ones. **Call `flush()` before persisting a drain offset** when the stream must survive a machine crash (a file cut back below a persisted offset makes the next drain skip values). A failed write is logged (not thrown), the file is cut back to its last complete record, and the next `flush()` throws.
- **`reader()` return type changed:** `Reader<T>` (a `JsonReader<T>` or `CsvReader<T>`), not `JsonReader<T>`; `new` / `get` return a specialized `Stream<T>` (upstream `45bb8756f` / `5c6d34997`).
- `callback` fires at most `max_dephasing` after values reach the file (one callback per burst); it must be a top-level function — lambdas don't capture their environment.

```gcl
type Event { id: int; payload: String; }
type IngestState { pos: int; }
var ingest: node<IngestState?>;

fn on_events() {
  var s = Stream<Event>::get("ingest/events");
  var state = ingest.resolve();
  if (state == null) { state = IngestState { pos: 0 }; ingest.set(state); }   // store it once; later field writes persist
  var end = s.last_written_pos();          // capture before draining
  var r = s.reader(state.pos);
  while (r.can_read()) { handle(r.read()); }
  s.flush();                               // only if the offset must survive a machine crash
  state.pos = end;
}

fn start() {
  var s = Stream<Event>::new("ingest/events", on_events, 500ms, null);   // or StreamOptions { format: StreamFormat::csv, flush_size: 0 }
  s.write(Event { id: 1, payload: "hello" });
}
```

## Util Module (std::util)

### Collections

#### Queue<T>
Optionally bounded FIFO (`capacity` is private; drops the front element when full).
```gcl
// native fns: push(value), pop(): T?, front(): T? (oldest), back(): T? (newest), clear()
var q = Queue<String> {};
q.push("first");
var item = q.pop();
```

#### Stack<T>
LIFO.
```gcl
// native fns: push(value), pop(): T?, first(): T? (top), last(): T? (bottom), clear()
var s = Stack<int> {};
s.push(10); s.push(20);
var top = s.pop();        // 20
```

#### SlidingWindow<T>
Fixed-count window with streaming stats.
```gcl
type SlidingWindow<T> {
  span: int;              // max number of elements
  sum: float?; sumsq: float?;
  // native fns: add(value), clear(), median(): float?, min(): T?, max(): T?,
  //   std(): float?, avg(): float?, size(): int
}
var w = SlidingWindow<float> { span: 100 };
w.add(10.5);
var avg = w.avg()!!;
```

#### TimeWindow<T>
Window bounded by a `duration` span; values older than `span` from the latest timepoint expire.
```gcl
type TimeWindow<T> {
  span: duration;
  sum: float?; sumsq: float?;
  // native fns: add(t: time, value), update(t: time), clear(),
  //   min(): Tuple<time, T>?, max(): Tuple<time, T>?, median(): float?,
  //   std(): float?, avg(): float?, size(): int
}
var tw = TimeWindow<float> { span: 5min };
tw.add(time::now(), temperature);
var avg = tw.avg();
```

### Statistics

#### Gaussian<T>
Live (streaming) distribution.
```gcl
type Gaussian<T> {
  sum: float?; sumsq: float?; count: int?;
  min: T?; max: T?;
  // native fns: add(value: T?): bool, addx(value: T?, count: int): bool,
  //   add_gaussian(value: Gaussian<T>): bool,
  //   std(): T?, avg(): T?, normalize(value): float?, inverse_normalize(value: float): T,
  //   standardize(value): float, inverse_standardize(value: float): T,
  //   confidence(value): float, pdf(value): float, cdf(value): float
}
var g = Gaussian<float> {};
g.add(10.0); g.add(20.0); g.add(30.0);
var avg = g.avg()!!;             // 20.0
var z   = g.standardize(25.0);
```

#### Histogram<T> & HistogramStats<T>
```gcl
type Histogram<T> {
  quantizer: Quantizer<T>;
  bins: Array<int?>?;
  nb_rejected: int?; nb_accepted: int?;
  min: T?; max: T?; sum: float?; sumsq: float?;
  // native fns: add(value), addx(value, count), stats(): HistogramStats<T>?,
  //   percentile(ratio: float): T?, ratio_under(value): float,
  //   get_bins(): Array<HistogramBin<T>>
}
type HistogramBin<T> {
  bin: QuantizerSlotBound<T>;
  count: int; ratio: float;
  cumulative_count: int; cumulative_ratio: float;
}
// HistogramStats<T> exposes min/max, whisker_low/high, percentile1..99, sum, avg, std, size

var h = Histogram<float> { quantizer: LinearQuantizer<float> { min: 0.0, max: 100.0, bins: 20 } };
for (_, score in test_scores) { h.add(score); }
var p90      = h.percentile(0.9);
var below_60 = h.ratio_under(60.0);
var stats    = h.stats();
```

#### GaussianProfile<T>
Per-quantizer-slot gaussian statistics.
```gcl
type GaussianProfile<T> {
  quantizer: Quantizer<T>;
  value_min: float?; nb_rejected: int?;
  // native fns: add(key: T, value: float), avg(key): float, std(key): float,
  //   sum(key): float, count(key): int
}
type GaussianProfileSlot { sum: int; sumsq: int; count: int; }   // per-slot accumulator
var profile = GaussianProfile<int> { quantizer: LinearQuantizer<int> { min: 0, max: 100, bins: 10 } };
profile.add(age, salary);
var avg_salary = profile.avg(age);
```

### Quantizers

`Quantizer<T>` is an `abstract type` with `size(): int`, `quantize(value: T): int`, `bounds(slot: int): QuantizerSlotBound<T>`.
```gcl
type QuantizerSlotBound<T> { min: T; max: T; center: T; }
```

#### LinearQuantizer<T> / LogQuantizer<T>
Uniform / logarithmic bins. Fields: `min`, `max`, `bins`, `open: bool?`.
```gcl
var linear = LinearQuantizer<float> { min: 0.0, max: 100.0, bins: 10 };
var bin    = linear.quantize(25.0);        // 2
var bounds = linear.bounds(2);             // QuantizerSlotBound

var logq = LogQuantizer<float> { min: 1.0, max: 1000.0, bins: 10 };
```

#### CustomQuantizer<T>
Bins defined by step boundaries. Fields: `min`, `max`, `step_starts: Array<T>`, `open: bool?`.
```gcl
var age_bins = CustomQuantizer<int> { min: 0, max: 100, step_starts: [0, 18, 25, 40, 65] };
var group    = age_bins.quantize(32);
```

#### MultiQuantizer<T>
Combines several quantizers into one multidimensional index. `quantizers: Array<Quantizer<T>>`; adds `slot_vector(slot: int): Array<int>`.
```gcl
var multi = MultiQuantizer<float> {
  quantizers: [
    LinearQuantizer<float> { min: 0.0, max: 100.0, bins: 5 },
    LogQuantizer<float>    { min: 1000.0, max: 200000.0, bins: 8 },
    LinearQuantizer<float> { min: 0.0, max: 100.0, bins: 10 }
  ]
};
var slot   = multi.quantize([35.0, 45000.0, 87.5]);
var vector = multi.slot_vector(slot);
```

### Utilities

#### Random
Seedable PRNG (xorshift64*).
```gcl
type Random {
  seed: int?;
  // native fns: char(): char, uniform(min: int, max: int): int,
  //   uniformf(min: float, max: float): float, uniformGeo(min: geo, max: geo): geo,
  //   normal(avg, std): float, gaussian(profile: Gaussian): float,
  //   fill<T>(target: any, nb: int, min: T, max: T),
  //   uuid(): String  (UUID v4, reproducible), uuid_v7(): String (UUID v7, reproducible tail)
}
var rng  = Random { seed: 12345 };
var dice = rng.uniform(1, 7);            // 1..6
var prob = rng.uniformf(0.0, 1.0);
var id   = rng.uuid();                   // seedable UUID v4 (NOT crypto-secure)
```

#### Assert
```gcl
// static native fns: equals(a: any?, b: any?), equalsd(a: float, b: float, epsilon: float),
//   equalst(a: Tensor, b: Tensor, epsilon: float) (same type+shape, |diff| <= epsilon, modulus for complex; negative epsilon: type/shape only), isTrue(v: bool), isFalse(v: bool),
//   isNull(v: any?), isNotNull(v: any?)
Assert::equals(actual, expected);
Assert::equalsd(pi, 3.14159, 0.001);
Assert::isNotNull(value);
```

#### ProgressTracker
Reports overall performance (speed, ETA) measured since `start`, plus a `speed_smoothed` that reacts to the recent pace between updates.
```gcl
type ProgressTracker {
  static DEFAULT_SMOOTHING: float = 0.1;  // used when `smoothing` is null; lower = steadier ETA

  start: time;
  total: int?;             // max expected count
  counter: int?;           // current step count, as last set by update() (absolute, not a running sum)
  duration: duration?;     // overall duration since `start`
  progress: float?;        // 0.0 .. 1.0
  speed: float?;           // overall speed since `start`, in counter per second
  remaining: duration?;    // estimated from speed_smoothed
  speed_smoothed: float?;  // EMA of the per-update (lap) speed, counter per second
  smoothing: float?;       // EMA weight in [0.0, 1.0] for the latest lap (0=overall avg, 1=last lap only);
                           // DEFAULT_SMOOTHING is used when null
  // native fn update(nb: int)   -- sets the counter to `nb` (absolute, NOT incremental);
                                  // recomputes duration/speed/speed_smoothed/progress/remaining
}
var tracker = ProgressTracker { start: time::now(), total: 10000 };
tracker.update(2500);       // sets counter to 2500 (not +2500)
println("Progress: ${tracker.progress}");      // 0.25
```

#### Crypto
```gcl
type Crypto {
  // static native fns:
  //   sha1(content): String, sha1hex(content): String,
  //   sha256(content): String, sha256hex(content): String,
  //   sha256_sign_pkcs1(input, key_path): String, sha256_sign_pkcs1_hex(input, key_path): String,
  //   sha256_hmac_hex(input, key): String,
  //   equals_constant_time(a: String, b: String): bool,   // new in 8.4: timing-safe compare (lengths compared directly)
  //   base64_encode/decode(v): String, base64url_encode/decode(v): String,
  //   hex_encode/decode(v): String, url_encode/decode(v): String
}
var digest = Crypto::sha256hex("sensitive data");
var b64    = Crypto::base64_encode("hello");
var mac    = Crypto::sha256_hmac_hex(payload, secret_key);
var ok     = Crypto::equals_constant_time(received_mac, mac);   // never use == for signature checks
var sig    = Crypto::sha256_sign_pkcs1("data", "/keys/private.pem");
```

#### Uuid
Cryptographically strong UUID generator (CTR_DRBG seeded from system entropy; not reproducible). Use this for security tokens and database keys; use `Random.uuid()` / `Random.uuid_v7()` for deterministic/seedable values.
```gcl
type Uuid {
  // static native fn v4(): String   // 122 bits CSPRNG, canonical 8-4-4-4-12
  // static native fn v7(): String   // time-sortable: 48-bit ms ts + counter + CSPRNG
}
var token = Uuid::v4();
var key   = Uuid::v7();
```

## Usage Guidelines

(Module purposes and the types each provides are summarized in the [Overview](#overview).)

### Best Practices

1. **Resource Management**: Always call `flush()` on writers before opening a reader on the same path.
2. **Error Handling**: Check nullable (`?`) return values before use.
3. **Scheduling**: Pick the right periodicity — `FixedPeriodicity` for intervals, `DailyPeriodicity`/`WeeklyPeriodicity`/`MonthlyPeriodicity`/`YearlyPeriodicity` for calendar timing.
4. **CSV Analysis**: Use `Csv::analyze(paths, config)` (paths is `Array<String>`) to understand structure before processing large files.
5. **Statistics**: `Gaussian` for running stats, `Histogram` for distributions, `GaussianProfile` for per-bin stats.
6. **File Discovery**: Use `File::ls(path, ends_with, recursive)` to filter by extension.
7. **HTTP**: Build headers as a `Map<String, String>` and pass them to `get`/`post`/`put` or use `send(HttpRequest)` for full control over method/timeout.
8. **Security**: Prefer `Uuid::v4()`/`v7()` for tokens and DB keys; reserve `Random.uuid()` for reproducible test data.

### Common Patterns

#### Scheduled Data Processing
```gcl
fn process_daily_data() {
  var files = File::ls("/data/incoming", ".csv", false);
  for (_, file in files) {
    var reader = CsvReader<Record> { path: file.path };
    while (reader.can_read()) { process_record(reader.read()); }
    File::rename(file.path, "/data/processed/${file.name()}");
  }
}

Scheduler::add(process_daily_data, DailyPeriodicity { hour: 1, minute: 0 }, null);
```

#### Streaming Statistics
```gcl
var window = SlidingWindow<float> { span: 1000 };

fn process_sensor_data(readings: Array<float>) {
  for (_, value in readings) {
    window.add(value);
    if (window.size() >= 100) {
      var avg = window.avg()!!;
      var std = window.std()!!;
      if (value > avg + 3.0 * std) { warn("Anomaly detected: ${value}"); }
    }
  }
}
```

#### HTTP API Integration
```gcl
fn fetch_and_store_data(api_key: String) {
  var headers = Map<String, String> {};
  headers.set("Authorization", "Bearer ${api_key}");
  // needs @library("http", ...); Http<T>.get returns T directly (non-nullable); a failed request throws rather than returning null
  var response = Http<Array<Record>> {}.get("https://api.example.com/data", headers);
  var writer = JsonWriter<Record> { path: "/data/cache.json" };
  for (_, record in response) { writer.writeln(record); }
  writer.flush();
}
```
