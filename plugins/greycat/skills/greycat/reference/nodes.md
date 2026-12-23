# Node collections

Reach here when code stores values in the graph through a `node`, `nodeTime`, `nodeList`, `nodeIndex` or `nodeGeo`,
reads them back by key, time, position or point, loops over them, or samples any node type for a chart. The types that
hold sets of distinct values, `nodeSet`, `nodeIndexSet`, `nodeTimeSet` and `nodeGeoSet`, are in
[node-sets.md](node-sets.md).

## Contents

- Live nodes and writes inside a loop
- node<T>
- nodeTime<T>
- nodeList<T>
- nodeIndex<K, V>
- nodeGeo<T>
- Cursors
- Sampling node tags

## Live nodes and writes inside a loop

These types persist across worker restarts. They are the bridge between in-memory logic and the GreyCat graph database.

A value fetched from the graph (`idx.get(k)`, `n.resolve()`, a `for ... in nodeIndex` loop) is a **live node**: mutate its fields in place and the change persists on commit; do NOT `set` it back, which re-attaches an already-attached node and throws `object is already attached to another node`. `set` is for inserting a brand-new node. See [idioms.md](idioms.md), "Working with the graph".

While a `for` loop walks a `nodeTime`, `nodeList`, `nodeIndex`, `nodeSet`, `nodeIndexSet`, `nodeTimeSet`, `nodeGeo` or `nodeGeoSet`, it can set a new value at a key the node already holds. Adding or removing a key of that node (`setAt`, `set` or `add` with a new key or value, `setAll`, `remove`, `removeAt`, `removeKey`, `removeAll`) throws `concurrent modification`, and so it does while a [cursor](#cursors) over the node stands on one of its entries. A node that holds a single value is the exception: the loop reads that value before its body runs, so the body can change the node. Collect the keys to add or remove, and change the node after the loop; other nodes can change inside it.

## node<T>

Singleton, lazily resolved.

```gcl
var n: node<User> = ...;
n.resolve();                       // T — the inner value
n.set(updated_user);               // mutate the pointed-to value
n->name;                           // == n.resolve().name (deref + access)
*n;                                // == n.resolve() — unary `*` is deref-shorthand
```

The `->` operator calls `resolve()` then accesses the result.

A literal that writes no type argument is typed like an `Array` literal: by the slot it is stored into, else by its value. The node then refuses a value of another type.

```gcl
var a = node { 3.14 };             // node<float>
a.set("x");                        // ERROR: a String is no float
var b: node<float?> = node { 3.14 };
b.set(null);                       // ok, the slot made it a node<float?>
var c = node<any?> { 3.14 };
c.set("x");                        // ok
```

`node { null }`, and a value whose type the compiler does not know, build the untyped `node`, which takes any value.

## nodeTime<T>

Time-series of `T` values keyed by `time`.

```gcl
var s: nodeTime<float> = /* ... */;
s.setAt(time::now(), 1.0);
s.setAll(time::now(), [1.0, 2.0, 3.0], 1s);
s.getAt(t);                        // exact-match read; null if no entry
s.containsKey(t);                  // true when t holds a value, null included
s.resolveAt(t);                    // closest-prior read
s.resolveTimeAt(t);                // the actual timestamp resolved to
s.firstTime();   s.first();
s.lastTime();    s.last();
s.prev(t);   s.next(t);
s.size();
s.rangeSize(from, to);
s.removeAt(t);   s.removeAll();

// Iteration with time-window query
for (t, v in s[from..to]) {} // from/to included
for (t, v in s[from..to[) {} // to excluded
for (t, v in s]from..to]) {} // from excluded
for (t, v in s]from..to[) {} // from/to execluded
```

`for-in` walks its entries, and `->` reads the last value.

## nodeList<T>

A list of values read and removed by position: every index is a position `0..size()-1`, and the values after a removed one shift down. There is no `set`: `greycat lint` reports a call to it as `unknown-member`, and `greycat build` still accepts it, so it fails only when it runs, with `type nodeList has no function named set`. Change an object value in place, or `remove` and `add`.

```gcl
var l = nodeList<float> {};
l.add(1.0);                        // append at position size()
l.add(2.0);
l.get(1);                          // 2.0; null outside 0..size()-1
l.resolve(5);                      // the last value past the end, null below 0
l.firstIndex();  l.first();        // 0, null when empty
l.lastIndex();   l.last();         // size() - 1, null when empty
l.rangeSize(0, 1);                 // positions in the range; reversed bounds are swapped, the range is clamped to the list
l.remove(0);                       // true; later values shift down, false outside the list
for (i, v in l[0..1]) { /* i counts positions; ]a..b], [a..b[ and descending l]4..2] too */ }
```

A list written by an earlier version with sparse keys (from `set`) reads by position: `get(0)` is the first stored value.

A position is not an id: it changes when an earlier value is removed. Code that keeps an index elsewhere uses a `nodeIndex<int, T>` with a counter it owns.

Two tasks appending to one list both keep their values, in merge order, and removals and appends do not conflict: the conflicts left are in [tasks.md](tasks.md#concurrent-appends-to-a-nodelist).

## nodeIndex<K, V>

Sorted index with O(log n) keyed access.

```gcl
var idx: nodeIndex<String, User> = /* ... */;
idx.set("alice", User { /* ... */ });
idx.get("alice");                  // User?
idx.containsKey("alice");          // true when the key holds a value, null included
idx.search("alice", 10);           // closest-neighbor search
idx.remove("alice");
idx.size();
for (k, v in idx) { /* ... */ }
```

`null` is never a key, whatever `K` is: `set(null, v)` throws `null is an invalid nodeIndex key`, as a `Map` key does, and
`get(null)`, `containsKey(null)` and `remove(null)` find nothing. Give an absent key a value of its own, such as `-1` or
`""`.

A node stored as a value (`nodeIndex<String, nodeIndex<String, bool>>`) is replaced as a whole by `set`, not merged: what a concurrent task writes into the node it replaces stays in that node, which the index no longer reaches. Update the inner node in place instead, as [tasks.md](tasks.md#merge-conflicts-on-shared-nodes) shows.

## nodeGeo<T>

Spatial index keyed by `geo`.

```gcl
var g: nodeGeo<Station> = /* ... */;
g.set(geo { 49.6, 6.1 }, station);
g.get(geo { 49.6, 6.1 });
g.containsKey(geo { 49.6, 6.1 });  // true when the point holds a value, null included
g.resolve(geo { 49.7, 6.0 });      // this point, else the one before it in curve order, not the nearest
g.resolveEntry(geo { 49.7, 6.0 }); // Tuple<geo, Station>?: the point resolve lands on, and its value
g.rangeSize(geo { 49, 6 }, geo { 50, 7 });
for (pos, station in g[geo { 49, 6 }..geo { 50, 7 }]) { /* every key of the box, in curve order */ }
```

A range `g[a..b]` is the box spanned by `a` and `b` (any two opposite corners): it yields exactly the keys inside, in curve order, and `rangeSize` counts the same keys. Walking from the higher code, `g[b..a]`, runs the box backwards. No `GeoBox.contains` filter is needed on the keys.

`firstIndex()` and `lastIndex()` are the first and last keys in curve order, the ones a loop reads first and last.
They are not the most south-western and north-eastern keys: the curve interleaves latitude and longitude, so a key
further south or west can come after the first one. `nodeGeo::info` reports them as its `from` and `to`, so sampling
the box they span can leave keys out. Sample with `null` corners to cover every key.

## Cursors

`cursor()` on a `nodeTime`, `nodeTimeSet`, `nodeList`, `nodeIndex`, `nodeSet`, `nodeIndexSet`, `nodeGeo` or
`nodeGeoSet` returns a `@volatile` cursor (`nodeTimeCursor<T>`, `nodeListCursor<T>`, `nodeIndexCursor<K, V>`, ...) that
walks the node one entry at a time, in the order of a `for` loop over it, and can step backward, through the same
entries in the reverse order. A set type stops once per key and value pair.

```gcl
fn pairs_from(events: nodeTimeSet<String>, from: time): Array<String> {
    var out = Array<String> {};
    var c = events.cursor();
    c.greaterOrEq(from);
    for (t, v in c) {
        out.add("${t} ${v}");
    }
    return out;
}
```

- A new cursor stands nowhere. `first()`, `last()`, `lessOrEq(k)` (the last entry at or before `k`), `greaterOrEq(k)`
  (the first at or after `k`) and, on a `nodeListCursor`, `seek(index)` place it, reading the node again.
- `next()`, `previous()` and `skip_values(nb)` move it. Past either end `isValid()` is false, `current()` and
  `currentKey()` are `null`, and moves do nothing until a placing call. `skip_values` throws on a negative `nb`.
- `currentKey()` is the time, point or key, the 0-based position on a `nodeList`, the value itself on a `nodeSet`.
- `nodeTimeCursor` also has `skip_duration(d)`, which moves `d` later and interpolates `int`, `float`, `time` and
  `duration` values.
- `lessOrEq` and `greaterOrEq` follow the walk order. Keys of a type without one (`String`, objects) are walked in
  hash order, and seeking on them throws `ordered seek is not supported on hashed keys`. `float` keys are walked in the
  order of their bits, negative floats after positive ones and in reverse, and seeking on them throws
  `ordered seek is not supported on float keys`. A `nodeGeo` walks its points along its Z-order curve.
- While a cursor stands on an entry, the node refuses new or removed keys, as inside a `for` loop: see
  [Live nodes and writes inside a loop](#live-nodes-and-writes-inside-a-loop).
- A `for` loop over a cursor binds what a loop over its node binds, from the entry the cursor stands on forward. A new
  cursor starts at the first entry, and a cursor that stands nowhere, past an end or sought beyond the last key, runs
  no turn. The loop moves the cursor: after it, the cursor stands past the end, or on the entry it bound last when
  `break`, `return` or `throw` left it, where the next loop over it starts again. A body that moves the cursor moves
  the loop. A range (`c[a..b]`) throws `bounded iteration is not supported on a cursor`. An `await` in the body throws,
  as in any loop over a node: collect the entries into an `Array` first.

A `for` loop over a cursor is about three times faster than stepping it with `next()`, which makes about three native
calls per entry. It is slower than a `for` loop over the node: about 20% on a `nodeIndex` or a `nodeSet`, and 45% on a
`nodeTime` or a `nodeList`. Loop over the node to walk all of it, and over a cursor to start from a key or resume where
a loop stopped; step the cursor to go backward or walk two nodes side by side.

## Sampling node tags

Every node tag exposes a static `sample(...)` that returns a `Table` of values from a range, plus `info(...)` returning a per-node `NodeInfo<K>` for metadata. Signatures differ by tag:

```gcl
nodeTime::sample(refs: Array<nodeTime>, from: time?, to: time?, maxRows: int,
                 mode: SamplingMode, maxDephasing: duration?, tz: TimeZone?): Table
nodeIndex::sample(refs: Array<nodeIndex>, from: any?, maxRows: int, mode: SamplingMode): Table
nodeSet::sample(refs: Array<nodeSet>, from: any?, maxRows: int, mode: SamplingMode): Table   // one column per set
nodeIndexSet::sample(refs: Array<nodeIndexSet>, from: any?, maxRows: int, mode: SamplingMode): Table   // a row per pair
nodeList::sample(refs: Array<nodeList>, from: int?, to: int?, maxRows: int,
                 mode: SamplingMode, maxDephasing: int?): Table
nodeGeo::sample(refs: Array<nodeGeo>, from: geo?, to: geo?, maxRows: int, mode: SamplingMode): Table
nodeTimeSet::sample(refs: Array<nodeTimeSet>, from: time?, to: time?, maxRows: int,
                    mode: SamplingMode, maxDephasing: duration?, tz: TimeZone?): Table   // a row per pair
nodeGeoSet::sample(refs: Array<nodeGeoSet>, from: geo?, to: geo?, maxRows: int, mode: SamplingMode): Table   // a row per pair
```

`SamplingMode` controls how points within the range are picked:

| Mode          | Behavior                                                                                                  |
| ------------- | --------------------------------------------------------------------------------------------------------- |
| `fixed`       | Pick samples at a fixed delta between index values. Can return a large set — bound `from`/`to` carefully.  |
| `fixed_reg`   | Like `fixed`, but linearly regresses numerical values between the nearest stored points to smooth output. |
| `adaptative`  | Variable delta — bound the number of skipped elements between samples. Useful for non-monotonic series.   |
| `dense`       | All elements in range; no down-sampling.                                                                  |

`maxRows` is the upper bound on rows returned regardless of mode. On a `nodeGeo` the range `from..to` is the box of the two corners (a `null` corner is the world's) and no row falls outside it: `dense` and `adaptative` pick among the keys of the box, `fixed` and `fixed_reg` lay `maxRows` grid points over the box, evenly spaced along the curve from the south-west corner, each carrying the value of the stored key before it on the curve when one follows it too. On a `nodeTime` or `nodeList`, `fixed` and `fixed_reg` lay rows at even steps from `from` to `to`, every ref of `refs` sampled at the same keys. Going forward (`from < to`) a row holds the value at or before its key, going backward the value at or after it. A row past the last key going forward, or before the first going backward, is `null`: on a `nodeTime`, it holds that edge value only while it is less than `maxDephasing` away from it (`null` is 0). A `nodeList` sample ignores `maxDephasing`. Its `from` and `to` are positions: without `to` it stops at the last position of the shortest list in `refs`, an empty list there gives an empty table, `fixed_reg` gives the same rows as `fixed` (a list has no gaps), and with no `to` and a `from` past the shortest list's end it walks backward. `nodeList::info` reports the range `0..size()-1`, with a `null` `from` for an empty list.

A `nodeTimeSet` or `nodeGeoSet` sample takes its range and grid as a `nodeTime` or `nodeGeo` sample does, and gives
every value a row of its own, the key repeated for each of its values:

- `dense` and `adaptative`: a key column and a value column per ref, each ref filling its own rows from the first. `dense`
  gives a row per pair of the range, in walk order, at most `maxRows` per ref. `adaptative` numbers the pairs of the
  range from 0 and keeps those at positions 0, k, 2k..., k being `ceil(pairs / maxRows)`, so its rows spread over the
  whole range. A ref with fewer rows leaves `null` cells.
- `fixed` and `fixed_reg`: one key column for the grid, then a value column per ref. A grid point carries the values
  of the key whose value a `nodeTime` or `nodeGeo` sample carries there, and gives as many rows as the most values a
  ref carries; a ref carrying fewer gives `null` in its column for the extra rows. The table holds at most `maxRows`
  rows: it stops before a grid point whose rows would pass `maxRows`, so a grid point is never cut, except a first
  grid point whose rows alone pass it, which gives its first `maxRows` rows. A grid point carrying several values
  takes several rows, so the rows can end before `to`. `fixed_reg` does not interpolate between two sets of values: it
  reads as `fixed`.

A key holding an [empty set](node-sets.md#an-empty-set-at-a-key) has no pair, so `dense` and `adaptative` give it no
row. A grid point of `fixed` that lands on one gives one row, its value `null`, as a grid point no key carries a value
to does.

`info(...)` counts pairs in `size`, with the first and last key in `from` and `to`.
