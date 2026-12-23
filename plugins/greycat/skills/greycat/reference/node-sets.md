# Set node types

Reach here when code stores distinct values in the graph: a set of them (`nodeSet`), or a set under each key
(`nodeIndexSet`), time (`nodeTimeSet`) or point (`nodeGeoSet`). The other node types, the rule on writes inside a loop
and the sampling of every type are in [nodes.md](nodes.md).

## Contents

- Rules the set types share
- Keys past 32 values
- Concurrent writes
- nodeSet<V>
- nodeIndexSet<K, V>
- nodeTimeSet<T>
- An empty set at a key
- nodeGeoSet<T>

## Rules the set types share

Two values are the same when they are deeply equal, the rule of a `nodeIndex` key: an `int`, `String`, enum entry or
other scalar by value, an object by its content, and a `node<T>` by reference. `->` and `*n` throw on all four types.

`nodeIndexSet`, `nodeTimeSet` and `nodeGeoSet` hold **pairs**, a key and one of its values:

- `add(key, value)` is true when the key held no equal value, and keeps the values it holds. There is no `set`: to
  replace them, remove the key, then `add`.
- `size()` and a loop count pairs, not keys. A loop runs once per pair, the values of one key together and in no set
  order: a merge or a removal can change it, and the reads that return an `Array` give the same order.
- An object value edited in place after `add` does not change the pair: `remove(key, old)`, then `add(key, new)`.
- `get(key)` (`getAt(t)` on a `nodeTimeSet`) returns the values of the key as an `Array`, and `null` when the key is not
  there: loop over it with `for (_, v in s.get(key)?)`, which skips a `null`.
- The functions of a whole key end in `Key`: `containsKey(key)` is true while the key holds a value (or an
  [empty set](#an-empty-set-at-a-key)), and `removeKey(key)` removes it with all it holds.
- `null` is never a value, whatever `V` or `T` is: `add(key, null)` throws `null can not be added to a nodeIndexSet`
  (or `nodeTimeSet`, `nodeGeoSet`), `contains(key, null)` is false and `remove(key, null)` does nothing.
- `null` is never a key of a `nodeIndexSet`, whatever `K` is: `add(null, value)` throws `null is an invalid nodeIndexSet
  key`, as a `Map` key does, and the reads and removes of a null key find nothing.

## Keys past 32 values

A key with one value takes the blocks it takes in a `nodeIndex`, `nodeTime` or `nodeGeo`. Up to 32 values, a key keeps
them in a chain that every `add` to the key walks. Its 33rd value spills them into a `nodeSet` of their own, where
`add`, `contains` and `remove` take O(log n). The key keeps that set for the life of the node: removing its values
leaves the set in the store, empty, and a later `add` fills it again. `NodeReader` lists it as a `nodeSet`
([storage.md](storage.md#listing-every-node)).

## Concurrent writes

Tasks that commit to the same set node at once never conflict under the default strategies. The merge applies what each
side added and removed, value by value or pair by pair: one added on either side is present, one removed on either side
is absent, and two values added under one key are both kept. `removeKey` and `removeAll` remove only what their task
saw, so a value another task added at the same time stays. `fusion_by_key_last_win` changes nothing for these
types, and `no_fusion_fail_on_conflict` refuses them like any other structured node
([tasks.md](tasks.md#workers-tasks-and-jobs)).

## nodeSet<V>

Set of unique values, generic over any `V`.

```gcl
var s = nodeSet<String> {};
s.add("red"); // true: "red" was not in the set yet
s.add("red"); // false: the set already holds it
s.contains("red"); // true
s.remove("red");
s.size();
s.removeAll();
// both loop variables bind the value
for (_, v in s) {
    println(v);
}
```

`null` is never an element: `add(null)` throws, `contains(null)` is false and `remove(null)` does nothing. A loop walks
the values in the order of their encoding for a scalar `V` and in hash order otherwise.

## nodeIndexSet<K, V>

A multimap: each key holds a set of distinct values, as a `nodeIndex<K, nodeSet<V>>` would, without a node per key.

```gcl
var idx = nodeIndexSet<String, String> {};
idx.add("fruit", "apple"); // true: a new pair
idx.add("fruit", "pear"); // true: a second value under the key
idx.add("fruit", "apple"); // false: the key holds it already
idx.get("fruit"); // Array<String> {"apple", "pear"}
idx.get("nut"); // null: the key is not there
idx.contains("fruit", "pear"); // true
idx.containsKey("nut"); // false
idx.size(); // 2: pairs, not keys
// one turn per pair, the values of a key one after the other
for (k, v in idx) {
    println("${k} ${v}");
}
idx.remove("fruit", "pear"); // one pair
idx.removeKey("fruit"); // the key and every value it holds
idx.removeAll();
```

Keys compare as `nodeIndex` keys do, and a loop walks them in the order of a `nodeIndex`: by encoding for a scalar key,
by hash otherwise.

## nodeTimeSet<T>

A time series where each time holds a set of distinct values, such as events that happen at the same instant: the set
counterpart of `nodeTime`.

```gcl
var events = nodeTimeSet<String> {};
var t0 = '2026-01-01T00:00:00Z';
events.add(t0, "door"); // true: a new pair
events.add(t0, "alarm"); // true: a second value at the time
events.add(t0, "door"); // false: the time holds it already
events.add(t0 + 1min, "light");
events.getAt(t0); // Array<String> {"door", "alarm"}
events.getAt(t0 + 10s); // null: no value at exactly that time
events.resolveAt(t0 + 10s); // {"door", "alarm"}: the values of the latest time at or before it
events.resolveAt(t0 - 10s); // null: no time at or before it
events.resolveTimeValueAt(t0 + 2min); // (t0 + 1min, {"light"})
events.contains(t0, "alarm"); // true
events.containsKey(t0 + 1min); // true: the time holds a value
events.size(); // 3: pairs, not times
events.rangeSize(t0, t0 + 1min); // 3
events.next(t0); // t0 + 1min: prev and next walk times, not values
// one turn per pair, in time order, the values of a time one after the other
for (t, v in events[t0..t0 + 1min]) {
    println("${t} ${v}");
}
events.remove(t0, "alarm"); // one pair
events.removeKey(t0); // the time and every value it holds
events.removeAll();
```

| Read                                                                                                          | Returns                                                                              |
| ------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| `resolve()` (at the time of the enclosing `at` scope), `resolveAt`, `resolveAtWithin`, `first`, `last`        | Every value of the time it lands on, as an `Array<T>`; `null` when it lands on none  |
| `resolveTimeValueAt`                                                                                          | The same with its time, a `Tuple<time, Array<T>>`                                    |
| `getAt(t)`                                                                                                    | The values at exactly `t`, `null` when `t` is not there                              |
| `resolveTimeAt`, `firstTime`, `lastTime`, `prev`, `next`                                                      | A time, as on a `nodeTime`                                                           |
| `size()`, `rangeSize(from, to)`                                                                               | The pairs a loop over the same range yields, in O(log n)                             |

There is no `setAt` or `setAll`. Every range form of a `nodeTime` works (`[a..b]`, `]a..b]`, `[a..b[`, `]a..b[`,
descending `]b..a]`), in the order of the times, down for a descending range: the exact reverse of the ascending
walk, the values of each time included. A `nodeTimeSet` is not a `nodeTime`:
passed where one is expected, the call fails with
`argument of type 'nodeTimeSet<int>' is not assignable to parameter ...`.

To walk the values of one time without building an Array, loop over the range from that time to itself. It is faster than
`getAt` (about 12% on 3 values per time), and a time with no value gives an empty loop. Keep `getAt` when the values must
leave as an Array, or when the body adds or removes values of the node.

```gcl
for (_, v in events[t0..t0]) {
    println(v); // "door", then "alarm"
}
```

## An empty set at a key

`addKey(key)` gives a time of a `nodeTimeSet`, or a point of a `nodeGeoSet`, an empty set: the reads that resolve a key
land on it and return an empty Array, and not the values of the key before it. Use it to say that nothing holds any
more from that time on. `removeKey` is its opposite.

```gcl
var alarms = nodeTimeSet<String> {};
var t0 = '2026-01-01T00:00:00Z';
alarms.add(t0, "fire");
alarms.addKey(t0 + 1hour); // true: from here on, no alarm
alarms.resolveAt(t0 + 30min); // {"fire"}
alarms.resolveAt(t0 + 2hour); // an empty Array: the time t0 + 1hour holds no value
alarms.resolveTimeAt(t0 + 2hour); // t0 + 1hour
alarms.getAt(t0 + 1hour); // an empty Array, where a time that is not there gives null
alarms.size(); // 1: the empty set is no pair
alarms.removeKey(t0 + 1hour); // the time is gone
// a time that holds values: remove them, then give it an empty set
alarms.removeKey(t0);
alarms.addKey(t0);
```

`addKey` keeps the values the key holds, and returns true when the key had no empty set yet. A key keeps its empty set
when values are added to it or removed from it, so it stays, empty, after its last value goes, until `removeKey` or
`removeAll`. The empty set counts in no size and no loop runs for it. It merges as one more pair: a task giving it and
another adding a value leave both.

## nodeGeoSet<T>

A spatial index where each point holds a set of distinct values, such as the shops of one address: the set counterpart
of `nodeGeo`.

```gcl
var shops = nodeGeoSet<String> {};
var square = geo { 49.6, 6.1 };
shops.add(square, "bakery"); // true: a new pair
shops.add(square, "pharmacy"); // true: a second value at the point
shops.add(geo { 49.61, 6.12 }, "school");
shops.get(square); // Array<String> {"bakery", "pharmacy"}
shops.get(geo { 1.0, 1.0 }); // null: no value at that point
shops.resolve(geo { 49.605, 6.11 }); // {"bakery", "pharmacy"}: the point nodeGeo::resolve lands on
shops.size(); // 3: pairs, not points
shops.rangeSize(geo { 49.0, 6.0 }, geo { 50.0, 7.0 }); // 3
// one turn per pair, in curve order, the values of a point one after the other
for (pos, shop in shops[geo { 49.0, 6.0 }..geo { 50.0, 7.0 }]) {
    println("${pos} ${shop}");
}
shops.search(square, 2); // bakery and pharmacy: one result per value
shops.removeKey(square); // the point and every value it holds
```

- `resolve(index)` returns every value of the point `nodeGeo::resolve` lands on, `first()` and `last()` those of the
  points `firstIndex()` and `lastIndex()` return. The three return `null` when there is no point, and an empty Array
  when the point holds an empty set. There is no `resolveEntry`.
- `size()` takes O(log n). `rangeSize(from, to)` walks the box, as `nodeGeo::rangeSize` does. A loop and the box range
  `g[a..b]` go in the order of a `nodeGeo`. The box walked from its higher code, `g[b..a]`, is the exact reverse of
  `g[a..b]`, the values of each point included.
- `search(center, max)` returns one `SearchResult` per value, nearest first, each counting toward `max`: `max` can stop
  among the values of one point, and the values of two points at the same distance may interleave.
- To walk the values of one point, loop over the box from the point to itself, `shops[square..square]`, with the same
  `geo` value as both corners: about 27% faster than `get` on 3 values per point.
- A `nodeGeoSet` is not a `nodeGeo`, as a `nodeTimeSet` is not a `nodeTime`.
