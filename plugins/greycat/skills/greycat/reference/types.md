# GreyCat type system

Reach for this when reasoning about assignability, nullability, generics, narrowing, casting, or inheritance.

## Contents

- Primitive and value types
- Nullability rules
- Null-flow narrowing (a call ends the narrows on fields)
- Generic types and covariance
- Inheritance and `extends`
- The `is` operator (type test + narrowing)
- The `as` operator (cast)
- The `any` and `null` meta-types
- `typeof` and `type` reflection
- Subtyping summary

## Primitive and value types

| Type       | Description                                                                             |
| ---------- | --------------------------------------------------------------------------------------- |
| `bool`     | `true` / `false`.                                                                       |
| `int`      | 64-bit signed integer (`-2^63` to `2^63 - 1`).                                          |
| `float`    | 64-bit IEEE 754 float.                                                                  |
| `char`     | Single character (any UTF-8 codepoint).                                                 |
| `String`   | Immutable Unicode string. Auto-cloned when reassigned across owners.                    |
| `time`     | Universal instant. Microsecond precision. Literal: `'2025-05-22T16:47:42Z'`, `42_time`. |
| `duration` | Span of time. Built via `60s`, `2hour_30min`, or `duration::new(v, unit)`.              |
| `geo`      | A `(lat, lng)` decimal coordinate. Literal: `geo { 49.6, 6.1 }`.                        |
| `function` | Nominal slot for any function value. Lambdas and fn references flow in; the slot itself loses the signature. See "The `function` type" below. |
| `field`    | Reflective field descriptor (used by `Table`, sort-by-field, etc.).                     |
| `type`     | Reflective type descriptor.                                                             |

Primitives are passed by value. `String` behaves as a value semantically (immutable, auto-cloned on assignment across containers).

A `float` written as text (`println`, `"${x}"`, JSON, CSV) has the shortest digits that read back as the same value, in fixed notation between `1e-9` and `1e9` and in exponent notation past them. To round for display, use `float::to_string`:

```gcl
println(0.1 + 0.2); // 0.30000000000000004
println("${100.0}"); // 100.0
println(4.0e-11); // 4e-11
println(float::to_string(3.14159, '.', null, 2, false)); // 3.14
```

`time`, `duration`, `geo` are **native types with no fields** — they have methods only. `t.format(fmt, tz)` works; `t.year` is not (use `t.toDate(tz).year` instead).

## Nullability rules

Every type reference is non-null by default. Appending `?` makes it nullable.

```gcl
var a: int;              // declared non-null int: reads as null until assigned (not checked)
var b: int?;             // declared nullable; reads as null until assigned
var c: int = null;       // ERROR — null is not assignable to int
var d: int? = null;      // ok
var e: int = (b ?? 0);   // ok — ?? produces non-null int
```

A non-null type `T` is a subtype of `T?` — assigning a non-null value into a nullable slot is implicit. The reverse requires elimination of null:

```gcl
fn need_int(x: int) {}

fn use(maybe: int?) {
    need_int(maybe);       // ERROR — int? not assignable to int
    need_int(maybe!!);     // ok — `!!` forces non-null (runtime throw if null)
    need_int(maybe ?? 0);  // ok — ?? produces int
    if (maybe != null) {
        need_int(maybe);   // ok — narrowed to int in this branch
    }
}
```

### Typed locals

A local declared with a type only takes a value of that type: `var x: T = e;`, `x = e;` and `x ?= e;` fail to compile when `e` is of a type that does not fit `T`, such as `any`, another type, or `null` into a `T`. So does a `T?` value no guard such as `if (x != null)` proves not null, see [nullable values](#nullable-values-into-a-slot) for the ones left to a runtime check. `x ?= e` takes a nullable `e`. The error names the local and its line: `` local `x` is declared `project::User` and cannot hold a `any` (cast it with `as`) ``. Cast with `as T`, which checks the value at runtime, or eliminate the null first. Nodes are not exempt: `var i: int = node { 3 };` does not compile, and `node { 3 } as int` gives the address of the node. A value whose type the compiler does not know, such as one read from a raw `Map`, is checked when the store runs, and raises when it is not a `T` (`null` included). A local declared `T` is a `T` when read and a call is of the return type its function declares, so copying one typed local into another of the same type always compiles.

```gcl
fn load(raw: any, maybe: User?) {
    var a: User = raw; // ERROR — any does not fit User
    var b: User = raw as User; // ok — checked at runtime
    var c: User = maybe; // ERROR — User? does not fit User
    var d: User = maybe!!; // ok
}
```

A value whose type the compiler does not know at that point, such as an element read with `arr[i]`, is stored without a check.

### Typed slots

Every other slot with a declared type refuses at compile time a value proven of a type that does not fit it: a return, an argument of a function or method the compiler resolves (a method of a specialization such as `Array<String>.add` included), a field of an object literal or a field store, an `Array` element written with `xs[i] = v`, and a typed `for` variable. The error points at the value, or at the declaration of a `for` variable, and names the slot: `` return value of type `int` is not assignable to return type `String` of `foo` ``, `` argument of type `int` is not assignable to parameter `s` of type `String` ``, `` value of type `int` is not assignable to field `s` of type `String` ``, `` loop variable `v` is declared `String` and cannot hold a `int` ``. An `int` is not a `float` there either. A typed `for` variable also refuses what a container typed `any`, `Array`, `Array<any?>` or `Map` holds (`any` keys, `any?` elements), since no cast can stand between them: leave the variable untyped and cast it in the body (`var f = v as float;`). Elsewhere a value of type `any` and an argument of a function held in a variable are checked when the code runs.

#### Nullable values into a slot

A value that can be `null` does not compile into a slot that is not nullable: an argument, a return, a field, an element, a value of a literal, a typed local or a typed `for` variable. The value is a call's result (`size(m.get("a"))`), `a ?? b` with a nullable `b`, what a loop over nullable values yields, or a local or parameter not proven non-null there. The error is `` argument of type `Array<int>?` is not assignable to parameter `values` of type `Array<int>` (test it for null, or use `!!` or `??`) ``. Handle the `null` first (`var values = m.get("a"); if (values != null) { size(values); }`), or write `!!` where it cannot be `null`. Do not pass an empty collection as a default (`?? Array<int> {}`), which allocates one for nothing. `greycat build` leaves some nullable values to a check when the code runs: a field, an element `a[i]`, `n->x`, and a local in a function with a `try`. `greycat lint` reports most of those too.

A function, method or lambda whose return type is not nullable must not reach the end of its body, where it would return `null`: it fails to compile with ``type error: `foo` can reach the end of its body, which returns null, and its return type is not nullable: end it with a return or a throw, or make the return type nullable``, pointing at the closing brace. An `if` / `else if` chain over every entry of an enum still reaches it when it has no final `else`, so end the body with a `throw` (or a `return`), or declare the return type `T?`. An `if` / `else` whose branches all return, a final `throw`, and a `while (true)` left only by a `return` or a `throw` do not reach it.

```gcl
type Box<V> {
    v: V;
}

fn label(x: int): String {
    return x * 2; // ERROR: int does not fit String
}

fn main() {
    var b = Box<String> { v: 1 }; // ERROR: int does not fit String
    var xs = Array<String> {};
    xs.add(1); // ERROR: int does not fit String
    for (i: int, v: float in [1, 2]) {} // ERROR: int does not fit float
}
```

### Operations that require non-null receivers

These operators throw at runtime if the receiver is null AND error statically when the lang can't prove non-null:

- `.field`, `.method()` (use `?.` to propagate null)
- `->field`, `->method()` (use `?->` to propagate null)
- `[i]` indexing (use `?[i]` to propagate null)
- arithmetic / comparison / logical operators on the value

`?.`, `?->`, `?[]` propagate null up the chain — the result of the whole expression becomes nullable.

## Null-flow narrowing

The lang tracks null possibility across control flow. After these checks, the value's type is locally narrowed to its non-null counterpart:

```gcl
if (x == null) { /*...*/ } else {   // x: T  here
    use(x);                      // safe
}

if (x != null) {                 // x: T  here
    use(x);
}

if (x == null) {
    return;                      // early return — after this block, x: T
}
use(x);                          // safe

x = something_not_null();        // x: T after this assignment
```

Reassignment to a nullable value re-introduces null possibility. The lang joins narrows across `if`/`else` paths.

### A call ends the narrows on fields

A narrow on a local (`x`) lasts until `x` is assigned. A narrow on a member (`s.user`, `this.x`, `a.b.c`, `a[0]`, `n->f`) lasts only until the next call, whatever the callee: nothing in a signature says what a function writes. This holds for null checks and for `is` alike.

```gcl
type Session {
    user: String?;
}

fn audit(s: Session) {
    s.user = null;
}

fn greet(s: Session) {
    if (s.user != null) {
        println(s.user.size()); // OK: nothing ran since the check
        audit(s);
        println(s.user.size()); // possibly-null: `audit` may have written `s.user`
    }
}

fn greet_local(s: Session) {
    var user = s.user;
    if (user != null) {
        audit(s);
        println(user.size()); // OK: a call cannot write a local
    }
}
```

Read the member into a local, test the local, and use the local. One exception: the fields of an object built in the function with a literal (`var s = Session { user: "ada" };`) keep their narrows across calls, as long as `s` is not passed, stored or returned.

### `??` and `!!`

```gcl
var s: String? = /*...*/;
var len: int = (s ?? "").size();   // ?? produces non-null
var len2: int = s!!.size();        // !! is the unsafe escape — assert non-null
```

`!!` is **postfix**. It compiles to a runtime null-check that throws `` `!!` found null `` on null, then types the expression as non-null.

## Generic types and covariance

Generic parameters use angle brackets and bare identifiers. There are no bounds (`T: SomeBound` is not GreyCat syntax).

```gcl
type Box<T> {
    value: T;
}

fn first<T>(arr: Array<T>): T? {
    if (arr.size() == 0) {
        return null;
    }
    return arr.get(0);
}
```

A call of a generic function builds its `T` literals for the type of the arguments, whether they write `T` (`Array<T> { x }`) or not (`[x]`):

```gcl
fn wrap<T>(x: T): Array<T> {
    return [x];
}

fn main() {
    println(type::of(wrap(42))); // Array<int>
    var n: any? = 42;
    println(type::of(wrap(n))); // Array, since the type of `n` is not known
}
```

`T` is the type the arguments share, nullable when one is `null`. A `typeof T` parameter gives the type it is passed. When no argument tells it, or only a `null` does, `T` is read from the declared type the result goes to: a typed variable, a parameter, the return type or a field. With `fn grouped<T>(): Map<String, Array<T?>>`, `var m: Map<String, Array<float?>> = grouped();` builds a `Map<String, Array<float?>>`, while `var z = grouped();` builds an untyped one. `T` is `any?`, so the literals are untyped, when nothing tells it and in a call through a `function` value. A generic function called from another passes its binding on, so `fn outer<T>(v: T): Array<T> { return wrap(v); }` makes `outer(42)` an `Array<int>`. A call in a cycle of generic calls that binds `T` to more than a parameter passed through, such as `fn e<T>(v: T) { e([v]); }`, is a compile error, since each copy would make one more. Cast the argument `as any?` to leave `T` unbound there (`e([v] as any?)`). A method of a generic type builds its literals for the type arguments of its receiver (`this.items = []` is an `Array<T>`), and so does a method it inherits from a generic type. A generic method (`fn keyed<V>(v: V): Map<T, V>` in a `Box<T>`) binds both: `box.keyed("x")` is a `Map<int, String>` on a `Box<int>`, and so is `Box<int>::of(1, "x")` for a `static fn of<V>(k: T, v: V): Map<T, V>`. Its own parameter needs a receiver of a type the compiler knows, whose type arguments are neither nullable, abstract nor `any`, since a `Box<Animal>` may hold a `Box<Dog>`. Otherwise `V` is `any?`, and on a `Box<int>` held by a receiver typed `any` or `Box<int?>` the call returns a `Map<int, any?>`.

### Covariance

A generic type is **covariant** in its arguments: a `G<A>` is accepted where a `G<B>` is declared when an `A` is accepted where a `B` is. An `Array<Sub>` fits an `Array<Base>`, an `Array<Sub?>` and an `Array<any>`. The reverse is refused (`Array<Base>` into `Array<Sub>`, `Array<int?>` into `Array<int>`), and so are unrelated arguments (`Array<int>` into `Array<float>`).

```gcl
abstract type Base {}

type Sub extends Base {}

type Other extends Base {}

fn count(xs: Array<Base>): int {
    return xs.size();
}

fn replace_first(xs: Array<Base>, x: Base) {
    xs[0] = x;
}

fn main() {
    var subs = Array<Sub> { Sub {} };
    println(count(subs)); // an Array<Sub> is an Array<Base>
    replace_first(subs, Sub {});
    replace_first(subs, Other {}); // throws: `subs` is an Array<Sub>
}
```

A value keeps the arguments it was built with, whatever type it is seen through, and the runtime checks every write against them: the last call throws `wrong type found for parameter value type Other found while Sub expected`. The same holds for a field of a generic type (`cannot assign ... and property v`) and for `null` written through an `Array<Sub?>` view of an `Array<Sub>`. So a function that writes into a generic parameter can throw on a value of a narrower type. `is` follows the same rule, so `xs is Array<Base>` is true for an `Array<Sub>`. To test the exact arguments of a value, compare its type: `type::of(xs) == Array<Base>` is false for an `Array<Sub>`, and `type::of(n) == node<Base>` for a `node<Sub>`.

This holds for **every** generic, including built-ins: `Map<K, V>`, `Tuple<T, U>`, `node<T>`, `nodeIndex<K, V>`, `nodeSet<V>`, `nodeIndexSet<K, V>`, `nodeTime<T>`, `nodeTimeSet<T>`, etc.

A specialization fits its generic declared raw, as an argument too: an `Array<int>` is an `Array`, so a `nodeTime<Array<int>>` is accepted where a `nodeTime<Array>` is.

On nodes, the runtime checks the type a node was created with where GCL code passes, returns or stores one, so a `node<B>` that reaches a `node<A>` parameter through `any` raises `argument of type 'node<B>' is not assignable to parameter 'n' of type 'node<A>'`, and `x as node<A>` raises `casting node<B> to node<A> is not allowed`. A node the task's snapshot does not hold is no `node<T>`: `is` is false and `as` raises `casting core::node to node<A> is not allowed: node <id> is not in the task's snapshot`. That is a node another task created after this one started, as `Task::result` answers it, so use the results of sub-tasks through `await` (see [tasks.md](tasks.md#workers-tasks-and-jobs)). `node<any>` and `node<any?>` take any node of the kind. A node built where `T` is not known, as `node<T> { v }` in a [generic function](#generic-types-and-covariance) called with an `any?`, records no type argument (`is node<Foo>` is false on it) and is accepted as any specialization of its kind. Decoders (`Json`, `CsvReader`, `GcbReader`), `type::field_set` and natives do not check: a field may then hold a node of another type, and `n->` on it raises `the node holds a B, not the A its type declares`. A `for` over a node collection whose declared type gives its elements raises `the nodeList is not the nodeList<A> its type declares` on a collection of another type and on one built where `T` is not known, so write its concrete type (`nodeList<Foo> {}`).

### Literals that write no type argument

A literal that writes no type argument takes them from its values, as `[1, 2]` is an `Array<int>`. A literal of named fields takes each one from the fields whose declared type names it (`T`, `T?`, `Array<T>`), or from the declared type of the slot it is stored into:

```gcl
type Box<T> {
    v: T;
}

fn main() {
    println(type::of(Box { v: 1 })); // Box<int>
    println(type::of(Box { v: [1] })); // Box<Array<int>>
    var b: Box<float> = Box { v: 1.5 };
    println(type::of(b)); // Box<float>, from the slot
    println(type::of(Box { v: null })); // Box, since no value fixes `T`
}
```

Values that share no type give `any`, nullable with a `null` among them. A value of a type the compiler cannot prove, such as an `any?`, leaves the literal raw (`Box { v: x as any? }`). A value is checked against the field type the slot gives, and an `int` literal is not converted: `var b: Box<float> = Box { v: 1 };` does not compile.

The inferred type then refuses values of another type, so `b.v = "x"` throws on a `Box { v: 42 }`. To build a wider one, write its type arguments on the literal or declare them on the slot:

```gcl
var a = Box<any> { v: 42 }; // Box<any>: `a.v = "x"` is fine
var b: Box<any> = Box { v: 42 }; // Box<any>, from the slot
var raw = Box<any?> { v: 42 }; // Box, the raw form
var c: Box<any?> = Box { v: 42 }; // still Box<int>
```

A slot whose type arguments are all `any?` fixes nothing, so the literal keeps the type of its values. Only `Box<any?> { ... }` written on the literal builds the raw `Box`.

### "Raw" forms

Every generic type without explicit generic params is materialized as: `Generic<any?>`

```gcl
static native fn sample(refs: Array<nodeTime>, ...): Table;
//                                  ^^^^^^^^ no <T>
```

This is the **raw form**. A `nodeTime<float>` flows into a raw `nodeTime` slot (parameter or var), but not when nested: `Array<nodeTime<float>>` is not assignable to `Array<nodeTime>`.

## Inheritance and `extends`

```gcl
abstract type Shape {
    name: String;
    abstract fn area(): float;
}

type Circle extends Shape {
    radius: float;
    fn area(): float {
        return 3.14159 * this.radius ^ 2;
    }
}
```

Rules:

- Single inheritance — exactly one `extends` clause, naming exactly one type.
- A chain may be of any depth. Checks against one of a type's nearest 8 ancestors cost the same at any depth; each ancestor past those adds a few nanoseconds to `is`, to a parameter and to an attribute write.
- The parent's attributes are inherited (no need to redeclare).
- A subtype's instance literal (`Circle { name: "c1", radius: 2.0 }`) must initialize every required attribute, including those inherited.
- A `Circle` value is assignable to a `Shape` slot (subtype → supertype is implicit).
- `Shape` → `Circle` requires an explicit `as Circle` and is checked at parse/analysis time only; the runtime does not enforce it.
- `abstract type` cannot be instantiated. Its `abstract fn` declarations have no body and must be implemented by every non-abstract subtype.
- An implementation keeps the signature of the abstract method: the same number of parameters, each of the same type, and a return type that fits the abstract one (the same type, a subtype, or a non-null type for a nullable one). Otherwise the build fails with `override area in type Circle does not keep the signature of area in Shape: ...`, naming what differs. A parameter or return typed by a generic parameter of the abstract type (`T` in `abstract type Box<T>`) is not compared.

### `Object` / root type

There is no explicit `Object` / `Any` root for user types — `any` is the meta-type for "anything." User types form a forest of inheritance trees rooted at types that have no `extends`.

## The `is` operator

`is T` is a runtime type test that **also narrows the value's type** in the truthy branch.

```gcl
fn describe(x: any?) {
    if (x is String) {
        println("string of length ${x.size()}");   // x: String here
    } else if (x is int) {
        println("int = ${x + 1}");                  // x: int here
    } else if (x == null) {
        println("nothing");
    }
}
```

- `is T` accepts the same `T` syntax as a declaration (including generics, nullability, FQN).
- It returns `bool`.
- In the then-branch, the LHS value's type is narrowed to `T`.
- On a generic type, `is` follows the rule of a parameter check: the value is the type itself, a specialization of the raw generic (`Box<String> is Box`), or a specialization whose every argument the tested one accepts: `any` accepts any non-nullable argument, `any?` any argument, anything else must match exactly, nullability included. So `Map<int, String> is Map<int, any>` holds, `Map<int, String?> is Map<int, any>` does not (but `is Map<int, any?>` does), and `Box<String> is Box<int>` is false. Inheritance applies to the parents too: a `type IntBox extends Box<int>` is `Box<int>`, `Box<any>` and `Box`.
- `x is any` is true for every non-null value; `null is any?` is true and `null is any` false.

## The `as` operator

`as T` is a cast, checked at runtime: it throws `casting <type> to T is not allowed` unless the value `is T`, by the rule above. `int` <-> `float` converts. A cast to `any?`, which admits every value, is not checked. `as T` and `is T` with `T` a generic parameter take the type `T` is bound to where the code runs: in the methods of a `Box<int>`, or in a generic function a call binds to `int`, `x as T` casts as `x as int` does and `x is T` is false for a `String`. Where `T` is not bound (a raw `Box`, a call that leaves `T` as `any?`, see [Generic types and covariance](#generic-types-and-covariance)), both take any value.

```gcl
fn handle(raw: any?) {
    var u = raw as User; // throws here if raw is not a User (or is null)
    println(u.name);
}
```

Use `as` to:

- Re-type a value the lang cannot infer.
- Downcast (`Shape` → `Circle`) after a parallel `is` check.

The lang rejects `as` casts between unrelated types. Use `is` first when a mismatch is a case to handle rather than an error.

## The `function` type

Function-valued expressions carry a structural signature; the nominal `function` type is the slot they flow into.

```gcl
var f = fn(a: int, b: int): int { return a + b; };  // f: fn(int, int): int
var g = Runtime::on_files_put;                       // g: fn(function?)
f(3.14, 42);  // ERROR: float not assignable to int
```

The signature is displayed using fn-decl syntax — `fn(P)` for no declared return, `fn(P): R` when present. Body inference fills in `R` when every reachable `return` agrees on a single `T` or `T?`.

Carrying the signature applies to:

- Lambda expressions (`fn (...) { ... }`)
- Top-level fn references (`fetch_stuff`, `module::fetch_stuff`)
- `static` method references (`Foo::create`, `module::Foo::create`)

Generic fns (`fn<T>(...)`) in value position fall back to the opaque `function` — no GCL-expressible shape exists for `T` outside the call site.

Once a value flows into a `function`-typed slot (e.g. a `function` parameter), the signature is gone. Calls through such values are runtime-checked:

```gcl
fn run(callback: function) {
    callback(); // lang accepts; runtime throws if `callback` expects args
}
```

The wrapper rule allows `Lambda → function` freely; the reverse (`function → fn(specific)`) requires a cast.

**Instance method references are not first-class.** `obj.method` (or `Foo::instance_method`) outside a call position raises `instance-method-value-ref` — instance methods carry an implicit `this` with no representation as a free value. And since lambdas don't capture (see [syntax.md](syntax.md#lambdas)), you can't smuggle the receiver in either. Pass it explicitly as a lambda parameter:

```gcl
var f = fn (r: Foo) { r.method(); };  // call later with the receiver: `f(obj);`
```

## The `any` and `null` meta-types

| Type   | Purpose                                                                                                                               |
| ------ | ------------------------------------------------------------------------------------------------------------------------------------- |
| `any`  | Top type for non-null values of unknown type. A `String` is assignable to `any`; `any` requires `as` to flow into something specific. |
| `any?` | Top type including null. Common return type for "anything."                                                                           |
| `null` | The meta-type of the `null` literal. Rarely written in source; useful for `is null` and reflective APIs.                              |

`any` is **not** a generic parameter. `Array<any>` is a concrete type (the array can hold heterogeneous non-null values), and it accepts any `Array<T>` with a non-null `T`.

## `typeof` and `type` reflection

`typeof T` is a type form that names a type reflectively. It appears as a parameter type or generic argument when the runtime needs to receive the _type itself_ as a value:

```gcl
static fn enum_by_offset<T>(enum_type: typeof T, offset: int): T?;

// Call site:
var c = type::enum_by_offset(Color, 0); // inferred as `c: Color`
```

The reflective `type` family lives in `lib/std/core.gcl`:

```gcl
type::of(value)              // returns the type of value, with its type arguments
type::all()                  // every type in the program
some_type.fields()           // attributes
some_type.nb_enum_values()   // enum entry count
type::enum_values(Color)     // Array<Color>, every entry of the enum
```

## Subtyping summary

| Relationship                                                     | Direction                                                                                 |
| ---------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| `T` → `T?`                                                       | Implicit. (Non-null widens to nullable.)                                                  |
| `T?` → `T`                                                       | Requires `!!`, `??`, or null-flow narrowing.                                              |
| `Sub` → `Super`                                                  | Implicit (one `extends` step).                                                            |
| `Super` → `Sub`                                                  | Requires `as Sub`. Best paired with `is Sub` first.                                       |
| `T` → `any`                                                      | Implicit.                                                                                 |
| `any` → `T`                                                      | Requires `as T`.                                                                          |
| `Array<int>` → `Array<any>`, `Array<Sub>` → `Array<Super>`       | **Allowed.** Generics are covariant, and writes are checked at runtime.                   |
| `nodeTime<float>` → `nodeTime`                                   | Allowed because `nodeTime` is sugar for `nodeTime<any?>`.                                 |
| `nodeTimeSet<T>` → `nodeTime<T>`, `nodeGeoSet<T>` → `nodeGeo<T>` | Refused: a set kind is no subtype of its base kind ([node-sets.md](node-sets.md#nodetimesett)). |

When in doubt, run the program through `greycat run` — the runtime is the oracle for assignability decisions, especially where the TS-style lang and the C-runtime disagree (the runtime wins).
