# rete — a Rete-based expert system engine

A forward-chaining production rule engine in Rust, built on the Rete match
algorithm. One `.rete` file holds the data schema, the rules, and the initial
working memory.

```sh
cargo build --release
./target/release/rete example1.rete
./target/release/rete --trace --wm --stats example2.rete
./target/release/rete --network example1.rete     # show the compiled Rete network
```

```text
schema person { name: string, age: int, status: symbol = unknown }

rule classify-adult
    salience 10
when
    ?p <- person(name: ?n, age: >= 18, status: unknown)
then
    modify ?p(status: adult)
    print(?n, " is an adult")
end

facts {
    person(name: "Alice", age: 30)
}
```

Examples:

| File | Shows |
|---|---|
| `example1.rete` | family relationships: joins, `not`, `test`, salience, modify/retract |
| `example2.rete` | order fulfilment: numeric constraints, state machine via `modify`, `let` |
| `example3.rete` | Fibonacci by forward chaining, `halt` |

The full language reference and the engine architecture are in [DESIGN.md](DESIGN.md).
Run the tests with `cargo test`.
