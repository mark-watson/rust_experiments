# `rete` — Design of a Rete-based Expert System Engine

## 1. Goals

* A forward-chaining production-rule engine built on the **Rete** match algorithm
  (Forgy 1982, following Doorenbos' 1995 formulation).
* Single executable: `rete example1.rete`.
* One source file holds three kinds of things:
  1. **Data schema** – typed fact templates.
  2. **Rules** – `when` (LHS) / `then` (RHS) productions.
  3. **Initial working memory** – `facts { ... }` blocks.
* Correct incremental matching for assertion, retraction and modification,
  including negation (`not`) and arbitrary boolean tests (`test`).

## 2. Language

```text
# comments start with '#' or '//'

schema person {
    name:   string
    age:    int
    parent: string = ""        # optional default value
    status: symbol = unknown
}

rule grandparent
    salience 10                # optional, default 0; higher fires first
when
    ?c  <- person(name: ?child, parent: ?p)      # bind fact address ?c
    person(name: ?p, parent: ?g & != "")         # join on ?p, constraint chain
    not grandparent(grandchild: ?child)          # negation
    test(?g != ?child)                           # arbitrary boolean expression
then
    assert grandparent(grandparent: ?g, grandchild: ?child)
    print("Grandparent of ", ?child, " is ", ?g)
end

facts {
    person(name: "Alice", age: 70)
    person(name: "Bob",   age: 45, parent: "Alice")
}
```

### 2.1 Types and values
`int` (i64), `float` (f64), `string` ("..."), `bool` (`true`/`false`),
`symbol` (bare identifier, e.g. `pending`, `high-risk`). Ints are promoted to
floats when stored in a float field and compared numerically with floats.

### 2.2 Conditions (LHS)

| Form | Meaning |
|---|---|
| `[?f <-] type(field: constraint, ...)` | positive pattern; `?f` binds the fact address |
| `not type(...)` | no fact matches (given current bindings) |
| `test(expr)` | boolean expression over already bound variables |

A constraint is one or more `&`-joined terms. A term is `[op] operand` where
`op ∈ {=, !=, <, <=, >, >=}` (default `=`) and operand is a literal or a variable.
The first `=`-occurrence of an unbound variable **binds** it; later occurrences
**test** it.

### 2.3 Actions (RHS)

| Action | Meaning |
|---|---|
| `assert type(field: expr, ...)` | add a fact (missing fields take defaults) |
| `retract ?f` | remove the fact bound to `?f` |
| `modify ?f(field: expr, ...)` | retract + re-assert with changed fields; `?f` follows the new fact |
| `let ?x = expr` | local variable |
| `print(expr, ...)` | print concatenated values and a newline |
| `halt` | stop the engine after this rule |

Expressions: literals, `?var`, `?f.field`, `+ - * / %`, comparisons,
`&& || !`, parentheses, and functions `str int float abs min max len sqrt
upper lower`. `+` concatenates when either side is a string.

## 3. Architecture

```mermaid
flowchart LR
    src[".rete file"] --> lex[Lexer] --> parse[Parser] --> ast[AST]
    ast --> comp["Rule compiler"]
    comp --> net["Rete network<br/>alpha + beta"]
    wm["Working memory"] -- "add/remove WME" --> net
    net -- "activations" --> agenda["Agenda<br/>(conflict set)"]
    agenda -- "select" --> rhs["RHS executor"]
    rhs -- "assert/retract/modify" --> wm
```

| Module | Responsibility |
|---|---|
| `lexer.rs` | tokens with line/column |
| `parser.rs` / `ast.rs` | recursive-descent parser → AST |
| `value.rs` | `Value`, `Type`, comparison semantics |
| `expr.rs` | compiled expressions (variables resolved to token slots) + evaluator |
| `compile.rs` | turns rules into alpha/beta nodes with node sharing |
| `rete.rs` | the network: alpha memories, beta nodes, token propagation |
| `engine.rs` | working memory, agenda, conflict resolution, RHS execution, tracing |
| `main.rs` | CLI |

## 4. The Rete network

### 4.1 Alpha network
* Every WME (working memory element = fact) is `{id, schema, fields[]}`.
* An **alpha memory** is keyed by `(schema, [alpha tests])`. Alpha tests only
  look at one WME: constant tests (`age > 18`) and intra-fact tests
  (`person(a: ?x, b: ?x)`). Identical alpha memories are shared between rules.

### 4.2 Beta network
A tree of nodes rooted at a **Root** node whose memory holds one empty token.
Each node stores its own output memory of **tokens** (a token is the vector of
WME ids matched by the positive patterns so far).

| Node | Left activation (token arrives) | Right activation (WME arrives) |
|---|---|---|
| **Join** | combine token with each matching WME in its alpha memory | combine WME with each matching token in parent memory |
| **Negative** | pass token if *no* WME in alpha memory matches | remove tokens (and descendants) now blocked |
| **Filter** (`test`) | pass token if expression is true | – |
| **Production** | add activation to agenda | – |

Join tests compare a field of the incoming WME with a field of an earlier WME
in the token: `(wme_field, op, token_index, token_field)`.

Nodes with the same parent and the same test are **shared** between rules.

### 4.3 Adding a WME
1. Insert into every alpha memory whose tests it passes.
2. Collect all successor nodes and right-activate them in **descending node
   id order** (descendants before ancestors). This is Doorenbos' trick that
   prevents duplicate tokens when one WME feeds several levels of the same
   chain (e.g. a rule with two patterns on the same type).

### 4.4 Removing a WME
1. Delete every token containing the WME from every beta memory and the
   agenda (tokens are prefixes of their descendants, so this is exact).
2. Remove the WME from its alpha memories.
3. For each affected **Negative** node (ascending id order), any parent token
   that now has zero blocking matches is re-admitted and propagated.

`modify` = remove + add (new fact id), as in CLIPS.

### 4.5 Building
Rules are compiled before facts are asserted, but each new node is also
primed from its parent's memory and new alpha memories from current WM, so
rules can be added incrementally.

## 5. Agenda & conflict resolution
* Activation = `(rule, token, seq)`.
* Selection: highest **salience**, then most recent activation (depth
  strategy).
* **Refraction**: a fired activation is removed and never re-fires for the
  same token; it may fire again only if the token is removed and re-created.
* Duplicate facts (same type + same field values) are silently ignored,
  which keeps typical rules from looping.

## 6. CLI

```text
rete [options] FILE.rete
  --trace         show rule firings and fact changes
  --wm            print final working memory
  --stats         print network statistics
  --network       print the Rete network structure
  --max-fires N   stop after N rule firings
```
Exit code is non-zero on parse/compile/runtime errors (reported with line:col).
