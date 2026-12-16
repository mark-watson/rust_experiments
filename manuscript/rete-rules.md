# A Rete Expert System Engine in Rust

Forward-chaining expert systems derive new facts from existing facts by applying production rules. Each rule has a left-hand side (LHS) of conditions and a right-hand side (RHS) of actions. The engine runs a recognize-act loop: match rule conditions against working memory, pick one matching rule instance from the conflict set, and run its actions. Those actions assert, retract, or modify facts, which changes the set of matching rules for the next cycle.

## Why the Rete Algorithm Exists

In a production system with rule set `R`$ and working memory `W`$, a naive matcher re-evaluates every rule against all facts on each cycle. If a rule has `k`$ positive condition patterns, finding all matching tuples costs `O(|W|^k)`$ comparisons per rule, and a full cycle costs:

```$
T_{\text{naive}} = O\!\left(|R| \cdot |W|^k\right).
```

Most rule firings change only one or two facts in `W`$. Re-testing the rest of working memory wastes almost all of that work.

Charles Forgy introduced the Rete algorithm in 1979 (published in detail in 1982) to remove that repeated work. Rete relies on two observations about rule-based programs:

1. **Temporal redundancy.** Working memory changes slowly from cycle to cycle. Saving partial matches across cycles lets the engine update only the matches affected by an added or removed fact.
2. **Structural similarity.** Different rules often share condition patterns and prefixes. Compiling all rules into one shared directed acyclic graph lets the engine run shared tests once.

A Rete network has two parts:

```$
\begin{aligned}
\text{Alpha network:} &\quad \text{filters single facts } w \in W \text{ into alpha memories } \alpha_i \\
\text{Beta network:}  &\quad \text{joins alpha memories into partial matches (tokens) } t = (w_1, \dots, w_m)
\end{aligned}
```

Each alpha memory `\alpha_i`$ holds the working memory elements (WMEs) that match one fact type and one set of single-fact tests (constant tests like `age >= 18` and intra-fact tests like `x == y`). Identical alpha memories are shared across rules.

The beta network is a tree rooted at a dummy root node whose memory holds one empty token `()`$. Each child node receives tokens from its parent (left activation) and, for join and negative nodes, WMEs from an alpha memory (right activation):

- A **join node** tests each incoming `(t, w)`$ pair against cross-fact join conditions. Each passing pair emits the extended token `t \cdot (w)`$.
- A **negative node** implements `not`. It passes a parent token `t`$ only when zero WMEs in its alpha memory satisfy the join tests with `t`$.
- A **filter node** implements `test(expr)`. It passes `t`$ only when the boolean expression evaluates to `true`.
- A **production node** sits at the bottom of a rule's chain. When a token reaches it, the engine adds an activation `(r, t, s)`$ to the agenda, where `r`$ is the rule, `t`$ is the matching token, and `s`$ is a monotonic sequence number.

When a rule fires, conflict resolution selects the activation with the highest salience, breaking ties by the largest sequence number `s`$ (most recent match, also called the depth strategy). Removing the activation when it fires gives **refraction**: the same rule never fires twice for the same token unless that token is removed and later re-created.

## The Input Format

Before inspecting the parser or engine code, look at a complete `.rete` input file. One file holds three sections: typed `schema` declarations, `rule` definitions with `when`/`then`/`end` blocks, and a `facts` block that populates initial working memory.

Here is `example1.rete`, a family relationships knowledge base that exercises joins, negation (`not`), boolean filters (`test`), salience, `modify`, and `retract`:

```text
# example1.rete -- family relationships
#
# Demonstrates: schemas with defaults, joins on shared variables,
# negation (not), test() conditions, salience, modify and retract.
#
#   rete example1.rete
#   rete --trace --wm example1.rete

# ---------------------------------------------------------------- schema

schema person {
    name:   string
    gender: symbol
    age:    int
    status: symbol = unknown
}

schema parent-of {
    parent: string
    child:  string
}

schema grandparent-of {
    grandparent: string
    grandchild:  string
}

schema sibling-of {
    a: string
    b: string
}

schema birthday {
    name: string
}

# ---------------------------------------------------------------- rules

# Birthdays are processed first (highest salience): modify updates the age
# and the birthday fact is consumed.
rule celebrate-birthday
    salience 100
when
    ?b <- birthday(name: ?n)
    ?p <- person(name: ?n, age: ?a)
then
    modify ?p(age: ?a + 1)
    retract ?b
    print("Happy birthday ", ?n, "! Now ", ?p.age, " years old.")
end

rule classify-adult
    salience 10
when
    ?p <- person(name: ?n, age: >= 18, status: unknown)
then
    modify ?p(status: adult)
end

rule classify-minor
    salience 10
when
    ?p <- person(name: ?n, age: < 18, status: unknown)
then
    modify ?p(status: minor)
end

rule grandparent
when
    parent-of(parent: ?g, child: ?p)
    parent-of(parent: ?p, child: ?c)
    not grandparent-of(grandparent: ?g, grandchild: ?c)
then
    assert grandparent-of(grandparent: ?g, grandchild: ?c)
    print(?g, " is a grandparent of ", ?c)
end

rule siblings
when
    parent-of(parent: ?p, child: ?x)
    parent-of(parent: ?p, child: ?y & != ?x)
    test(?x < ?y)                       # report each pair only once
    not sibling-of(a: ?x, b: ?y)
then
    assert sibling-of(a: ?x, b: ?y)
    print(?x, " and ", ?y, " are siblings")
end

rule mother
when
    parent-of(parent: ?m, child: ?c)
    person(name: ?m, gender: female)
then
    print(?m, " is the mother of ", ?c)
end

rule older-sibling-gap
when
    sibling-of(a: ?x, b: ?y)
    person(name: ?x, age: ?ax)
    person(name: ?y, age: ?ay)
    test(abs(?ax - ?ay) >= 5)
then
    print("Big age gap between ", ?x, " and ", ?y, ": ", abs(?ax - ?ay), " years")
end

rule no-children
    salience -10
when
    person(name: ?n, status: adult)
    not parent-of(parent: ?n)
then
    print(?n, " is an adult with no children")
end

# ---------------------------------------------------------------- facts

facts {
    person(name: "Alice", gender: female, age: 72)
    person(name: "Bob",   gender: male,   age: 74)
    person(name: "Carol", gender: female, age: 45)
    person(name: "Dave",  gender: male,   age: 40)
    person(name: "Erin",  gender: female, age: 17)
    person(name: "Frank", gender: male,   age: 12)
    person(name: "Gina",  gender: female, age: 19)

    parent-of(parent: "Alice", child: "Carol")
    parent-of(parent: "Alice", child: "Dave")
    parent-of(parent: "Bob",   child: "Carol")
    parent-of(parent: "Bob",   child: "Dave")
    parent-of(parent: "Carol", child: "Erin")
    parent-of(parent: "Carol", child: "Frank")
    parent-of(parent: "Dave",  child: "Gina")

    birthday(name: "Erin")
}
```

Notice how variables work in `example1.rete`. The first time `?n` appears in a `=` constraint, it binds to that field's value. Any later occurrence of `?n` tests equality with the bound value. Prefixing a pattern with `?p <-` binds `?p` to the fact's address so the RHS can call `modify ?p(...)`, `retract ?p`, or read `?p.age`.

## Project Layout

The crate has zero external dependencies and compiles to both a library (`rete`) and a binary (`rete`). Here is `Cargo.toml`:

```toml
[package]
name = "rete"
version = "0.1.0"
edition = "2021"
description = "A Rete-algorithm based forward-chaining expert system engine"

[lib]
name = "rete"
path = "src/lib.rs"

[[bin]]
name = "rete"
path = "src/main.rs"

[dependencies]

[workspace]
```

The empty `[workspace]` table keeps the crate standalone even when it sits inside a parent repository that has its own workspace manifest.

`src/lib.rs` declares the nine modules and exposes two entry points: `load` for normal CLI use and `load_capturing` for tests that capture printed lines into a vector.

```rust
//! A Rete-algorithm based forward-chaining expert system engine.
//!
//! See `DESIGN.md` for the language and the architecture.

pub mod ast;
pub mod compile;
pub mod engine;
pub mod expr;
pub mod lexer;
pub mod parser;
pub mod rete;
pub mod value;

pub use engine::Engine;

/// Parse and load a complete program (schemas, rules, facts) into a new engine.
pub fn load(source: &str) -> Result<Engine, String> {
    let program = parser::parse(source)?;
    let mut engine = Engine::new();
    engine.load_program(&program)?;
    Ok(engine)
}

/// Like [`load`], but output (including output produced while asserting the
/// initial facts) is captured in `engine.capture` instead of printed.
pub fn load_capturing(source: &str) -> Result<Engine, String> {
    let program = parser::parse(source)?;
    let mut engine = Engine::new();
    engine.capture = Some(Vec::new());
    engine.load_program(&program)?;
    Ok(engine)
}
```

Data flows through the modules in a pipeline: `lexer` turns source text into tokens, `parser` builds an `ast::Program`, `compile` turns AST rules into alpha memories and beta nodes inside `rete::Network`, and `engine` runs the recognize-act loop using `expr` and `value`.

## Runtime Values and Types

Every fact field holds a typed `Value`: `Int(i64)`, `Float(f64)`, `Str(String)`, `Bool(bool)`, or `Sym(String)`. `src/value.rs` defines these types, their defaults, numeric coercion (`int` promotes to `float`), comparison operators (`CmpOp`), and stable string keys for duplicate-fact detection.

```rust
//! Runtime values, types and comparison semantics.

use std::cmp::Ordering;
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Int(i64),
    Float(f64),
    Str(String),
    Bool(bool),
    Sym(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Type {
    Int,
    Float,
    Str,
    Bool,
    Sym,
}

impl Type {
    pub fn from_name(name: &str) -> Option<Type> {
        match name {
            "int" => Some(Type::Int),
            "float" => Some(Type::Float),
            "string" => Some(Type::Str),
            "bool" => Some(Type::Bool),
            "symbol" => Some(Type::Sym),
            _ => None,
        }
    }

    pub fn default_value(self) -> Value {
        match self {
            Type::Int => Value::Int(0),
            Type::Float => Value::Float(0.0),
            Type::Str => Value::Str(String::new()),
            Type::Bool => Value::Bool(false),
            Type::Sym => Value::Sym("nil".to_string()),
        }
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Type::Int => "int",
            Type::Float => "float",
            Type::Str => "string",
            Type::Bool => "bool",
            Type::Sym => "symbol",
        };
        f.write_str(s)
    }
}

/// Comparison operators used in pattern constraints and join tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CmpOp {
    pub fn apply(self, a: &Value, b: &Value) -> bool {
        match self {
            CmpOp::Eq => a.equals(b),
            CmpOp::Ne => !a.equals(b),
            _ => match a.compare(b) {
                Some(ord) => match self {
                    CmpOp::Lt => ord == Ordering::Less,
                    CmpOp::Le => ord != Ordering::Greater,
                    CmpOp::Gt => ord == Ordering::Greater,
                    CmpOp::Ge => ord != Ordering::Less,
                    _ => unreachable!(),
                },
                None => false,
            },
        }
    }

    pub fn symbol(self) -> &'static str {
        match self {
            CmpOp::Eq => "==",
            CmpOp::Ne => "!=",
            CmpOp::Lt => "<",
            CmpOp::Le => "<=",
            CmpOp::Gt => ">",
            CmpOp::Ge => ">=",
        }
    }
}

impl Value {
    pub fn type_of(&self) -> Type {
        match self {
            Value::Int(_) => Type::Int,
            Value::Float(_) => Type::Float,
            Value::Str(_) => Type::Str,
            Value::Bool(_) => Type::Bool,
            Value::Sym(_) => Type::Sym,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(i) => Some(*i as f64),
            Value::Float(f) => Some(*f),
            _ => None,
        }
    }

    /// Equality with numeric promotion (1 == 1.0).
    pub fn equals(&self, other: &Value) -> bool {
        match (self, other) {
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Int(_), Value::Float(_)) | (Value::Float(_), Value::Int(_)) => {
                self.as_f64() == other.as_f64()
            }
            _ => self == other,
        }
    }

    /// Ordering for numbers, strings and symbols; `None` if incomparable.
    pub fn compare(&self, other: &Value) -> Option<Ordering> {
        match (self, other) {
            (Value::Int(a), Value::Int(b)) => Some(a.cmp(b)),
            (Value::Str(a), Value::Str(b)) => Some(a.cmp(b)),
            (Value::Sym(a), Value::Sym(b)) => Some(a.cmp(b)),
            (Value::Bool(a), Value::Bool(b)) => Some(a.cmp(b)),
            _ => match (self.as_f64(), other.as_f64()) {
                (Some(a), Some(b)) => a.partial_cmp(&b),
                _ => None,
            },
        }
    }

    pub fn truthy(&self) -> Result<bool, String> {
        match self {
            Value::Bool(b) => Ok(*b),
            other => Err(format!("expected a bool, got {} ({})", other.repr(), other.type_of())),
        }
    }

    /// Convert a value for storage in a field of type `ty`.
    pub fn coerce(self, ty: Type) -> Result<Value, String> {
        match (self, ty) {
            (Value::Int(i), Type::Float) => Ok(Value::Float(i as f64)),
            (v, t) if v.type_of() == t => Ok(v),
            (v, t) => Err(format!("type mismatch: expected {}, got {} ({})", t, v.repr(), v.type_of())),
        }
    }

    /// Source-like representation (strings quoted).
    pub fn repr(&self) -> String {
        match self {
            Value::Str(s) => format!("{:?}", s),
            other => other.to_string(),
        }
    }

    /// Stable key used for duplicate-fact detection.
    pub fn key(&self) -> String {
        match self {
            Value::Int(i) => format!("i{}", i),
            Value::Float(f) => format!("f{}", f),
            Value::Str(s) => format!("s{:?}", s),
            Value::Bool(b) => format!("b{}", b),
            Value::Sym(s) => format!("y{}", s),
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Int(i) => write!(f, "{}", i),
            Value::Float(x) => {
                if x.fract() == 0.0 && x.is_finite() && x.abs() < 1e15 {
                    write!(f, "{:.1}", x)
                } else {
                    write!(f, "{}", x)
                }
            }
            Value::Str(s) => f.write_str(s),
            Value::Bool(b) => write!(f, "{}", b),
            Value::Sym(s) => f.write_str(s),
        }
    }
}
```

Separating `Display` from `repr` lets `print("Hi ", ?n)` output raw strings without quotes, while `--trace` and `--wm` print facts in valid source syntax.

## Abstract Syntax Tree

`src/ast.rs` models the parsed `.rete` file. Every top-level construct (`SchemaDef`, `RuleDef`, `FactDef`) records its line number so later compile errors report where the problem sits in the source file.

```rust
//! Abstract syntax tree for `.rete` programs.

use crate::value::{CmpOp, Type, Value};

#[derive(Debug, Clone, Default)]
pub struct Program {
    pub schemas: Vec<SchemaDef>,
    pub rules: Vec<RuleDef>,
    pub facts: Vec<FactDef>,
}

#[derive(Debug, Clone)]
pub struct SchemaDef {
    pub name: String,
    pub fields: Vec<FieldDef>,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct FieldDef {
    pub name: String,
    pub ty: Type,
    pub default: Option<Value>,
}

#[derive(Debug, Clone)]
pub struct RuleDef {
    pub name: String,
    pub salience: i64,
    pub conditions: Vec<Condition>,
    pub actions: Vec<Action>,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub enum Condition {
    Pattern { binding: Option<String>, pattern: Pattern },
    Not(Pattern),
    Test(Expr),
}

#[derive(Debug, Clone)]
pub struct Pattern {
    pub schema: String,
    pub constraints: Vec<FieldConstraint>,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct FieldConstraint {
    pub field: String,
    pub terms: Vec<(CmpOp, Operand)>,
}

#[derive(Debug, Clone)]
pub enum Operand {
    Lit(Value),
    Var(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Cmp(CmpOp),
    And,
    Or,
}

#[derive(Debug, Clone)]
pub enum Expr {
    Lit(Value),
    Var(String),
    /// `?f.field`
    Field(String, String),
    Unary(UnOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
}

#[derive(Debug, Clone)]
pub enum Action {
    Assert { schema: String, fields: Vec<(String, Expr)> },
    Retract(String),
    Modify { var: String, fields: Vec<(String, Expr)> },
    Print(Vec<Expr>),
    Let(String, Expr),
    Halt,
}

#[derive(Debug, Clone)]
pub struct FactDef {
    pub schema: String,
    pub fields: Vec<(String, Expr)>,
    pub line: usize,
}
```

A `FieldConstraint` holds a vector of `(CmpOp, Operand)` pairs. That single representation handles simple equality (`age: 18`), variable bindings (`name: ?n`), inequalities (`age: >= 18`), and `&`-joined chains (`child: ?y & != ?x`).

## Lexer and Parser

`src/lexer.rs` turns raw text into a flat vector of `Token` values, each carrying its 1-based `line` and `col`. It supports `#` and `//` line comments, hyphenated identifiers like `parent-of` (when a hyphen is followed by a letter, so `a-b` stays an identifier while `?x - 1` tokenizes as subtraction), `?var` variables, integers, floats, and escaped strings.

```rust
//! Tokenizer for the `.rete` language.

#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    Ident(String),
    Var(String),
    Str(String),
    Int(i64),
    Float(f64),
    LParen,
    RParen,
    LBrace,
    RBrace,
    Comma,
    Colon,
    Dot,
    Arrow, // <-
    Amp,   // &
    AndAnd,
    OrOr,
    Bang,
    Assign, // =
    EqEq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Eof,
}

impl Tok {
    pub fn describe(&self) -> String {
        match self {
            Tok::Ident(s) => format!("identifier '{}'", s),
            Tok::Var(s) => format!("variable '?{}'", s),
            Tok::Str(s) => format!("string {:?}", s),
            Tok::Int(i) => format!("integer {}", i),
            Tok::Float(f) => format!("float {}", f),
            Tok::Eof => "end of file".to_string(),
            other => format!("'{}'", punct(other)),
        }
    }
}

fn punct(t: &Tok) -> &'static str {
    match t {
        Tok::LParen => "(",
        Tok::RParen => ")",
        Tok::LBrace => "{",
        Tok::RBrace => "}",
        Tok::Comma => ",",
        Tok::Colon => ":",
        Tok::Dot => ".",
        Tok::Arrow => "<-",
        Tok::Amp => "&",
        Tok::AndAnd => "&&",
        Tok::OrOr => "||",
        Tok::Bang => "!",
        Tok::Assign => "=",
        Tok::EqEq => "==",
        Tok::Ne => "!=",
        Tok::Lt => "<",
        Tok::Le => "<=",
        Tok::Gt => ">",
        Tok::Ge => ">=",
        Tok::Plus => "+",
        Tok::Minus => "-",
        Tok::Star => "*",
        Tok::Slash => "/",
        Tok::Percent => "%",
        _ => "?",
    }
}

#[derive(Clone, Debug)]
pub struct Token {
    pub tok: Tok,
    pub line: usize,
    pub col: usize,
}

pub fn tokenize(src: &str) -> Result<Vec<Token>, String> {
    let chars: Vec<char> = src.chars().collect();
    let mut toks = Vec::new();
    let mut i = 0;
    let mut line = 1;
    let mut col = 1;

    macro_rules! adv {
        () => {{
            if chars[i] == '\n' {
                line += 1;
                col = 1;
            } else {
                col += 1;
            }
            i += 1;
        }};
    }

    macro_rules! peek {
        ($k:expr) => {
            chars.get(i + $k).copied().unwrap_or('\0')
        };
    }

    while i < chars.len() {
        let c = chars[i];
        let (tl, tc) = (line, col);

        if c.is_whitespace() {
            adv!();
            continue;
        }
        if c == '#' || (c == '/' && peek!(1) == '/') {
            while i < chars.len() && chars[i] != '\n' {
                adv!();
            }
            continue;
        }

        let tok = if c.is_ascii_alphabetic() || c == '_' {
            let mut s = String::new();
            while i < chars.len() {
                let ch = chars[i];
                let next = chars.get(i + 1).copied().unwrap_or('\0');
                if ch.is_ascii_alphanumeric() || ch == '_' || (ch == '-' && next.is_ascii_alphabetic()) {
                    s.push(ch);
                    adv!();
                } else {
                    break;
                }
            }
            Tok::Ident(s)
        } else if c == '?' {
            adv!();
            let mut s = String::new();
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                s.push(chars[i]);
                adv!();
            }
            if s.is_empty() {
                return Err(format!("{}:{}: expected variable name after '?'", tl, tc));
            }
            Tok::Var(s)
        } else if c.is_ascii_digit() {
            let mut s = String::new();
            while i < chars.len() && chars[i].is_ascii_digit() {
                s.push(chars[i]);
                adv!();
            }
            let mut is_float = false;
            if i < chars.len() && chars[i] == '.' && peek!(1).is_ascii_digit() {
                is_float = true;
                s.push('.');
                adv!();
                while i < chars.len() && chars[i].is_ascii_digit() {
                    s.push(chars[i]);
                    adv!();
                }
            }
            if is_float {
                Tok::Float(s.parse().map_err(|_| format!("{}:{}: bad number {}", tl, tc, s))?)
            } else {
                Tok::Int(s.parse().map_err(|_| format!("{}:{}: integer out of range {}", tl, tc, s))?)
            }
        } else if c == '"' {
            adv!();
            let mut s = String::new();
            loop {
                if i >= chars.len() {
                    return Err(format!("{}:{}: unterminated string", tl, tc));
                }
                let ch = chars[i];
                if ch == '"' {
                    adv!();
                    break;
                }
                if ch == '\\' {
                    adv!();
                    if i >= chars.len() {
                        return Err(format!("{}:{}: unterminated string", tl, tc));
                    }
                    let e = chars[i];
                    s.push(match e {
                        'n' => '\n',
                        't' => '\t',
                        '\\' => '\\',
                        '"' => '"',
                        other => {
                            return Err(format!("{}:{}: unknown escape '\\{}'", line, col, other))
                        }
                    });
                    adv!();
                    continue;
                }
                s.push(ch);
                adv!();
            }
            Tok::Str(s)
        } else {
            let two: String = [c, peek!(1)].iter().collect();
            let t2 = match two.as_str() {
                "<-" => Some(Tok::Arrow),
                "&&" => Some(Tok::AndAnd),
                "||" => Some(Tok::OrOr),
                "==" => Some(Tok::EqEq),
                "!=" => Some(Tok::Ne),
                "<=" => Some(Tok::Le),
                ">=" => Some(Tok::Ge),
                _ => None,
            };
            if let Some(t) = t2 {
                adv!();
                adv!();
                t
            } else {
                let t = match c {
                    '(' => Tok::LParen,
                    ')' => Tok::RParen,
                    '{' => Tok::LBrace,
                    '}' => Tok::RBrace,
                    ',' => Tok::Comma,
                    ':' => Tok::Colon,
                    '.' => Tok::Dot,
                    '&' => Tok::Amp,
                    '!' => Tok::Bang,
                    '=' => Tok::Assign,
                    '<' => Tok::Lt,
                    '>' => Tok::Gt,
                    '+' => Tok::Plus,
                    '-' => Tok::Minus,
                    '*' => Tok::Star,
                    '/' => Tok::Slash,
                    '%' => Tok::Percent,
                    other => return Err(format!("{}:{}: unexpected character '{}'", tl, tc, other)),
                };
                adv!();
                t
            }
        };
        toks.push(Token { tok, line: tl, col: tc });
    }
    toks.push(Token { tok: Tok::Eof, line, col });
    Ok(toks)
}
```

Appending a sentinel `Tok::Eof` at the end lets the parser peek ahead without bounds checks.

`src/parser.rs` implements a recursive-descent parser over that token stream. Keywords (`schema`, `rule`, `salience`, `when`, `then`, `end`, `not`, `test`, `facts`, and action names) are contextual identifiers rather than reserved words, so a schema can still have a field named `rule` or `test`.

```rust
//! Recursive-descent parser producing a [`Program`].

use crate::ast::*;
use crate::lexer::{tokenize, Tok, Token};
use crate::value::{CmpOp, Type, Value};

pub fn parse(src: &str) -> Result<Program, String> {
    let toks = tokenize(src)?;
    let mut p = Parser { toks, pos: 0 };
    p.program()
}

struct Parser {
    toks: Vec<Token>,
    pos: usize,
}

type PResult<T> = Result<T, String>;

impl Parser {
    fn peek(&self) -> &Tok {
        &self.toks[self.pos].tok
    }

    fn peek_at(&self, k: usize) -> &Tok {
        let i = (self.pos + k).min(self.toks.len() - 1);
        &self.toks[i].tok
    }

    fn line(&self) -> usize {
        self.toks[self.pos].line
    }

    fn next(&mut self) -> Tok {
        let t = self.toks[self.pos].tok.clone();
        if self.pos < self.toks.len() - 1 {
            self.pos += 1;
        }
        t
    }

    fn err<T>(&self, msg: impl AsRef<str>) -> PResult<T> {
        let t = &self.toks[self.pos];
        Err(format!("{}:{}: {} (found {})", t.line, t.col, msg.as_ref(), t.tok.describe()))
    }

    fn eat(&mut self, t: &Tok) -> bool {
        if self.peek() == t {
            self.next();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, t: Tok) -> PResult<()> {
        if self.eat(&t) {
            Ok(())
        } else {
            self.err(format!("expected {}", t.describe()))
        }
    }

    fn is_kw(&self, kw: &str) -> bool {
        matches!(self.peek(), Tok::Ident(s) if s == kw)
    }

    fn eat_kw(&mut self, kw: &str) -> bool {
        if self.is_kw(kw) {
            self.next();
            true
        } else {
            false
        }
    }

    fn expect_kw(&mut self, kw: &str) -> PResult<()> {
        if self.eat_kw(kw) {
            Ok(())
        } else {
            self.err(format!("expected '{}'", kw))
        }
    }

    fn ident(&mut self, what: &str) -> PResult<String> {
        match self.peek().clone() {
            Tok::Ident(s) => {
                self.next();
                Ok(s)
            }
            _ => self.err(format!("expected {}", what)),
        }
    }

    fn var(&mut self) -> PResult<String> {
        match self.peek().clone() {
            Tok::Var(s) => {
                self.next();
                Ok(s)
            }
            _ => self.err("expected a variable"),
        }
    }

    // ---------------------------------------------------------------- top level

    fn program(&mut self) -> PResult<Program> {
        let mut prog = Program::default();
        loop {
            match self.peek() {
                Tok::Eof => break,
                Tok::Ident(kw) if kw == "schema" => prog.schemas.push(self.schema()?),
                Tok::Ident(kw) if kw == "rule" => prog.rules.push(self.rule()?),
                Tok::Ident(kw) if kw == "facts" => self.facts(&mut prog.facts)?,
                _ => return self.err("expected 'schema', 'rule' or 'facts'"),
            }
        }
        Ok(prog)
    }

    fn schema(&mut self) -> PResult<SchemaDef> {
        let line = self.line();
        self.expect_kw("schema")?;
        let name = self.ident("schema name")?;
        self.expect(Tok::LBrace)?;
        let mut fields = Vec::new();
        while !self.eat(&Tok::RBrace) {
            let fname = self.ident("field name")?;
            self.expect(Tok::Colon)?;
            let tname = self.ident("type name")?;
            let ty = match Type::from_name(&tname) {
                Some(t) => t,
                None => {
                    self.pos -= 1;
                    return self.err("unknown type; expected int, float, string, bool or symbol");
                }
            };
            let default = if self.eat(&Tok::Assign) {
                let v = self.literal()?;
                Some(v.coerce(ty).map_err(|e| format!("line {}: default for '{}': {}", line, fname, e))?)
            } else {
                None
            };
            if fields.iter().any(|f: &FieldDef| f.name == fname) {
                return Err(format!("line {}: duplicate field '{}' in schema '{}'", line, fname, name));
            }
            fields.push(FieldDef { name: fname, ty, default });
            self.eat(&Tok::Comma);
        }
        Ok(SchemaDef { name, fields, line })
    }

    /// A constant literal (with optional leading minus for numbers).
    fn literal(&mut self) -> PResult<Value> {
        let neg = self.eat(&Tok::Minus);
        let v = match self.peek().clone() {
            Tok::Int(i) => Value::Int(if neg { -i } else { i }),
            Tok::Float(f) => Value::Float(if neg { -f } else { f }),
            Tok::Str(s) if !neg => Value::Str(s),
            Tok::Ident(s) if !neg => match s.as_str() {
                "true" => Value::Bool(true),
                "false" => Value::Bool(false),
                _ => Value::Sym(s),
            },
            _ => return self.err("expected a literal value"),
        };
        self.next();
        Ok(v)
    }

    fn rule(&mut self) -> PResult<RuleDef> {
        let line = self.line();
        self.expect_kw("rule")?;
        let name = match self.peek().clone() {
            Tok::Ident(s) | Tok::Str(s) => {
                self.next();
                s
            }
            _ => return self.err("expected rule name"),
        };
        let mut salience = 0;
        if self.eat_kw("salience") {
            match self.literal()? {
                Value::Int(i) => salience = i,
                _ => return self.err("salience must be an integer"),
            }
        }
        self.expect_kw("when")?;
        let mut conditions = Vec::new();
        while !self.is_kw("then") {
            conditions.push(self.condition()?);
        }
        self.expect_kw("then")?;
        let mut actions = Vec::new();
        while !self.is_kw("end") {
            actions.push(self.action()?);
        }
        self.expect_kw("end")?;
        Ok(RuleDef { name, salience, conditions, actions, line })
    }

    fn condition(&mut self) -> PResult<Condition> {
        if self.eat_kw("not") {
            return Ok(Condition::Not(self.pattern()?));
        }
        if self.is_kw("test") && self.peek_at(1) == &Tok::LParen {
            self.next();
            self.expect(Tok::LParen)?;
            let e = self.expr()?;
            self.expect(Tok::RParen)?;
            return Ok(Condition::Test(e));
        }
        let binding = if let Tok::Var(v) = self.peek().clone() {
            self.next();
            self.expect(Tok::Arrow)?;
            Some(v)
        } else {
            None
        };
        Ok(Condition::Pattern { binding, pattern: self.pattern()? })
    }

    fn pattern(&mut self) -> PResult<Pattern> {
        let line = self.line();
        let schema = self.ident("fact type name")?;
        self.expect(Tok::LParen)?;
        let mut constraints = Vec::new();
        if !self.eat(&Tok::RParen) {
            loop {
                let field = self.ident("field name")?;
                self.expect(Tok::Colon)?;
                let mut terms = vec![self.term()?];
                while self.eat(&Tok::Amp) {
                    terms.push(self.term()?);
                }
                constraints.push(FieldConstraint { field, terms });
                if self.eat(&Tok::Comma) {
                    if self.eat(&Tok::RParen) {
                        break;
                    }
                    continue;
                }
                self.expect(Tok::RParen)?;
                break;
            }
        }
        Ok(Pattern { schema, constraints, line })
    }

    fn term(&mut self) -> PResult<(CmpOp, Operand)> {
        let op = match self.peek() {
            Tok::Assign | Tok::EqEq => Some(CmpOp::Eq),
            Tok::Ne => Some(CmpOp::Ne),
            Tok::Lt => Some(CmpOp::Lt),
            Tok::Le => Some(CmpOp::Le),
            Tok::Gt => Some(CmpOp::Gt),
            Tok::Ge => Some(CmpOp::Ge),
            _ => None,
        };
        if op.is_some() {
            self.next();
        }
        let operand = if let Tok::Var(v) = self.peek().clone() {
            self.next();
            Operand::Var(v)
        } else {
            Operand::Lit(self.literal()?)
        };
        Ok((op.unwrap_or(CmpOp::Eq), operand))
    }

    fn field_assigns(&mut self) -> PResult<Vec<(String, Expr)>> {
        self.expect(Tok::LParen)?;
        let mut out = Vec::new();
        if self.eat(&Tok::RParen) {
            return Ok(out);
        }
        loop {
            let f = self.ident("field name")?;
            self.expect(Tok::Colon)?;
            let e = self.expr()?;
            out.push((f, e));
            if self.eat(&Tok::Comma) {
                if self.eat(&Tok::RParen) {
                    break;
                }
                continue;
            }
            self.expect(Tok::RParen)?;
            break;
        }
        Ok(out)
    }

    fn action(&mut self) -> PResult<Action> {
        let kw = self.ident("an action (assert, retract, modify, print, let, halt)")?;
        match kw.as_str() {
            "assert" => {
                let schema = self.ident("fact type name")?;
                let fields = self.field_assigns()?;
                Ok(Action::Assert { schema, fields })
            }
            "retract" => Ok(Action::Retract(self.var()?)),
            "modify" => {
                let var = self.var()?;
                let fields = self.field_assigns()?;
                Ok(Action::Modify { var, fields })
            }
            "print" => {
                self.expect(Tok::LParen)?;
                let args = self.expr_list(Tok::RParen)?;
                Ok(Action::Print(args))
            }
            "let" => {
                let v = self.var()?;
                self.expect(Tok::Assign)?;
                Ok(Action::Let(v, self.expr()?))
            }
            "halt" => Ok(Action::Halt),
            _ => {
                self.pos -= 1;
                self.err("unknown action; expected assert, retract, modify, print, let or halt")
            }
        }
    }

    fn facts(&mut self, out: &mut Vec<FactDef>) -> PResult<()> {
        self.expect_kw("facts")?;
        self.expect(Tok::LBrace)?;
        while !self.eat(&Tok::RBrace) {
            let line = self.line();
            let schema = self.ident("fact type name")?;
            let fields = self.field_assigns()?;
            out.push(FactDef { schema, fields, line });
            self.eat(&Tok::Comma);
        }
        Ok(())
    }

    // ---------------------------------------------------------------- expressions

    fn expr_list(&mut self, close: Tok) -> PResult<Vec<Expr>> {
        let mut args = Vec::new();
        if self.eat(&close) {
            return Ok(args);
        }
        loop {
            args.push(self.expr()?);
            if self.eat(&Tok::Comma) {
                continue;
            }
            self.expect(close)?;
            break;
        }
        Ok(args)
    }

    pub fn expr(&mut self) -> PResult<Expr> {
        self.or_expr()
    }

    fn or_expr(&mut self) -> PResult<Expr> {
        let mut l = self.and_expr()?;
        while self.eat(&Tok::OrOr) {
            let r = self.and_expr()?;
            l = Expr::Binary(BinOp::Or, Box::new(l), Box::new(r));
        }
        Ok(l)
    }

    fn and_expr(&mut self) -> PResult<Expr> {
        let mut l = self.eq_expr()?;
        while self.eat(&Tok::AndAnd) {
            let r = self.eq_expr()?;
            l = Expr::Binary(BinOp::And, Box::new(l), Box::new(r));
        }
        Ok(l)
    }

    fn eq_expr(&mut self) -> PResult<Expr> {
        let mut l = self.rel_expr()?;
        loop {
            let op = match self.peek() {
                Tok::EqEq => CmpOp::Eq,
                Tok::Ne => CmpOp::Ne,
                _ => break,
            };
            self.next();
            let r = self.rel_expr()?;
            l = Expr::Binary(BinOp::Cmp(op), Box::new(l), Box::new(r));
        }
        Ok(l)
    }

    fn rel_expr(&mut self) -> PResult<Expr> {
        let mut l = self.add_expr()?;
        loop {
            let op = match self.peek() {
                Tok::Lt => CmpOp::Lt,
                Tok::Le => CmpOp::Le,
                Tok::Gt => CmpOp::Gt,
                Tok::Ge => CmpOp::Ge,
                _ => break,
            };
            self.next();
            let r = self.add_expr()?;
            l = Expr::Binary(BinOp::Cmp(op), Box::new(l), Box::new(r));
        }
        Ok(l)
    }

    fn add_expr(&mut self) -> PResult<Expr> {
        let mut l = self.mul_expr()?;
        loop {
            let op = match self.peek() {
                Tok::Plus => BinOp::Add,
                Tok::Minus => BinOp::Sub,
                _ => break,
            };
            self.next();
            let r = self.mul_expr()?;
            l = Expr::Binary(op, Box::new(l), Box::new(r));
        }
        Ok(l)
    }

    fn mul_expr(&mut self) -> PResult<Expr> {
        let mut l = self.unary()?;
        loop {
            let op = match self.peek() {
                Tok::Star => BinOp::Mul,
                Tok::Slash => BinOp::Div,
                Tok::Percent => BinOp::Mod,
                _ => break,
            };
            self.next();
            let r = self.unary()?;
            l = Expr::Binary(op, Box::new(l), Box::new(r));
        }
        Ok(l)
    }

    fn unary(&mut self) -> PResult<Expr> {
        if self.eat(&Tok::Minus) {
            return Ok(Expr::Unary(UnOp::Neg, Box::new(self.unary()?)));
        }
        if self.eat(&Tok::Bang) {
            return Ok(Expr::Unary(UnOp::Not, Box::new(self.unary()?)));
        }
        self.primary()
    }

    fn primary(&mut self) -> PResult<Expr> {
        match self.peek().clone() {
            Tok::Int(i) => {
                self.next();
                Ok(Expr::Lit(Value::Int(i)))
            }
            Tok::Float(f) => {
                self.next();
                Ok(Expr::Lit(Value::Float(f)))
            }
            Tok::Str(s) => {
                self.next();
                Ok(Expr::Lit(Value::Str(s)))
            }
            Tok::Var(v) => {
                self.next();
                if self.eat(&Tok::Dot) {
                    let f = self.ident("field name after '.'")?;
                    Ok(Expr::Field(v, f))
                } else {
                    Ok(Expr::Var(v))
                }
            }
            Tok::Ident(name) => {
                self.next();
                if self.eat(&Tok::LParen) {
                    let args = self.expr_list(Tok::RParen)?;
                    return Ok(Expr::Call(name, args));
                }
                Ok(Expr::Lit(match name.as_str() {
                    "true" => Value::Bool(true),
                    "false" => Value::Bool(false),
                    _ => Value::Sym(name),
                }))
            }
            Tok::LParen => {
                self.next();
                let e = self.expr()?;
                self.expect(Tok::RParen)?;
                Ok(e)
            }
            _ => self.err("expected an expression"),
        }
    }
}
```

Expression precedence follows standard C-like order from lowest to highest: `||`, `&&`, equality (`==`, `!=`), relational (`<`, `<=`, `>`, `>=`), additive (`+`, `-`), multiplicative (`*`, `/`, `%`), unary (`-`, `!`), and primary atoms.

## Compiled Expressions

Before running any rule, the compiler resolves every variable name to an integer index pair `(token_idx, field_idx)` or a local slot index. That removes string hash lookups from `test(...)` filters and RHS actions. `src/expr.rs` defines `CExpr` and its evaluator, using a small `Env` trait so the same evaluator works on the LHS (reading directly from live WMEs) and the RHS (reading from a snapshot of the firing token plus `let` locals).

```rust
//! Compiled expressions: variables are resolved to token slots at compile time.

use crate::ast::{BinOp, UnOp};
use crate::value::Value;

#[derive(Debug, Clone)]
pub enum CExpr {
    Lit(Value),
    /// Field `field` of the WME at position `token_idx` in the token.
    Slot(usize, usize),
    /// RHS local variable introduced by `let`.
    Local(usize),
    Unary(UnOp, Box<CExpr>),
    Binary(BinOp, Box<CExpr>, Box<CExpr>),
    Call(Func, Vec<CExpr>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Func {
    Str,
    Int,
    Float,
    Abs,
    Min,
    Max,
    Len,
    Sqrt,
    Upper,
    Lower,
}

impl Func {
    pub fn lookup(name: &str) -> Option<Func> {
        Some(match name {
            "str" => Func::Str,
            "int" => Func::Int,
            "float" => Func::Float,
            "abs" => Func::Abs,
            "min" => Func::Min,
            "max" => Func::Max,
            "len" => Func::Len,
            "sqrt" => Func::Sqrt,
            "upper" => Func::Upper,
            "lower" => Func::Lower,
            _ => return None,
        })
    }

    /// (min, max) number of arguments.
    pub fn arity(self) -> (usize, usize) {
        match self {
            Func::Min | Func::Max => (1, usize::MAX),
            _ => (1, 1),
        }
    }
}

/// Supplies variable values during evaluation.
pub trait Env {
    fn slot(&self, token_idx: usize, field: usize) -> Value;
    fn local(&self, idx: usize) -> Value;
}

impl CExpr {
    pub fn eval(&self, env: &dyn Env) -> Result<Value, String> {
        match self {
            CExpr::Lit(v) => Ok(v.clone()),
            CExpr::Slot(k, f) => Ok(env.slot(*k, *f)),
            CExpr::Local(i) => Ok(env.local(*i)),
            CExpr::Unary(op, e) => {
                let v = e.eval(env)?;
                match (op, v) {
                    (UnOp::Neg, Value::Int(i)) => Ok(Value::Int(-i)),
                    (UnOp::Neg, Value::Float(f)) => Ok(Value::Float(-f)),
                    (UnOp::Not, Value::Bool(b)) => Ok(Value::Bool(!b)),
                    (op, v) => Err(format!("cannot apply {:?} to {}", op, v.repr())),
                }
            }
            CExpr::Binary(BinOp::And, a, b) => {
                if !a.eval(env)?.truthy()? {
                    return Ok(Value::Bool(false));
                }
                Ok(Value::Bool(b.eval(env)?.truthy()?))
            }
            CExpr::Binary(BinOp::Or, a, b) => {
                if a.eval(env)?.truthy()? {
                    return Ok(Value::Bool(true));
                }
                Ok(Value::Bool(b.eval(env)?.truthy()?))
            }
            CExpr::Binary(op, a, b) => {
                let x = a.eval(env)?;
                let y = b.eval(env)?;
                binary(*op, x, y)
            }
            CExpr::Call(f, args) => {
                let vals = args.iter().map(|a| a.eval(env)).collect::<Result<Vec<_>, _>>()?;
                call(*f, vals)
            }
        }
    }
}

fn binary(op: BinOp, x: Value, y: Value) -> Result<Value, String> {
    use Value::*;
    if let BinOp::Cmp(c) = op {
        if c != crate::value::CmpOp::Eq && c != crate::value::CmpOp::Ne && x.compare(&y).is_none() {
            return Err(format!("cannot compare {} and {}", x.repr(), y.repr()));
        }
        return Ok(Bool(c.apply(&x, &y)));
    }
    if op == BinOp::Add && (matches!(x, Str(_)) || matches!(y, Str(_))) {
        return Ok(Str(format!("{}{}", x, y)));
    }
    match (x, y) {
        (Int(a), Int(b)) => {
            let r = match op {
                BinOp::Add => a.checked_add(b),
                BinOp::Sub => a.checked_sub(b),
                BinOp::Mul => a.checked_mul(b),
                BinOp::Div => {
                    if b == 0 {
                        return Err("division by zero".into());
                    }
                    a.checked_div(b)
                }
                BinOp::Mod => {
                    if b == 0 {
                        return Err("modulo by zero".into());
                    }
                    a.checked_rem(b)
                }
                _ => unreachable!(),
            };
            r.map(Int).ok_or_else(|| "integer overflow".to_string())
        }
        (x, y) => match (x.as_f64(), y.as_f64()) {
            (Some(a), Some(b)) => Ok(Float(match op {
                BinOp::Add => a + b,
                BinOp::Sub => a - b,
                BinOp::Mul => a * b,
                BinOp::Div => a / b,
                BinOp::Mod => a % b,
                _ => unreachable!(),
            })),
            _ => Err(format!("invalid operands for {:?}: {} and {}", op, x.repr(), y.repr())),
        },
    }
}

fn call(f: Func, mut args: Vec<Value>) -> Result<Value, String> {
    use Value::*;
    let bad = |v: &Value| Err(format!("{:?}(): invalid argument {}", f, v.repr()));
    match f {
        Func::Str => Ok(Str(args[0].to_string())),
        Func::Int => match &args[0] {
            Int(i) => Ok(Int(*i)),
            Float(x) => Ok(Int(*x as i64)),
            Str(s) => s.trim().parse().map(Int).map_err(|_| format!("int(): cannot parse {:?}", s)),
            v => bad(v),
        },
        Func::Float => match &args[0] {
            Str(s) => s.trim().parse().map(Float).map_err(|_| format!("float(): cannot parse {:?}", s)),
            v => v.as_f64().map(Float).map_or_else(|| bad(v), Ok),
        },
        Func::Abs => match &args[0] {
            Int(i) => Ok(Int(i.abs())),
            Float(x) => Ok(Float(x.abs())),
            v => bad(v),
        },
        Func::Sqrt => match args[0].as_f64() {
            Some(x) => Ok(Float(x.sqrt())),
            None => bad(&args[0]),
        },
        Func::Len => match &args[0] {
            Str(s) | Sym(s) => Ok(Int(s.chars().count() as i64)),
            v => bad(v),
        },
        Func::Upper => match &args[0] {
            Str(s) => Ok(Str(s.to_uppercase())),
            v => bad(v),
        },
        Func::Lower => match &args[0] {
            Str(s) => Ok(Str(s.to_lowercase())),
            v => bad(v),
        },
        Func::Min | Func::Max => {
            let mut best = args.remove(0);
            for v in args {
                let ord = v
                    .compare(&best)
                    .ok_or_else(|| format!("{:?}(): cannot compare {} and {}", f, v.repr(), best.repr()))?;
                let better = if f == Func::Min { ord.is_lt() } else { ord.is_gt() };
                if better {
                    best = v;
                }
            }
            Ok(best)
        }
    }
}
```

Short-circuit evaluation for `&&` and `||` happens directly in `CExpr::eval`, and integer arithmetic uses checked operations so division by zero or overflow returns a clean runtime error instead of panicking.

## The Rete Network

`src/rete.rs` is the core of the engine. It stores alpha memories, beta nodes, live WMEs, and the agenda, and implements both network construction and incremental propagation.

Two design choices keep the implementation small and exact:

1. **Descending right-activation order on WME insertion.** When a rule matches the same fact type twice (as `grandparent` and `siblings` do with `parent-of`), a newly asserted WME enters an alpha memory that feeds two join nodes in the same chain: an ancestor node `A`$ and a descendant node `D`$. Because `beta_node` allocates node IDs sequentially from parent to child, `D > A`$. Sorting `successors` in descending ID order right-activates `D`$ before `A`$. When `D`$ runs, `A`$ does not yet hold the new WME; when `A`$ runs next, it emits the new token down to `D`$ via left activation, where the alpha memory of `D`$ already holds the new WME. Each `(w, w)`$ pair is generated once instead of twice.
2. **Prefix-based retraction.** Every beta node stores its own output tokens, and every child token extends its parent token by appending at most one WME ID. Removing a WME `w`$ therefore purges every token containing `w`$ from every beta memory and from the agenda in one pass, removes `w`$ from its alpha memories, and then checks affected negative nodes in ascending ID order to re-admit any parent token whose blocking match just vanished.

Here is the complete listing of `src/rete.rs`:

```rust
//! The Rete network: alpha memories, beta nodes and token propagation.
//!
//! Every beta node stores its own output memory of tokens. A token is the
//! vector of WME ids matched by the positive patterns along the path from the
//! root. Because each node has exactly one parent, every token stored below a
//! node `N` that descends from token `t` of `N` has `t` as a prefix, which makes
//! retraction simple and exact.

use std::collections::{BTreeMap, HashMap};

use crate::expr::{CExpr, Env};
use crate::value::{CmpOp, Value};

pub type WmeId = usize;
pub type NodeId = usize;
pub type AlphaId = usize;
pub type Token = Vec<WmeId>;

pub const ROOT: NodeId = 0;

#[derive(Debug, Clone)]
pub struct Wme {
    pub id: WmeId,
    pub schema: usize,
    pub fields: Vec<Value>,
}

/// A test that only inspects a single WME.
#[derive(Debug, Clone, PartialEq)]
pub enum AlphaTest {
    /// `wme.field op value`
    Const { field: usize, op: CmpOp, value: Value },
    /// `wme.field op wme.other` (same variable used twice in one pattern)
    Intra { field: usize, op: CmpOp, other: usize },
}

impl AlphaTest {
    fn passes(&self, w: &Wme) -> bool {
        match self {
            AlphaTest::Const { field, op, value } => op.apply(&w.fields[*field], value),
            AlphaTest::Intra { field, op, other } => op.apply(&w.fields[*field], &w.fields[*other]),
        }
    }
}

#[derive(Debug)]
pub struct AlphaMemory {
    pub schema: usize,
    pub tests: Vec<AlphaTest>,
    pub items: Vec<WmeId>,
    pub successors: Vec<NodeId>,
}

/// `wme.field op token[token_idx].token_field`
#[derive(Debug, Clone, PartialEq)]
pub struct JoinTest {
    pub field: usize,
    pub op: CmpOp,
    pub token_idx: usize,
    pub token_field: usize,
}

#[derive(Debug, Clone)]
pub enum NodeKind {
    Root,
    Join { alpha: AlphaId, tests: Vec<JoinTest> },
    Negative { alpha: AlphaId, tests: Vec<JoinTest> },
    Filter { expr: CExpr },
    Production { rule: usize },
}

#[derive(Debug)]
pub struct BetaNode {
    pub kind: NodeKind,
    pub parent: Option<NodeId>,
    pub children: Vec<NodeId>,
    pub memory: Vec<Token>,
}

#[derive(Debug, Clone)]
pub struct Activation {
    pub rule: usize,
    pub token: Token,
    pub seq: u64,
}

#[derive(Debug)]
pub struct Network {
    pub alphas: Vec<AlphaMemory>,
    alpha_index: HashMap<String, AlphaId>,
    schema_alphas: HashMap<usize, Vec<AlphaId>>,
    pub nodes: Vec<BetaNode>,
    node_index: HashMap<String, NodeId>,
    pub wmes: BTreeMap<WmeId, Wme>,
    pub agenda: Vec<Activation>,
    seq: u64,
    /// Errors raised while evaluating `test` expressions during propagation.
    pub errors: Vec<String>,
    /// Number of times an existing node / alpha memory was reused.
    pub shared_nodes: usize,
    pub shared_alphas: usize,
}

struct TokenEnv<'a> {
    token: &'a [WmeId],
    wmes: &'a BTreeMap<WmeId, Wme>,
}

impl Env for TokenEnv<'_> {
    fn slot(&self, k: usize, f: usize) -> Value {
        self.wmes[&self.token[k]].fields[f].clone()
    }
    fn local(&self, _: usize) -> Value {
        unreachable!("locals are not available on the LHS")
    }
}

impl Default for Network {
    fn default() -> Self {
        Self::new()
    }
}

impl Network {
    pub fn new() -> Self {
        let root = BetaNode { kind: NodeKind::Root, parent: None, children: vec![], memory: vec![vec![]] };
        Network {
            alphas: vec![],
            alpha_index: HashMap::new(),
            schema_alphas: HashMap::new(),
            nodes: vec![root],
            node_index: HashMap::new(),
            wmes: BTreeMap::new(),
            agenda: vec![],
            seq: 0,
            errors: vec![],
            shared_nodes: 0,
            shared_alphas: 0,
        }
    }

    // ------------------------------------------------------------------ building

    /// Find or create the alpha memory for `(schema, tests)`.
    pub fn alpha_memory(&mut self, schema: usize, tests: Vec<AlphaTest>) -> AlphaId {
        let key = format!("{}:{:?}", schema, tests);
        if let Some(&id) = self.alpha_index.get(&key) {
            self.shared_alphas += 1;
            return id;
        }
        let items = self
            .wmes
            .values()
            .filter(|w| w.schema == schema && tests.iter().all(|t| t.passes(w)))
            .map(|w| w.id)
            .collect();
        let id = self.alphas.len();
        self.alphas.push(AlphaMemory { schema, tests, items, successors: vec![] });
        self.alpha_index.insert(key, id);
        self.schema_alphas.entry(schema).or_default().push(id);
        id
    }

    /// Find or create a beta node below `parent`. Production nodes are never shared.
    pub fn beta_node(&mut self, parent: NodeId, kind: NodeKind) -> NodeId {
        let key = match &kind {
            NodeKind::Production { .. } | NodeKind::Root => None,
            k => Some(format!("{}:{:?}", parent, k)),
        };
        if let Some(k) = &key {
            if let Some(&id) = self.node_index.get(k) {
                self.shared_nodes += 1;
                return id;
            }
        }
        let id = self.nodes.len();
        if let NodeKind::Join { alpha, .. } | NodeKind::Negative { alpha, .. } = &kind {
            self.alphas[*alpha].successors.push(id);
        }
        self.nodes.push(BetaNode { kind, parent: Some(parent), children: vec![], memory: vec![] });
        self.nodes[parent].children.push(id);
        if let Some(k) = key {
            self.node_index.insert(k, id);
        }
        // Prime the new node from its parent's current memory (no children yet).
        for t in self.nodes[parent].memory.clone() {
            self.left_activate(id, t);
        }
        id
    }

    // ------------------------------------------------------------------ matching

    fn join_ok(&self, tests: &[JoinTest], token: &[WmeId], w: &Wme) -> bool {
        tests.iter().all(|t| {
            let other = &self.wmes[&token[t.token_idx]].fields[t.token_field];
            t.op.apply(&w.fields[t.field], other)
        })
    }

    fn has_match(&self, alpha: AlphaId, tests: &[JoinTest], token: &[WmeId]) -> bool {
        self.alphas[alpha].items.iter().any(|id| self.join_ok(tests, token, &self.wmes[id]))
    }

    fn eval_filter(&mut self, expr: &CExpr, token: &[WmeId]) -> bool {
        let env = TokenEnv { token, wmes: &self.wmes };
        match expr.eval(&env).and_then(|v| v.truthy()) {
            Ok(b) => b,
            Err(e) => {
                self.errors.push(format!("in test(): {}", e));
                false
            }
        }
    }

    /// Store a token in `node`'s memory and pass it to all children.
    fn emit(&mut self, node: NodeId, token: Token) {
        self.nodes[node].memory.push(token.clone());
        let children = self.nodes[node].children.clone();
        for c in children {
            self.left_activate(c, token.clone());
        }
    }

    fn left_activate(&mut self, node: NodeId, token: Token) {
        match &self.nodes[node].kind {
            NodeKind::Root => unreachable!(),
            NodeKind::Join { alpha, tests } => {
                let matches: Vec<WmeId> = self.alphas[*alpha]
                    .items
                    .iter()
                    .copied()
                    .filter(|id| self.join_ok(tests, &token, &self.wmes[id]))
                    .collect();
                for w in matches {
                    let mut t = token.clone();
                    t.push(w);
                    self.emit(node, t);
                }
            }
            NodeKind::Negative { alpha, tests } => {
                if !self.has_match(*alpha, tests, &token) {
                    self.emit(node, token);
                }
            }
            NodeKind::Filter { expr } => {
                let expr = expr.clone();
                if self.eval_filter(&expr, &token) {
                    self.emit(node, token);
                }
            }
            NodeKind::Production { rule } => {
                let rule = *rule;
                self.seq += 1;
                self.agenda.push(Activation { rule, token, seq: self.seq });
            }
        }
    }

    fn right_activate(&mut self, node: NodeId, w: WmeId) {
        let parent = self.nodes[node].parent.expect("non-root node has a parent");
        match &self.nodes[node].kind {
            NodeKind::Join { tests, .. } => {
                let wme = &self.wmes[&w];
                let tokens: Vec<Token> = self.nodes[parent]
                    .memory
                    .iter()
                    .filter(|t| self.join_ok(tests, t, wme))
                    .cloned()
                    .collect();
                for mut t in tokens {
                    t.push(w);
                    self.emit(node, t);
                }
            }
            NodeKind::Negative { tests, .. } => {
                let wme = &self.wmes[&w];
                let blocked: Vec<Token> = self.nodes[node]
                    .memory
                    .iter()
                    .filter(|t| self.join_ok(tests, t, wme))
                    .cloned()
                    .collect();
                for t in blocked {
                    self.nodes[node].memory.retain(|x| *x != t);
                    self.remove_below(node, &t);
                }
            }
            _ => unreachable!("only join and negative nodes have alpha inputs"),
        }
    }

    /// Remove every token below `node` that descends from `prefix`.
    fn remove_below(&mut self, node: NodeId, prefix: &[WmeId]) {
        let children = self.nodes[node].children.clone();
        for c in children {
            if let NodeKind::Production { rule } = self.nodes[c].kind {
                self.agenda.retain(|a| !(a.rule == rule && a.token.starts_with(prefix)));
            } else {
                self.nodes[c].memory.retain(|t| !t.starts_with(prefix));
                self.remove_below(c, prefix);
            }
        }
    }

    // ------------------------------------------------------------------ WM changes

    pub fn add_wme(&mut self, wme: Wme) {
        let id = wme.id;
        let schema = wme.schema;
        let alphas = self.schema_alphas.get(&schema).cloned().unwrap_or_default();
        let mut successors = Vec::new();
        for a in alphas {
            if self.alphas[a].tests.iter().all(|t| t.passes(&wme)) {
                self.alphas[a].items.push(id);
                successors.extend(self.alphas[a].successors.iter().copied());
            }
        }
        self.wmes.insert(id, wme);
        // Descendants before ancestors: avoids duplicate tokens when one WME
        // enters several alpha memories feeding the same chain.
        successors.sort_unstable_by(|a, b| b.cmp(a));
        successors.dedup();
        for n in successors {
            self.right_activate(n, id);
        }
    }

    pub fn remove_wme(&mut self, id: WmeId) -> Option<Wme> {
        let wme = self.wmes.get(&id)?.schema;
        // 1. purge tokens and activations containing the WME
        for n in self.nodes.iter_mut() {
            n.memory.retain(|t| !t.contains(&id));
        }
        self.agenda.retain(|a| !a.token.contains(&id));
        // 2. remove from alpha memories, remembering affected negative nodes
        let alphas = self.schema_alphas.get(&wme).cloned().unwrap_or_default();
        let mut negatives = Vec::new();
        for a in alphas {
            let am = &mut self.alphas[a];
            if let Some(pos) = am.items.iter().position(|&x| x == id) {
                am.items.remove(pos);
                for &s in &am.successors {
                    if matches!(self.nodes[s].kind, NodeKind::Negative { .. }) {
                        negatives.push(s);
                    }
                }
            }
        }
        let removed = self.wmes.remove(&id);
        // 3. negative nodes may now let previously blocked tokens through
        negatives.sort_unstable();
        negatives.dedup();
        for n in negatives {
            let parent = self.nodes[n].parent.unwrap();
            let (alpha, tests) = match &self.nodes[n].kind {
                NodeKind::Negative { alpha, tests } => (*alpha, tests.clone()),
                _ => unreachable!(),
            };
            let candidates: Vec<Token> = self.nodes[parent]
                .memory
                .iter()
                .filter(|t| !self.nodes[n].memory.contains(t) && !self.has_match(alpha, &tests, t))
                .cloned()
                .collect();
            for t in candidates {
                self.emit(n, t);
            }
        }
        removed
    }
}
```

Both `alpha_memory` and `beta_node` prime newly created nodes from existing working memory and parent memories. That lets a program add rules after facts are already present, and it handles rules whose first condition is `not` (or rules with zero conditions) because `ROOT` starts with the single empty token `vec![]`.

## Compiling Rules into the Network

`src/compile.rs` walks each rule's LHS conditions from left to right, classifying each field constraint into one of three buckets:

- **Constant alpha test** (`AlphaTest::Const`) when the operand is a literal.
- **Intra-fact alpha test** (`AlphaTest::Intra`) when a variable was already bound earlier in the same pattern.
- **Join test** (`JoinTest`) when a variable was bound in an earlier positive pattern.

If a variable has not been seen before and appears with `=`, `analyze_pattern` records it as a new binding at `(token_len, field)`. Variables bound inside a `not` pattern stay local to that pattern and never enter the outer `Scope`.

```rust
//! Rule compiler: turns AST rules into alpha memories and beta nodes.

use std::collections::HashMap;
use std::rc::Rc;

use crate::ast::{Action, Condition, Expr, Operand, Pattern, RuleDef};
use crate::engine::{CAction, CRule, Engine};
use crate::expr::{CExpr, Func};
use crate::rete::{AlphaTest, JoinTest, NodeKind, ROOT};
use crate::value::CmpOp;

/// Variable scope while compiling one rule.
#[derive(Default)]
struct Scope {
    /// value variable -> (token index, field index)
    vars: HashMap<String, (usize, usize)>,
    /// fact-address variable -> (token index, schema)
    facts: HashMap<String, (usize, usize)>,
    /// RHS `let` variables -> local slot
    locals: HashMap<String, usize>,
}

struct PatternAnalysis {
    alpha_tests: Vec<AlphaTest>,
    join_tests: Vec<JoinTest>,
    /// variables first bound by this pattern -> field index
    bindings: Vec<(String, usize)>,
}

impl Engine {
    pub fn add_rule(&mut self, rule: &RuleDef) -> Result<(), String> {
        let ctx = |e: String| format!("rule '{}' (line {}): {}", rule.name, rule.line, e);
        if self.rules.iter().any(|r| r.name == rule.name) {
            return Err(ctx("duplicate rule name".into()));
        }
        let rule_idx = self.rules.len();
        let mut scope = Scope::default();
        let mut current = ROOT;
        let mut token_len = 0;

        for cond in &rule.conditions {
            match cond {
                Condition::Pattern { binding, pattern } => {
                    let schema = self.schema_id(&pattern.schema).map_err(ctx)?;
                    let pa = self.analyze_pattern(pattern, schema, &scope).map_err(ctx)?;
                    let alpha = self.net.alpha_memory(schema, pa.alpha_tests);
                    current = self.net.beta_node(current, NodeKind::Join { alpha, tests: pa.join_tests });
                    for (v, f) in pa.bindings {
                        scope.vars.insert(v, (token_len, f));
                    }
                    if let Some(b) = binding {
                        if scope.facts.contains_key(b) || scope.vars.contains_key(b) {
                            return Err(ctx(format!("variable ?{} bound twice", b)));
                        }
                        scope.facts.insert(b.clone(), (token_len, schema));
                    }
                    token_len += 1;
                }
                Condition::Not(pattern) => {
                    let schema = self.schema_id(&pattern.schema).map_err(ctx)?;
                    // bindings made inside a negated pattern are local to it
                    let pa = self.analyze_pattern(pattern, schema, &scope).map_err(ctx)?;
                    let alpha = self.net.alpha_memory(schema, pa.alpha_tests);
                    current = self.net.beta_node(current, NodeKind::Negative { alpha, tests: pa.join_tests });
                }
                Condition::Test(e) => {
                    let expr = self.compile_expr(e, &scope).map_err(ctx)?;
                    current = self.net.beta_node(current, NodeKind::Filter { expr });
                }
            }
        }

        let mut actions = Vec::new();
        for a in &rule.actions {
            actions.push(self.compile_action(a, &mut scope).map_err(ctx)?);
        }
        let crule = CRule {
            name: rule.name.clone(),
            salience: rule.salience,
            actions,
            num_locals: scope.locals.len(),
            production: 0,
        };
        // Push the rule before creating its production node: priming the node
        // may create activations that refer to it.
        self.rules.push(Rc::new(crule));
        let prod = self.net.beta_node(current, NodeKind::Production { rule: rule_idx });
        Rc::get_mut(&mut self.rules[rule_idx]).unwrap().production = prod;
        Ok(())
    }

    fn analyze_pattern(&self, p: &Pattern, schema: usize, scope: &Scope) -> Result<PatternAnalysis, String> {
        let sch = &self.schemas[schema];
        let mut out = PatternAnalysis { alpha_tests: vec![], join_tests: vec![], bindings: vec![] };
        let mut local: HashMap<String, usize> = HashMap::new();
        for c in &p.constraints {
            let field = sch
                .field_index(&c.field)
                .ok_or_else(|| format!("schema '{}' has no field '{}'", sch.name, c.field))?;
            let fty = sch.fields[field].ty;
            for (op, operand) in &c.terms {
                match operand {
                    Operand::Lit(v) => {
                        // numbers compare across int/float; other types must match
                        let numeric = v.as_f64().is_some()
                            && matches!(fty, crate::value::Type::Int | crate::value::Type::Float);
                        let value = if numeric {
                            v.clone()
                        } else {
                            v.clone()
                                .coerce(fty)
                                .map_err(|e| format!("field '{}.{}': {}", sch.name, c.field, e))?
                        };
                        out.alpha_tests.push(AlphaTest::Const { field, op: *op, value });
                    }
                    Operand::Var(v) => {
                        if let Some(&other) = local.get(v) {
                            out.alpha_tests.push(AlphaTest::Intra { field, op: *op, other });
                        } else if let Some(&(token_idx, token_field)) = scope.vars.get(v) {
                            out.join_tests.push(JoinTest { field, op: *op, token_idx, token_field });
                        } else if scope.facts.contains_key(v) {
                            return Err(format!(
                                "?{} is a fact address and cannot be used as a field value", v
                            ));
                        } else if *op == CmpOp::Eq {
                            local.insert(v.clone(), field);
                            out.bindings.push((v.clone(), field));
                        } else {
                            return Err(format!(
                                "variable ?{} used with '{}' before it is bound", v,
                                op.symbol()
                            ));
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    fn compile_expr(&self, e: &Expr, scope: &Scope) -> Result<CExpr, String> {
        Ok(match e {
            Expr::Lit(v) => CExpr::Lit(v.clone()),
            Expr::Var(v) => {
                if let Some(&i) = scope.locals.get(v) {
                    CExpr::Local(i)
                } else if let Some(&(k, f)) = scope.vars.get(v) {
                    CExpr::Slot(k, f)
                } else if scope.facts.contains_key(v) {
                    return Err(format!("?{} is a fact address; use ?{}.field to read a field", v, v));
                } else {
                    return Err(format!("unbound variable ?{}", v));
                }
            }
            Expr::Field(v, fname) => {
                let &(k, schema) =
                    scope.facts.get(v).ok_or_else(|| format!("?{} is not bound to a fact (use ?{} <- pattern)", v, v))?;
                let sch = &self.schemas[schema];
                let f = sch
                    .field_index(fname)
                    .ok_or_else(|| format!("schema '{}' has no field '{}'", sch.name, fname))?;
                CExpr::Slot(k, f)
            }
            Expr::Unary(op, a) => CExpr::Unary(*op, Box::new(self.compile_expr(a, scope)?)),
            Expr::Binary(op, a, b) => {
                CExpr::Binary(*op, Box::new(self.compile_expr(a, scope)?), Box::new(self.compile_expr(b, scope)?))
            }
            Expr::Call(name, args) => {
                let f = Func::lookup(name).ok_or_else(|| format!("unknown function '{}'", name))?;
                let (lo, hi) = f.arity();
                if args.len() < lo || args.len() > hi {
                    return Err(format!("function '{}' called with {} argument(s)", name, args.len()));
                }
                let args = args.iter().map(|a| self.compile_expr(a, scope)).collect::<Result<_, _>>()?;
                CExpr::Call(f, args)
            }
        })
    }

    fn compile_fields(
        &self,
        schema: usize,
        fields: &[(String, Expr)],
        scope: &Scope,
    ) -> Result<Vec<(usize, CExpr)>, String> {
        let sch = &self.schemas[schema];
        let mut out: Vec<(usize, CExpr)> = Vec::new();
        for (name, e) in fields {
            let f = sch
                .field_index(name)
                .ok_or_else(|| format!("schema '{}' has no field '{}'", sch.name, name))?;
            if out.iter().any(|(g, _)| *g == f) {
                return Err(format!("field '{}' assigned twice", name));
            }
            out.push((f, self.compile_expr(e, scope)?));
        }
        Ok(out)
    }

    fn compile_action(&self, a: &Action, scope: &mut Scope) -> Result<CAction, String> {
        Ok(match a {
            Action::Assert { schema, fields } => {
                let s = self.schema_id(schema)?;
                CAction::Assert { schema: s, fields: self.compile_fields(s, fields, scope)? }
            }
            Action::Retract(v) => {
                let &(k, _) = scope.facts.get(v).ok_or_else(|| format!("retract: ?{} is not bound to a fact", v))?;
                CAction::Retract(k)
            }
            Action::Modify { var, fields } => {
                let &(k, s) = scope.facts.get(var).ok_or_else(|| format!("modify: ?{} is not bound to a fact", var))?;
                CAction::Modify { token_idx: k, fields: self.compile_fields(s, fields, scope)? }
            }
            Action::Print(args) => {
                CAction::Print(args.iter().map(|e| self.compile_expr(e, scope)).collect::<Result<_, _>>()?)
            }
            Action::Let(v, e) => {
                let ce = self.compile_expr(e, scope)?;
                if scope.vars.contains_key(v) || scope.facts.contains_key(v) {
                    return Err(format!("let: ?{} is already bound on the LHS", v));
                }
                let n = scope.locals.len();
                let idx = *scope.locals.entry(v.clone()).or_insert(n);
                CAction::Let(idx, ce)
            }
            Action::Halt => CAction::Halt,
        })
    }
}
```

Because join tests refer to `(token_idx, token_field)` rather than variable names, two rules that use different variable names for the same join condition (for example `?v` in one rule and `?w` in another) produce identical `JoinTest` vectors and share the same beta node automatically.

## Working Memory, Agenda, and RHS Execution

`src/engine.rs` ties the schemas, compiled rules, and Rete network together. It manages fact IDs, deduplicates identical facts via `fact_keys`, runs the recognize-act loop, executes RHS actions, and formats network dumps and statistics.

Notice one subtle detail in `Engine::fire`: before running any RHS action, it copies the matched WMEs' field vectors into `snapshot`. If the first action retracts a matched fact and a later action prints a variable from that fact, `snapshot` still holds the value. When `modify ?p(...)` runs, it retracts the old WME, inserts a new WME with the updated fields, and updates both `token[*token_idx]` and `snapshot[*token_idx]` so later actions in the same rule (like `print("... Now ", ?p.age, " years old.")`) see the new value.

```rust
//! Engine: schemas, working memory, agenda / conflict resolution and RHS execution.

use std::collections::HashMap;
use std::rc::Rc;

use crate::ast::{FieldDef, Program};
use crate::expr::{CExpr, Env};
use crate::rete::{AlphaTest, Network, NodeId, NodeKind, WmeId, Wme, ROOT};
use crate::value::Value;

#[derive(Debug, Clone)]
pub struct Schema {
    pub name: String,
    pub fields: Vec<FieldDef>,
}

impl Schema {
    pub fn field_index(&self, name: &str) -> Option<usize> {
        self.fields.iter().position(|f| f.name == name)
    }
}

#[derive(Debug, Clone)]
pub enum CAction {
    Assert { schema: usize, fields: Vec<(usize, CExpr)> },
    Retract(usize),
    Modify { token_idx: usize, fields: Vec<(usize, CExpr)> },
    Print(Vec<CExpr>),
    Let(usize, CExpr),
    Halt,
}

#[derive(Debug)]
pub struct CRule {
    pub name: String,
    pub salience: i64,
    pub actions: Vec<CAction>,
    pub num_locals: usize,
    pub production: NodeId,
}

pub struct Engine {
    pub schemas: Vec<Schema>,
    schema_index: HashMap<String, usize>,
    pub rules: Vec<Rc<CRule>>,
    pub net: Network,
    next_wme: WmeId,
    fact_keys: HashMap<String, WmeId>,
    pub trace: bool,
    /// When `Some`, output lines are captured here instead of printed.
    pub capture: Option<Vec<String>>,
    pub fired: u64,
    halted: bool,
}

struct RhsEnv<'a> {
    snapshot: &'a [Vec<Value>],
    locals: &'a [Value],
}

impl Env for RhsEnv<'_> {
    fn slot(&self, k: usize, f: usize) -> Value {
        self.snapshot[k][f].clone()
    }
    fn local(&self, i: usize) -> Value {
        self.locals[i].clone()
    }
}

struct NoEnv;
impl Env for NoEnv {
    fn slot(&self, _: usize, _: usize) -> Value {
        unreachable!()
    }
    fn local(&self, _: usize) -> Value {
        unreachable!()
    }
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

impl Engine {
    pub fn new() -> Self {
        Engine {
            schemas: vec![],
            schema_index: HashMap::new(),
            rules: vec![],
            net: Network::new(),
            next_wme: 1,
            fact_keys: HashMap::new(),
            trace: false,
            capture: None,
            fired: 0,
            halted: false,
        }
    }

    // ------------------------------------------------------------------ loading

    pub fn load_program(&mut self, p: &Program) -> Result<(), String> {
        for s in &p.schemas {
            self.add_schema(&s.name, s.fields.clone())
                .map_err(|e| format!("line {}: {}", s.line, e))?;
        }
        for r in &p.rules {
            self.add_rule(r)?;
        }
        for f in &p.facts {
            let ctx = |e: String| format!("fact at line {}: {}", f.line, e);
            let schema = self.schema_id(&f.schema).map_err(ctx)?;
            let sch = &self.schemas[schema];
            let mut vals = Vec::new();
            for (name, e) in &f.fields {
                let idx = sch
                    .field_index(name)
                    .ok_or_else(|| ctx(format!("schema '{}' has no field '{}'", sch.name, name)))?;
                let ce = self.compile_const(e).map_err(ctx)?;
                vals.push((idx, ce.eval(&NoEnv).map_err(ctx)?));
            }
            self.assert_fact(schema, vals).map_err(ctx)?;
        }
        Ok(())
    }

    fn compile_const(&self, e: &crate::ast::Expr) -> Result<CExpr, String> {
        use crate::ast::Expr;
        Ok(match e {
            Expr::Lit(v) => CExpr::Lit(v.clone()),
            Expr::Var(v) | Expr::Field(v, _) => return Err(format!("variable ?{} not allowed in facts", v)),
            Expr::Unary(op, a) => CExpr::Unary(*op, Box::new(self.compile_const(a)?)),
            Expr::Binary(op, a, b) => {
                CExpr::Binary(*op, Box::new(self.compile_const(a)?), Box::new(self.compile_const(b)?))
            }
            Expr::Call(name, args) => {
                let f = crate::expr::Func::lookup(name).ok_or_else(|| format!("unknown function '{}'", name))?;
                CExpr::Call(f, args.iter().map(|a| self.compile_const(a)).collect::<Result<_, _>>()?)
            }
        })
    }

    pub fn add_schema(&mut self, name: &str, fields: Vec<FieldDef>) -> Result<(), String> {
        if self.schema_index.contains_key(name) {
            return Err(format!("duplicate schema '{}'", name));
        }
        self.schema_index.insert(name.to_string(), self.schemas.len());
        self.schemas.push(Schema { name: name.to_string(), fields });
        Ok(())
    }

    pub fn schema_id(&self, name: &str) -> Result<usize, String> {
        self.schema_index.get(name).copied().ok_or_else(|| format!("unknown fact type '{}'", name))
    }

    // ------------------------------------------------------------------ working memory

    fn out(&mut self, line: String) {
        match &mut self.capture {
            Some(buf) => buf.push(line),
            None => println!("{}", line),
        }
    }

    fn check_net_errors(&mut self) -> Result<(), String> {
        if self.net.errors.is_empty() {
            Ok(())
        } else {
            let e = self.net.errors.join("; ");
            self.net.errors.clear();
            Err(e)
        }
    }

    pub fn format_fact(&self, w: &Wme) -> String {
        let sch = &self.schemas[w.schema];
        let fields: Vec<String> =
            sch.fields.iter().zip(&w.fields).map(|(f, v)| format!("{}: {}", f.name, v.repr())).collect();
        format!("f-{} {}({})", w.id, sch.name, fields.join(", "))
    }

    fn fact_key(schema: usize, fields: &[Value]) -> String {
        let parts: Vec<String> = fields.iter().map(|v| v.key()).collect();
        format!("{}|{}", schema, parts.join("|"))
    }

    /// Assert a fact given (field index, value) pairs; missing fields take defaults.
    /// Returns the id of the new fact, or of the existing identical fact.
    pub fn assert_fact(&mut self, schema: usize, values: Vec<(usize, Value)>) -> Result<WmeId, String> {
        let sch = &self.schemas[schema];
        let mut fields: Vec<Option<Value>> = vec![None; sch.fields.len()];
        for (i, v) in values {
            let fd = &sch.fields[i];
            fields[i] = Some(v.coerce(fd.ty).map_err(|e| format!("field '{}.{}': {}", sch.name, fd.name, e))?);
        }
        let fields: Vec<Value> = fields
            .into_iter()
            .zip(&sch.fields)
            .map(|(v, fd)| v.or_else(|| fd.default.clone()).unwrap_or_else(|| fd.ty.default_value()))
            .collect();
        self.insert_wme(schema, fields)
    }

    fn insert_wme(&mut self, schema: usize, fields: Vec<Value>) -> Result<WmeId, String> {
        let key = Self::fact_key(schema, &fields);
        if let Some(&existing) = self.fact_keys.get(&key) {
            return Ok(existing);
        }
        let id = self.next_wme;
        self.next_wme += 1;
        self.fact_keys.insert(key, id);
        let wme = Wme { id, schema, fields };
        if self.trace {
            let s = format!("  ==> {}", self.format_fact(&wme));
            self.out(s);
        }
        self.net.add_wme(wme);
        self.check_net_errors()?;
        Ok(id)
    }

    /// Retract a fact; returns false if it does not exist.
    pub fn retract_fact(&mut self, id: WmeId) -> Result<bool, String> {
        let Some(w) = self.net.wmes.get(&id) else { return Ok(false) };
        let key = Self::fact_key(w.schema, &w.fields);
        let desc = if self.trace { Some(format!("  <== {}", self.format_fact(w))) } else { None };
        self.fact_keys.remove(&key);
        if let Some(s) = desc {
            self.out(s);
        }
        self.net.remove_wme(id);
        self.check_net_errors()?;
        Ok(true)
    }

    pub fn facts(&self) -> impl Iterator<Item = &Wme> {
        self.net.wmes.values()
    }

    // ------------------------------------------------------------------ inference

    /// Pick the activation with the highest salience, then the most recent one.
    fn select(&self) -> Option<usize> {
        self.net
            .agenda
            .iter()
            .enumerate()
            .max_by_key(|(_, a)| (self.rules[a.rule].salience, a.seq))
            .map(|(i, _)| i)
    }

    /// Run the recognize-act cycle. Returns the number of rules fired.
    pub fn run(&mut self, max_fires: Option<u64>) -> Result<u64, String> {
        self.halted = false;
        let mut n = 0;
        while !self.halted {
            if max_fires.is_some_and(|m| n >= m) {
                break;
            }
            let Some(idx) = self.select() else { break };
            let act = self.net.agenda.swap_remove(idx);
            n += 1;
            self.fired += 1;
            self.fire(act.rule, act.token)?;
        }
        Ok(n)
    }

    fn fire(&mut self, rule_idx: usize, mut token: Vec<WmeId>) -> Result<(), String> {
        let rule = self.rules[rule_idx].clone();
        let ctx = |e: String| format!("runtime error in rule '{}': {}", rule.name, e);
        if self.trace {
            let ids: Vec<String> = token.iter().map(|id| format!("f-{}", id)).collect();
            let s = format!("FIRE {} {}: {}", self.fired, rule.name, ids.join(", "));
            self.out(s);
        }
        let mut snapshot: Vec<Vec<Value>> = token.iter().map(|id| self.net.wmes[id].fields.clone()).collect();
        let mut locals = vec![Value::Bool(false); rule.num_locals];

        for action in &rule.actions {
            match action {
                CAction::Assert { schema, fields } => {
                    let env = RhsEnv { snapshot: &snapshot, locals: &locals };
                    let vals = eval_fields(fields, &env).map_err(ctx)?;
                    self.assert_fact(*schema, vals).map_err(ctx)?;
                }
                CAction::Retract(k) => {
                    self.retract_fact(token[*k]).map_err(ctx)?;
                }
                CAction::Modify { token_idx, fields } => {
                    let id = token[*token_idx];
                    let Some(w) = self.net.wmes.get(&id) else {
                        return Err(ctx(format!("modify of fact f-{} which no longer exists", id)));
                    };
                    let schema = w.schema;
                    let mut new_fields = w.fields.clone();
                    let env = RhsEnv { snapshot: &snapshot, locals: &locals };
                    for (f, v) in eval_fields(fields, &env).map_err(ctx)? {
                        let fd = &self.schemas[schema].fields[f];
                        new_fields[f] = v.coerce(fd.ty).map_err(|e| ctx(format!("field '{}': {}", fd.name, e)))?;
                    }
                    self.retract_fact(id).map_err(ctx)?;
                    let new_id = self.insert_wme(schema, new_fields.clone()).map_err(ctx)?;
                    token[*token_idx] = new_id;
                    snapshot[*token_idx] = new_fields;
                }
                CAction::Print(args) => {
                    let env = RhsEnv { snapshot: &snapshot, locals: &locals };
                    let mut s = String::new();
                    for a in args {
                        s.push_str(&a.eval(&env).map_err(ctx)?.to_string());
                    }
                    self.out(s);
                }
                CAction::Let(i, e) => {
                    let env = RhsEnv { snapshot: &snapshot, locals: &locals };
                    let v = e.eval(&env).map_err(ctx)?;
                    locals[*i] = v;
                }
                CAction::Halt => self.halted = true,
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------ introspection

    pub fn stats(&self) -> String {
        let mut counts = [0usize; 4];
        let mut tokens = 0;
        for n in &self.net.nodes {
            tokens += n.memory.len();
            match n.kind {
                NodeKind::Root => {}
                NodeKind::Join { .. } => counts[0] += 1,
                NodeKind::Negative { .. } => counts[1] += 1,
                NodeKind::Filter { .. } => counts[2] += 1,
                NodeKind::Production { .. } => counts[3] += 1,
            }
        }
        format!(
            "schemas: {}  rules: {}  facts: {}  fired: {}\n\
             alpha memories: {} (shared {} times)\n\
             beta nodes: {} join, {} negative, {} filter, {} production (shared {} times)\n\
             tokens stored: {}  agenda size: {}",
            self.schemas.len(),
            self.rules.len(),
            self.net.wmes.len(),
            self.fired,
            self.net.alphas.len(),
            self.net.shared_alphas,
            counts[0],
            counts[1],
            counts[2],
            counts[3],
            self.net.shared_nodes,
            tokens,
            self.net.agenda.len()
        )
    }

    fn describe_alpha(&self, a: usize) -> String {
        let am = &self.net.alphas[a];
        let sch = &self.schemas[am.schema];
        let tests: Vec<String> = am
            .tests
            .iter()
            .map(|t| match t {
                AlphaTest::Const { field, op, value } => {
                    format!("{} {} {}", sch.fields[*field].name, op.symbol(), value.repr())
                }
                AlphaTest::Intra { field, op, other } => {
                    format!("{} {} {}", sch.fields[*field].name, op.symbol(), sch.fields[*other].name)
                }
            })
            .collect();
        if tests.is_empty() {
            format!("α{} {}", a, sch.name)
        } else {
            format!("α{} {}[{}]", a, sch.name, tests.join(", "))
        }
    }

    /// Human-readable dump of the beta network tree.
    pub fn network_dump(&self) -> String {
        let mut out = String::new();
        self.dump_node(ROOT, 0, &mut out);
        out
    }

    fn dump_node(&self, id: NodeId, depth: usize, out: &mut String) {
        let n = &self.net.nodes[id];
        let indent = "  ".repeat(depth);
        let join_desc = |alpha: usize, tests: &Vec<crate::rete::JoinTest>| {
            let sch = &self.schemas[self.net.alphas[alpha].schema];
            let ts: Vec<String> = tests
                .iter()
                .map(|t| format!("{} {} #{}.{}", sch.fields[t.field].name, t.op.symbol(), t.token_idx, t.token_field))
                .collect();
            if ts.is_empty() {
                self.describe_alpha(alpha)
            } else {
                format!("{} on {}", self.describe_alpha(alpha), ts.join(", "))
            }
        };
        let desc = match &n.kind {
            NodeKind::Root => "root".to_string(),
            NodeKind::Join { alpha, tests } => format!("join {}", join_desc(*alpha, tests)),
            NodeKind::Negative { alpha, tests } => format!("not {}", join_desc(*alpha, tests)),
            NodeKind::Filter { .. } => "test".to_string(),
            NodeKind::Production { rule } => format!("=> rule '{}'", self.rules[*rule].name),
        };
        let mem = if matches!(n.kind, NodeKind::Production { .. }) {
            String::new()
        } else {
            format!("  [{} tokens]", n.memory.len())
        };
        out.push_str(&format!("{}#{} {}{}\n", indent, id, desc, mem));
        for &c in &n.children {
            self.dump_node(c, depth + 1, out);
        }
    }
}

fn eval_fields(fields: &[(usize, CExpr)], env: &dyn Env) -> Result<Vec<(usize, Value)>, String> {
    fields.iter().map(|(f, e)| Ok((*f, e.eval(env)?))).collect()
}
```

Wrapping each `CRule` in `Rc<CRule>` lets `fire` clone a cheap reference-counted handle to the rule while holding `&mut self` to mutate working memory during action execution.

## Command-Line Interface

`src/main.rs` parses flags (`--trace`, `--wm`, `--stats`, `--network`, `--max-fires N`), loads the `.rete` file, runs the engine, and exits with status 0 on success or non-zero on error.

```rust
use std::process::ExitCode;

const USAGE: &str = "\
usage: rete [options] FILE.rete

Runs a Rete-based forward-chaining expert system defined in FILE.

options:
  --trace         show rule firings and fact assertions/retractions
  --wm            print the final working memory
  --stats         print Rete network statistics
  --network       print the Rete network structure
  --max-fires N   stop after N rule firings
  -h, --help      show this help";

fn main() -> ExitCode {
    let mut file = None;
    let (mut trace, mut wm, mut stats, mut network) = (false, false, false, false);
    let mut max_fires = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--trace" => trace = true,
            "--wm" => wm = true,
            "--stats" => stats = true,
            "--network" => network = true,
            "--max-fires" => match args.next().and_then(|n| n.parse().ok()) {
                Some(n) => max_fires = Some(n),
                None => {
                    eprintln!("rete: --max-fires requires a number");
                    return ExitCode::from(2);
                }
            },
            "-h" | "--help" => {
                println!("{}", USAGE);
                return ExitCode::SUCCESS;
            }
            s if s.starts_with('-') => {
                eprintln!("rete: unknown option {}\n{}", s, USAGE);
                return ExitCode::from(2);
            }
            _ if file.is_none() => file = Some(a),
            _ => {
                eprintln!("rete: only one input file is supported\n{}", USAGE);
                return ExitCode::from(2);
            }
        }
    }
    let Some(file) = file else {
        eprintln!("{}", USAGE);
        return ExitCode::from(2);
    };

    let src = match std::fs::read_to_string(&file) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("rete: cannot read {}: {}", file, e);
            return ExitCode::from(1);
        }
    };

    let mut engine = match rete::load(&src) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("{}: {}", file, e);
            return ExitCode::from(1);
        }
    };
    engine.trace = trace;

    if network {
        println!("--- Rete network ---");
        print!("{}", engine.network_dump());
        println!("--------------------");
    }

    let result = engine.run(max_fires);

    if wm {
        println!("--- Working memory ({} facts) ---", engine.net.wmes.len());
        for w in engine.facts() {
            println!("{}", engine.format_fact(w));
        }
    }
    if stats {
        println!("--- Statistics ---");
        println!("{}", engine.stats());
    }
    match result {
        Ok(_) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{}: {}", file, e);
            ExitCode::from(1)
        }
    }
}
```

## Running the Engine

Build the release binary and run `example1.rete` with `--stats`:

```sh
cargo build --release
./target/release/rete --stats example1.rete
```

Terminal output:

```text
Happy birthday Erin! Now 18 years old.
Alice is the mother of Dave
Alice is the mother of Carol
Carol is the mother of Frank
Carol is the mother of Erin
Bob is a grandparent of Gina
Alice is a grandparent of Gina
Bob is a grandparent of Frank
Alice is a grandparent of Frank
Erin and Frank are siblings
Big age gap between Erin and Frank: 6 years
Bob is a grandparent of Erin
Alice is a grandparent of Erin
Carol and Dave are siblings
Big age gap between Carol and Dave: 5 years
Gina is an adult with no children
Erin is an adult with no children
--- Statistics ---
schemas: 5  rules: 8  facts: 22  fired: 24
alpha memories: 9 (shared 8 times)
beta nodes: 12 join, 3 negative, 2 filter, 8 production (shared 2 times)
tokens stored: 43  agenda size: 0
```

To inspect the compiled Rete network after initial facts load (before any rules fire), run:

```sh
./target/release/rete --network --max-fires 0 example1.rete
```

Terminal output:

```text
--- Rete network ---
#0 root  [1 tokens]
  #1 join α0 birthday  [1 tokens]
    #2 join α1 person on name == #0.0  [1 tokens]
      #3 => rule 'celebrate-birthday'
  #4 join α2 person[age >= 18, status == unknown]  [5 tokens]
    #5 => rule 'classify-adult'
  #6 join α3 person[age < 18, status == unknown]  [2 tokens]
    #7 => rule 'classify-minor'
  #8 join α4 parent-of  [7 tokens]
    #9 join α4 parent-of on parent == #0.1  [6 tokens]
      #10 not α5 grandparent-of on grandparent == #0.0, grandchild == #1.1  [6 tokens]
        #11 => rule 'grandparent'
    #12 join α4 parent-of on parent == #0.0, child != #0.1  [6 tokens]
      #13 test  [3 tokens]
        #14 not α6 sibling-of on a == #0.1, b == #1.1  [3 tokens]
          #15 => rule 'siblings'
    #16 join α7 person[gender == female] on name == #0.0  [4 tokens]
      #17 => rule 'mother'
  #18 join α6 sibling-of  [0 tokens]
    #19 join α1 person on name == #0.0  [0 tokens]
      #20 join α1 person on name == #0.1  [0 tokens]
        #21 test  [0 tokens]
          #22 => rule 'older-sibling-gap'
  #23 join α8 person[status == adult]  [0 tokens]
    #24 not α4 parent-of on parent == #0.0  [0 tokens]
      #25 => rule 'no-children'
--------------------
```

## Interpreting the Results

The execution trace and network dump show each part of the Rete theory at work:

- **Salience and `modify` propagation.** `celebrate-birthday` has salience `100`, so it fires first. Before it fires, Erin has `age: 17`, which placed her in node `#6` (`classify-minor`, `[2 tokens]`). `modify ?p(age: ?a + 1)` retracts Erin's old WME and inserts a new WME with `age: 18`. Retraction removes Erin's pending activation from `classify-minor`, and insertion puts her into `#4` (`classify-adult`). When `no-children` (salience `-10`) fires at the end, Erin is reported as an adult with no children, and the age gap between Erin (18) and Frank (12) is 6 years rather than 5.
- **Alpha memory sharing.** The 8 rules contain 17 pattern occurrences across their conditions, yet the compiler builds only 9 alpha memories and reuses existing ones 8 times. For example, `\alpha_4`$ (`parent-of` with no constant tests) feeds five separate beta nodes (`#8`, `#9`, `#12`, and the negative node `#24`), and `\alpha_1`$ (`person`) feeds `#2`, `#19`, and `#20`.
- **Beta node sharing.** Node `#8` (`join α4 parent-of`) has three children: `#9` (`grandparent`), `#12` (`siblings`), and `#16` (`mother`). All three rules begin with an unconstrained `parent-of` pattern, so the compiler shares node `#8` across all three instead of duplicating its 7 tokens three times.
- **Negation and termination.** In `grandparent` and `siblings`, the `not` nodes (`#10` and `#14`) block re-deriving an already asserted `grandparent-of` or `sibling-of` fact. In `no-children`, node `#24` (`not α4 parent-of on parent == #0.0`) passes only adults whose name never appears as a parent in `\alpha_4`$, producing Gina and Erin.
- **Agenda exhaustion.** The engine stops after 24 rule firings with 22 facts in working memory, 43 stored tokens across the beta tree, and `agenda size: 0`.

## Wrap Up

This chapter built a complete Rete-based forward-chaining expert system in Rust with zero external crates. Separating single-fact filtering (the alpha network) from multi-fact joins (the beta network) avoids recomputing unchanged matches on every cycle, while sharing identical alpha memories and beta prefixes avoids duplicate work across rules. Descending right-activation order prevents duplicate tokens when one fact enters multiple levels of the same rule, and prefix-based token storage keeps retraction and negation updates exact.

## Practice Exercises

1. **Hash-indexed join nodes.** In `src/rete.rs`, `left_activate` and `right_activate` scan every item in an alpha memory or parent beta memory (`O(|A|)`$ or `O(|B|)`$). Add a hash index on equality join tests (`CmpOp::Eq`) so equijoins look up matching WMEs and tokens in `O(1)`$ average time. Benchmark the speedup on `example3.rete` with `goal(n: 80)`.
2. **Per-WME token index for fast retraction.** `Network::remove_wme` currently scans every beta node's memory to drop tokens containing the retracted WME. Add a map `wme_tokens: HashMap<WmeId, Vec<NodeId>>` (or store parent/child token links as in Doorenbos 1995) so retraction touches only the nodes that actually hold tokens referencing `id`.
3. **Add `exists` conditions.** Implement `exists type(...)` in `src/ast.rs`, `src/parser.rs`, `src/compile.rs`, and `src/rete.rs`. A rule with `exists person(status: minor)` should fire at most once regardless of how many matching `person` facts exist, and retracting one minor should not retract the activation as long as another minor remains.
4. **Support `or` conditions.** Extend the parser and compiler so a rule can contain `or { ... | ... }` branches by desugaring each branch into a separate compiled production sharing the same RHS actions. Write an integration test verifying that both branches fire independently and respect refraction.
5. **LEX and MEA conflict resolution.** Replace `Engine::select` with a pluggable conflict resolution strategy supporting `depth` (current default), `breadth` (oldest activation first), and `lex` (compare the recency of all WMEs in the token in descending order of WME ID, as in OPS5). Add a `--strategy` CLI flag to `src/main.rs`.
