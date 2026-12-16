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
