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
