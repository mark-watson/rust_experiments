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
