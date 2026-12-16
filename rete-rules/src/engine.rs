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
