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
