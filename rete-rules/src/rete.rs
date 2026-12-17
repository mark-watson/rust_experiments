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
