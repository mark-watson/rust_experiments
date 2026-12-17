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
