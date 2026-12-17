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
