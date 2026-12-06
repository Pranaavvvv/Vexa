//! Payload filters: the expression tree, a text syntax, and evaluation against JSON payloads.
//!
//! Syntax (keywords are case-insensitive):
//!
//! ```text
//! expr    := or
//! or      := and ("OR" and)*
//! and     := not ("AND" not)*
//! not     := "NOT" not | primary
//! primary := "(" expr ")" | field cmp scalar | field "IN" "[" scalar ("," scalar)* "]"
//!          | field "EXISTS"
//! cmp     := "=" | "==" | "!=" | "<" | "<=" | ">" | ">="
//! scalar  := "string" | number | true | false
//! field   := ident ("." ident)*        ident := [A-Za-z_][A-Za-z0-9_]*
//! ```
//!
//! Example: `category = "books" AND price < 20 AND (tags IN ["new", "sale"] OR NOT archived EXISTS)`.
//!
//! Semantics:
//! * A field path walks nested objects. If the value there is an array, a comparison matches
//!   when **any** element matches.
//! * Numbers compare as `f64` (so integers beyond 2^53 lose precision, consistently in
//!   evaluation and in indexes). Strings compare by bytes. Booleans support `=` and `!=` only.
//!   A comparison between different types is false.
//! * `a != v` means `NOT (a = v)`: it matches points where `a` is missing.
//! * `EXISTS` is true when the value is present, not `null`, and not an empty array.

use serde_json::Value;
use std::fmt;

/// Longest accepted filter text in bytes.
pub const MAX_FILTER_LEN: usize = 8 << 10;
/// Deepest accepted nesting.
pub const MAX_DEPTH: usize = 32;
/// Most values in one `IN` list.
pub const MAX_IN_VALUES: usize = 1024;
/// Longest field path in bytes.
pub const MAX_FIELD_LEN: usize = 128;

/// A literal.
#[derive(Debug, Clone, PartialEq)]
pub enum Scalar {
    /// String.
    Str(String),
    /// Number (finite).
    Num(f64),
    /// Boolean.
    Bool(bool),
}

/// Comparison operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpOp {
    /// `=`
    Eq,
    /// `!=` (`NOT =`)
    Ne,
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
}

impl CmpOp {
    fn as_str(self) -> &'static str {
        match self {
            CmpOp::Eq => "=",
            CmpOp::Ne => "!=",
            CmpOp::Lt => "<",
            CmpOp::Le => "<=",
            CmpOp::Gt => ">",
            CmpOp::Ge => ">=",
        }
    }
}

/// A filter expression.
#[derive(Debug, Clone, PartialEq)]
pub enum Filter {
    /// All must match (empty: true).
    And(Vec<Filter>),
    /// Any must match (empty: false).
    Or(Vec<Filter>),
    /// Negation.
    Not(Box<Filter>),
    /// `field op value`.
    Cmp {
        /// Field path.
        field: String,
        /// Operator.
        op: CmpOp,
        /// Literal.
        value: Scalar,
    },
    /// `field IN [values]`.
    In {
        /// Field path.
        field: String,
        /// Literals.
        values: Vec<Scalar>,
    },
    /// `field EXISTS`.
    Exists {
        /// Field path.
        field: String,
    },
}

/// A parse error with the byte offset where it was detected.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("filter syntax error at byte {pos}: {msg}")]
pub struct ParseError {
    /// Byte offset.
    pub pos: usize,
    /// Description.
    pub msg: String,
}

/// Looks up a dotted path in nested objects.
pub fn lookup<'a>(payload: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('.').try_fold(payload, |v, key| v.get(key))
}

/// The values a comparison looks at: the elements of an array, or the value itself.
pub fn elements(v: &Value) -> &[Value] {
    match v {
        Value::Array(a) => a,
        other => std::slice::from_ref(other),
    }
}

/// Whether a looked-up value counts as present for `EXISTS`.
pub fn present(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Array(a)) => !a.is_empty(),
        Some(_) => true,
    }
}

fn scalar_eq(v: &Value, s: &Scalar) -> bool {
    match (v, s) {
        (Value::String(a), Scalar::Str(b)) => a == b,
        (Value::Number(a), Scalar::Num(b)) => a.as_f64() == Some(*b),
        (Value::Bool(a), Scalar::Bool(b)) => a == b,
        _ => false,
    }
}

fn scalar_cmp(v: &Value, s: &Scalar) -> Option<std::cmp::Ordering> {
    match (v, s) {
        (Value::String(a), Scalar::Str(b)) => Some(a.as_str().cmp(b.as_str())),
        (Value::Number(a), Scalar::Num(b)) => a.as_f64()?.partial_cmp(b),
        _ => None,
    }
}

/// Whether `op` accepts ordering `o` (for the ordering operators).
pub fn op_accepts(op: CmpOp, o: std::cmp::Ordering) -> bool {
    use std::cmp::Ordering::*;
    match op {
        CmpOp::Lt => o == Less,
        CmpOp::Le => o != Greater,
        CmpOp::Gt => o == Greater,
        CmpOp::Ge => o != Less,
        CmpOp::Eq => o == Equal,
        CmpOp::Ne => o != Equal,
    }
}

impl Filter {
    /// Parses the text syntax.
    pub fn parse(text: &str) -> Result<Filter, ParseError> {
        if text.len() > MAX_FILTER_LEN {
            return Err(ParseError {
                pos: MAX_FILTER_LEN,
                msg: format!("filter longer than {MAX_FILTER_LEN} bytes"),
            });
        }
        let tokens = lex(text)?;
        let mut p = Parser {
            tokens,
            i: 0,
            depth: 0,
            end: text.len(),
        };
        let f = p.or()?;
        if let Some((pos, t)) = p.tokens.get(p.i) {
            return Err(ParseError {
                pos: *pos,
                msg: format!("unexpected {t:?}"),
            });
        }
        Ok(f)
    }

    /// Evaluates against a payload (`None`: the point has no payload).
    pub fn matches(&self, payload: Option<&Value>) -> bool {
        match self {
            Filter::And(fs) => fs.iter().all(|f| f.matches(payload)),
            Filter::Or(fs) => fs.iter().any(|f| f.matches(payload)),
            Filter::Not(f) => !f.matches(payload),
            Filter::Cmp { field, op, value } => {
                let v = payload.and_then(|p| lookup(p, field));
                match op {
                    CmpOp::Eq => v.is_some_and(|v| elements(v).iter().any(|e| scalar_eq(e, value))),
                    CmpOp::Ne => {
                        !v.is_some_and(|v| elements(v).iter().any(|e| scalar_eq(e, value)))
                    }
                    _ => v.is_some_and(|v| {
                        elements(v)
                            .iter()
                            .any(|e| scalar_cmp(e, value).is_some_and(|o| op_accepts(*op, o)))
                    }),
                }
            }
            Filter::In { field, values } => {
                payload.and_then(|p| lookup(p, field)).is_some_and(|v| {
                    elements(v)
                        .iter()
                        .any(|e| values.iter().any(|s| scalar_eq(e, s)))
                })
            }
            Filter::Exists { field } => present(payload.and_then(|p| lookup(p, field))),
        }
    }

    /// Evaluates against serialized JSON (unparseable or absent payloads are `None`).
    pub fn matches_bytes(&self, payload: Option<&[u8]>) -> bool {
        let v: Option<Value> = payload.and_then(|b| serde_json::from_slice(b).ok());
        self.matches(v.as_ref())
    }

    /// Fields referenced, in order of first appearance.
    pub fn fields(&self) -> Vec<&str> {
        let mut out = Vec::new();
        self.visit_fields(&mut out);
        out
    }

    fn visit_fields<'a>(&'a self, out: &mut Vec<&'a str>) {
        match self {
            Filter::And(fs) | Filter::Or(fs) => fs.iter().for_each(|f| f.visit_fields(out)),
            Filter::Not(f) => f.visit_fields(out),
            Filter::Cmp { field, .. } | Filter::In { field, .. } | Filter::Exists { field } => {
                if !out.contains(&field.as_str()) {
                    out.push(field);
                }
            }
        }
    }
}

impl fmt::Display for Scalar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Scalar::Str(s) => {
                f.write_str("\"")?;
                for c in s.chars() {
                    match c {
                        '"' => f.write_str("\\\"")?,
                        '\\' => f.write_str("\\\\")?,
                        c => write!(f, "{c}")?,
                    }
                }
                f.write_str("\"")
            }
            Scalar::Num(n) => write!(f, "{n:?}"),
            Scalar::Bool(b) => write!(f, "{b}"),
        }
    }
}

impl fmt::Display for Filter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let join = |f: &mut fmt::Formatter<'_>, fs: &[Filter], sep: &str| -> fmt::Result {
            f.write_str("(")?;
            for (i, x) in fs.iter().enumerate() {
                if i > 0 {
                    write!(f, " {sep} ")?;
                }
                write!(f, "{x}")?;
            }
            f.write_str(")")
        };
        match self {
            Filter::And(fs) => join(f, fs, "AND"),
            Filter::Or(fs) => join(f, fs, "OR"),
            Filter::Not(x) => write!(f, "NOT {x}"),
            Filter::Cmp { field, op, value } => write!(f, "{field} {} {value}", op.as_str()),
            Filter::In { field, values } => {
                write!(f, "{field} IN [")?;
                for (i, v) in values.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{v}")?;
                }
                f.write_str("]")
            }
            Filter::Exists { field } => write!(f, "{field} EXISTS"),
        }
    }
}

// ------------------------------------------------------------------ lexer

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Str(String),
    Num(f64),
    True,
    False,
    And,
    Or,
    Not,
    In,
    Exists,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Op(CmpOp),
}

fn is_keyword(s: &str) -> Option<Tok> {
    Some(match s.to_ascii_uppercase().as_str() {
        "AND" => Tok::And,
        "OR" => Tok::Or,
        "NOT" => Tok::Not,
        "IN" => Tok::In,
        "EXISTS" => Tok::Exists,
        "TRUE" => Tok::True,
        "FALSE" => Tok::False,
        _ => return None,
    })
}

/// Whether `s` is a valid field path (also used to validate index fields).
pub fn valid_field(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= MAX_FIELD_LEN
        && s.split('.').all(|part| {
            let mut b = part.bytes();
            b.next()
                .is_some_and(|c| c.is_ascii_alphabetic() || c == b'_')
                && b.all(|c| c.is_ascii_alphanumeric() || c == b'_')
                && is_keyword(part).is_none()
        })
}

fn lex(text: &str) -> Result<Vec<(usize, Tok)>, ParseError> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    let err = |pos: usize, msg: &str| ParseError {
        pos,
        msg: msg.into(),
    };
    while i < b.len() {
        let c = b[i];
        let start = i;
        match c {
            b' ' | b'\t' | b'\n' | b'\r' => {
                i += 1;
                continue;
            }
            b'(' | b')' | b'[' | b']' | b',' => {
                i += 1;
                out.push((
                    start,
                    match c {
                        b'(' => Tok::LParen,
                        b')' => Tok::RParen,
                        b'[' => Tok::LBracket,
                        b']' => Tok::RBracket,
                        _ => Tok::Comma,
                    },
                ));
            }
            b'=' | b'!' | b'<' | b'>' => {
                let next = b.get(i + 1).copied();
                let (op, len) = match (c, next) {
                    (b'=', Some(b'=')) => (CmpOp::Eq, 2),
                    (b'=', _) => (CmpOp::Eq, 1),
                    (b'!', Some(b'=')) => (CmpOp::Ne, 2),
                    (b'<', Some(b'=')) => (CmpOp::Le, 2),
                    (b'<', _) => (CmpOp::Lt, 1),
                    (b'>', Some(b'=')) => (CmpOp::Ge, 2),
                    (b'>', _) => (CmpOp::Gt, 1),
                    _ => return Err(err(start, "expected '!='")),
                };
                i += len;
                out.push((start, Tok::Op(op)));
            }
            b'"' => {
                i += 1;
                let mut s = String::new();
                loop {
                    let rest = &text[i..];
                    let Some(ch) = rest.chars().next() else {
                        return Err(err(start, "unterminated string"));
                    };
                    i += ch.len_utf8();
                    match ch {
                        '"' => break,
                        '\\' => {
                            let Some(e) = text[i..].chars().next() else {
                                return Err(err(start, "unterminated string"));
                            };
                            i += e.len_utf8();
                            match e {
                                '"' | '\\' => s.push(e),
                                'n' => s.push('\n'),
                                't' => s.push('\t'),
                                _ => return Err(err(i - 1, "unknown escape")),
                            }
                        }
                        ch => s.push(ch),
                    }
                }
                out.push((start, Tok::Str(s)));
            }
            b'-' | b'0'..=b'9' => {
                i += 1;
                while i < b.len()
                    && (b[i].is_ascii_digit()
                        || matches!(b[i], b'.' | b'e' | b'E')
                        || (matches!(b[i], b'+' | b'-') && matches!(b[i - 1], b'e' | b'E')))
                {
                    i += 1;
                }
                let n: f64 = text[start..i]
                    .parse()
                    .map_err(|_| err(start, "bad number"))?;
                if !n.is_finite() {
                    return Err(err(start, "number out of range"));
                }
                out.push((start, Tok::Num(n)));
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'.')
                {
                    i += 1;
                }
                let word = &text[start..i];
                match is_keyword(word) {
                    Some(t) => out.push((start, t)),
                    None if valid_field(word) => out.push((start, Tok::Ident(word.into()))),
                    None => return Err(err(start, "invalid field path")),
                }
            }
            _ => return Err(err(start, "unexpected character")),
        }
    }
    Ok(out)
}

// ----------------------------------------------------------------- parser

struct Parser {
    tokens: Vec<(usize, Tok)>,
    i: usize,
    depth: usize,
    end: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.tokens.get(self.i).map(|(_, t)| t)
    }

    fn pos(&self) -> usize {
        self.tokens.get(self.i).map_or(self.end, |(p, _)| *p)
    }

    fn fail<T>(&self, msg: impl Into<String>) -> Result<T, ParseError> {
        Err(ParseError {
            pos: self.pos(),
            msg: msg.into(),
        })
    }

    fn eat(&mut self, t: &Tok) -> bool {
        if self.peek() == Some(t) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn enter(&mut self) -> Result<(), ParseError> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return self.fail(format!("nesting deeper than {MAX_DEPTH}"));
        }
        Ok(())
    }

    fn or(&mut self) -> Result<Filter, ParseError> {
        let mut parts = vec![self.and()?];
        while self.eat(&Tok::Or) {
            parts.push(self.and()?);
        }
        Ok(if parts.len() == 1 {
            parts.pop().expect("one")
        } else {
            Filter::Or(parts)
        })
    }

    fn and(&mut self) -> Result<Filter, ParseError> {
        let mut parts = vec![self.not()?];
        while self.eat(&Tok::And) {
            parts.push(self.not()?);
        }
        Ok(if parts.len() == 1 {
            parts.pop().expect("one")
        } else {
            Filter::And(parts)
        })
    }

    fn not(&mut self) -> Result<Filter, ParseError> {
        if self.eat(&Tok::Not) {
            self.enter()?;
            let f = self.not()?;
            self.depth -= 1;
            return Ok(Filter::Not(Box::new(f)));
        }
        self.primary()
    }

    fn scalar(&mut self) -> Result<Scalar, ParseError> {
        let s = match self.peek() {
            Some(Tok::Str(s)) => Scalar::Str(s.clone()),
            Some(Tok::Num(n)) => Scalar::Num(*n),
            Some(Tok::True) => Scalar::Bool(true),
            Some(Tok::False) => Scalar::Bool(false),
            _ => return self.fail("expected a string, number, true or false"),
        };
        self.i += 1;
        Ok(s)
    }

    fn primary(&mut self) -> Result<Filter, ParseError> {
        if self.eat(&Tok::LParen) {
            self.enter()?;
            let f = self.or()?;
            self.depth -= 1;
            if !self.eat(&Tok::RParen) {
                return self.fail("expected ')'");
            }
            return Ok(f);
        }
        let field = match self.peek() {
            Some(Tok::Ident(f)) => f.clone(),
            _ => return self.fail("expected a field, NOT or '('"),
        };
        self.i += 1;
        match self.peek().cloned() {
            Some(Tok::Op(op)) => {
                self.i += 1;
                let value = self.scalar()?;
                if matches!(value, Scalar::Bool(_)) && !matches!(op, CmpOp::Eq | CmpOp::Ne) {
                    return self.fail("booleans support only = and !=");
                }
                Ok(Filter::Cmp { field, op, value })
            }
            Some(Tok::In) => {
                self.i += 1;
                if !self.eat(&Tok::LBracket) {
                    return self.fail("expected '['");
                }
                let mut values = vec![self.scalar()?];
                while self.eat(&Tok::Comma) {
                    values.push(self.scalar()?);
                    if values.len() > MAX_IN_VALUES {
                        return self.fail(format!("more than {MAX_IN_VALUES} IN values"));
                    }
                }
                if !self.eat(&Tok::RBracket) {
                    return self.fail("expected ']'");
                }
                Ok(Filter::In { field, values })
            }
            Some(Tok::Exists) => {
                self.i += 1;
                Ok(Filter::Exists { field })
            }
            _ => self.fail("expected a comparison, IN or EXISTS"),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests;
