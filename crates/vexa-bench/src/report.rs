//! Writing result files: JSON (source of truth) plus a markdown table generated from it.

use serde::Serialize;
use std::io;
use std::path::Path;

/// Writes `value` as pretty JSON to `dir/name.json` and `markdown` to `dir/name.md`.
pub fn write_result<T: Serialize>(
    dir: &Path,
    name: &str,
    value: &T,
    markdown: &str,
) -> io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let json = serde_json::to_string_pretty(value).map_err(io::Error::other)?;
    std::fs::write(dir.join(format!("{name}.json")), json + "\n")?;
    std::fs::write(dir.join(format!("{name}.md")), markdown)?;
    Ok(())
}

/// Renders a markdown table.
pub fn table(headers: &[&str], rows: &[Vec<String>]) -> String {
    let mut s = format!("| {} |\n|", headers.join(" | "));
    for _ in headers {
        s.push_str("---|");
    }
    s.push('\n');
    for r in rows {
        s.push_str(&format!("| {} |\n", r.join(" | ")));
    }
    s
}
