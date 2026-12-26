//! `file:` URIs and paths, in both directions.
//!
//! Hand-rolled rather than pulled from a crate: the only scheme an editor sends
//! for a source file is `file:`, and percent-coding a path is a dozen lines.

use std::{
    path::{Path, PathBuf},
    str::FromStr,
};

use lsp_types::Uri;

/// The path a `file:` URI names, or `None` for any other scheme (an unsaved
/// scratch buffer, a file inside an archive) -- nothing this server can check.
pub fn to_path(uri: &Uri) -> Option<PathBuf> {
    let rest = uri.as_str().strip_prefix("file://")?;
    // `file:///path` has an empty authority; anything else is a remote host.
    let path = rest.strip_prefix('/').map(|path| format!("/{path}"))?;
    Some(PathBuf::from(percent_decode(&path)))
}

/// The `file:` URI for a path. Absolute paths only -- a relative one would name
/// a different file for the editor than it does for the server.
pub fn from_path(path: &Path) -> Option<Uri> {
    let path = path.to_str()?;
    Uri::from_str(&format!("file://{}", percent_encode(path))).ok()
}

fn percent_decode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut characters = text.chars();
    while let Some(character) = characters.next() {
        if character != '%' {
            out.push(character);
            continue;
        }
        let digits = characters.clone().take(2).collect::<String>();
        match u8::from_str_radix(&digits, 16) {
            Ok(byte) => {
                out.push(byte as char);
                characters.next();
                characters.next();
            }
            // A stray `%` is not an escape; keep it as written.
            Err(_) => out.push('%'),
        }
    }
    out
}

fn percent_encode(path: &str) -> String {
    path.chars()
        .map(|character| match character {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '-' | '.' | '_' | '~' | '/' => {
                character.to_string()
            }
            other => other
                .to_string()
                .bytes()
                .map(|byte| format!("%{byte:02X}"))
                .collect(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_survives_the_round_trip() {
        for path in [
            "/tmp/plain/Root.lady",
            "/tmp/with a space/Root.lady",
            "/tmp/ladies/lang/10_syntax/Root.lady",
        ] {
            let uri = from_path(Path::new(path)).expect("a URI");
            assert_eq!(to_path(&uri).as_deref(), Some(Path::new(path)));
        }
    }

    #[test]
    fn a_non_file_scheme_is_not_a_path() {
        let uri = Uri::from_str("untitled:Untitled-1").expect("a URI");
        assert_eq!(to_path(&uri), None);
    }
}
