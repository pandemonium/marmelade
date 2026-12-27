//! Positions, in both directions.
//!
//! The compiler counts rows and columns from one, in characters. LSP counts lines
//! and characters from zero, in UTF-16 code units. Every crossing goes through here.

use lsp_types::{Position, Range};
use marmelade_compiler::lexer::SourceLocation;

/// A compiler span (1-based, counted in characters) as an LSP range (0-based,
/// counted in UTF-16 code units). A node that recorded how far it reaches underlines
/// exactly that; one that did not -- `end == location` -- falls back to the name
/// starting there, which is what every position in the tree used to mean.
pub fn range_at(source: Option<&str>, location: SourceLocation, end: SourceLocation) -> Range {
    let line = location.row.saturating_sub(1);
    let column = location.column.saturating_sub(1) as usize;

    let Some(text) = source.and_then(|source| source.lines().nth(line as usize)) else {
        let start = Position::new(line, column as u32);
        return Range::new(start, Position::new(line, column as u32 + 1));
    };

    // A node that knows how far it reaches underlines exactly that. Only the ones
    // that do not -- anything the parser did not build the extent of -- fall back to
    // guessing at the name that starts here.
    if end != location {
        let characters = text.chars().collect::<Vec<_>>();
        let start = utf16_units(&characters[..column.min(characters.len())]);
        if end.row != location.row {
            // Multi-line: underline to the end of the starting line, which is as much
            // as one range on one line can say.
            return Range::new(
                Position::new(line, start),
                Position::new(line, utf16_units(&characters)),
            );
        }
        let stop = (end.column.saturating_sub(1) as usize).min(characters.len());
        return Range::new(
            Position::new(line, start),
            Position::new(line, utf16_units(&characters[..stop])),
        );
    }

    let characters = text.chars().collect::<Vec<_>>();
    let column = column.min(characters.len());
    let width = characters[column..]
        .iter()
        .take_while(|character| is_name_character(**character))
        .count()
        .max(1);

    let start = utf16_units(&characters[..column]);
    let end = start + utf16_units(&characters[column..(column + width).min(characters.len())]);

    Range::new(Position::new(line, start), Position::new(line, end))
}

/// As the lexer sees an identifier (`is_identifier_continuation`) -- and, as the
/// lexer does, `λ` and `∀` are not part of one. They are alphabetic (Greek), so a
/// scan that trusts `is_alphanumeric` walks straight off the front of `λself` onto
/// the binder, and then nothing lines up.
pub fn is_name_character(character: char) -> bool {
    (character.is_alphanumeric() || character == '_' || character == '\'')
        && character != 'λ'
        && character != '∀'
}

pub fn utf16_units(characters: &[char]) -> u32 {
    characters.iter().map(|c| c.len_utf16() as u32).sum()
}

/// The part of the cursor's line before its UTF-16 position.
pub fn before_cursor(text: &str, position: Position) -> Option<&str> {
    let line = text.lines().nth(position.line as usize)?;
    let mut units = 0;
    for (offset, character) in line.char_indices() {
        if units >= position.character {
            return Some(&line[..offset]);
        }
        units += character.len_utf16() as u32;
    }
    Some(line)
}

/// A cursor position in the compiler's terms -- 1-based, counted in characters --
/// whether or not it is on a name. This is what a span lookup takes: a node's extent
/// contains positions that no name starts at.
pub fn location_at(text: &str, position: Position) -> Option<SourceLocation> {
    let line = text.lines().nth(position.line as usize)?;

    let mut utf16 = 0;
    let mut column = 0;
    for character in line.chars() {
        if utf16 >= position.character {
            break;
        }
        utf16 += character.len_utf16() as u32;
        column += 1;
    }

    Some(SourceLocation {
        row: position.line + 1,
        column: column + 1,
    })
}

/// Where the name under `position` starts, in the compiler's terms -- or `None` if
/// the cursor is not on a name.
///
/// This is what stands in for spans: a `Variable` node is annotated with the
/// position of its identifier's first character, so a cursor anywhere in the name
/// has to be walked back to that character before anything can be looked up.
pub fn name_start(text: &str, position: Position) -> Option<SourceLocation> {
    let line = text.lines().nth(position.line as usize)?;
    let characters = line.chars().collect::<Vec<_>>();

    // The cursor's UTF-16 offset, as an index into `characters`.
    let mut utf16 = 0;
    let mut at = characters.len();
    for (index, character) in characters.iter().enumerate() {
        if utf16 >= position.character {
            at = index;
            break;
        }
        utf16 += character.len_utf16() as u32;
    }
    if utf16 < position.character {
        at = characters.len();
    }

    // A cursor just past the end of a name still means that name.
    let at = if at > 0 && !characters.get(at).is_some_and(|c| is_name_character(*c)) {
        at - 1
    } else {
        at
    };
    if !characters.get(at).is_some_and(|c| is_name_character(*c)) {
        return None;
    }

    let mut start = at;
    while start > 0 && is_name_character(characters[start - 1]) {
        start -= 1;
    }

    Some(SourceLocation {
        row: position.line + 1,
        column: start as u32 + 1,
    })
}

/// The word written *at* `column`, and where it ends -- nothing if what stands there
/// is not a name. Unlike `bound_name`, this never skips ahead: an occurrence that is
/// not on a word (an operator, say) has no word, and saying otherwise would claim the
/// next one.
pub fn word_at(line: &str, column: u32) -> Option<(String, usize)> {
    let at = line
        .char_indices()
        .nth(column as usize - 1)
        .map(|(byte, _)| byte)?;
    if !line[at..].starts_with(is_name_character) {
        return None;
    }

    let end = line[at..]
        .find(|character| !is_name_character(character))
        .map_or(line.len(), |offset| at + offset);
    Some((line[at..end].to_owned(), end))
}

/// The name a binder introduces, and where it ends: the first word at or after
/// `column` that is not the keyword introducing it. A binder is recorded at the
/// token that binds -- `let origin`, `λself` -- and the name is what follows.
pub fn bound_name(line: &str, column: u32) -> Option<(String, usize)> {
    const INTRODUCERS: [&str; 5] = ["let", "let*", "let+", "lambda", "λ"];

    let mut at = line
        .char_indices()
        .nth(column as usize - 1)
        .map(|(byte, _)| byte)
        .unwrap_or(line.len());

    while at < line.len() {
        let rest = &line[at..];
        let Some(start) = rest.find(is_name_character) else {
            return None;
        };
        let from = at + start;
        let end = line[from..]
            .find(|character| !is_name_character(character))
            .map_or(line.len(), |offset| from + offset);

        let word = &line[from..end];
        if !INTRODUCERS.contains(&word) {
            return Some((word.to_owned(), end));
        }
        at = end;
    }

    None
}

/// Where the word `name` is written, at or after `location` on its line.
///
/// A position in the tree is not always the position of the name being asked about:
/// an occurrence is recorded at the head of its path (`Console.prompt` is one node at
/// the `C`, `self.Requires.Strength` two projections at the `s`), and a binder is
/// recorded at the keyword that introduces it (`let origin`, `λself`). Replacing "the
/// name at that place" would replace the wrong word in every one of those. The word
/// that *is* the name is the one to edit.
pub fn word_named(text: &str, location: SourceLocation, name: &str) -> Option<Range> {
    let line = text.lines().nth(location.row as usize - 1)?;
    let characters = line.chars().collect::<Vec<_>>();
    let from = (location.column as usize - 1).min(characters.len());

    let mut first = None;
    let mut at = from;
    while at < characters.len() {
        if !is_name_character(characters[at]) {
            at += 1;
            continue;
        }

        let start = at;
        while at < characters.len() && is_name_character(characters[at]) {
            at += 1;
        }

        let range = Range::new(
            Position::new(location.row - 1, utf16_units(&characters[..start])),
            Position::new(location.row - 1, utf16_units(&characters[..at])),
        );
        if characters[start..at].iter().collect::<String>() == name {
            return Some(range);
        }
        first = first.or(Some(range));
    }

    first
}

/// The start of the *dotted* name under the cursor, and whether the cursor is on its
/// last segment.
///
/// A qualified name is one node in the tree, annotated at the position of its first
/// segment: `Console.prompt` is a single `Variable` at the `C`. So a cursor anywhere
/// in it has to be walked back to that first segment before anything resolves --
/// otherwise pressing go-to-definition on `prompt` finds nothing at all. Which
/// segment the cursor was on still matters, because the last one names the member
/// and the ones before it name the module.
pub fn dotted_name_start(text: &str, position: Position) -> Option<(SourceLocation, bool)> {
    let start = name_start(text, position)?;
    let line = text.lines().nth(position.line as usize)?;
    let characters = line.chars().collect::<Vec<_>>();

    let mut at = start.column as usize - 1;
    // Walk back over `segment.` pairs to the head of the path.
    while at >= 2 && characters[at - 1] == '.' && is_name_character(characters[at - 2]) {
        at -= 2;
        while at > 0 && is_name_character(characters[at - 1]) {
            at -= 1;
        }
    }

    // The cursor is on the last segment if no dot separates it from the end of the
    // path -- that is, if nothing follows the name it sits in but a non-path
    // character.
    let mut end = start.column as usize - 1;
    while end < characters.len() && is_name_character(characters[end]) {
        end += 1;
    }
    let last = !(end < characters.len()
        && characters[end] == '.'
        && characters
            .get(end + 1)
            .is_some_and(|c| is_name_character(*c)));

    Some((
        SourceLocation {
            row: start.row,
            column: at as u32 + 1,
        },
        last,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_before_the_cursor_counts_utf16_units() {
        assert_eq!(
            before_cursor("🐈 List.length", Position::new(0, 8)),
            Some("🐈 List.")
        );
    }

    #[test]
    fn a_cursor_inside_a_name_finds_where_it_starts() {
        let text = "mag2 :: Point -> Int := λp. p.X\n";
        // Anywhere in `Point` -- start, middle, and just past the end.
        for character in [8, 10, 13] {
            let start = name_start(text, Position::new(0, character)).expect("a name");
            assert_eq!(
                (start.row, start.column),
                (1, 9),
                "at character {character}"
            );
        }
    }

    #[test]
    fn any_segment_of_a_dotted_name_resolves_to_its_head() {
        let text = "  print_endline (Console.prompt greeting)\n";
        let head = text.find("Console").expect("the path") as u32;
        let member = text.find("prompt").expect("the member") as u32;

        let (on_module, module_is_last) =
            dotted_name_start(text, Position::new(0, head + 2)).expect("a name");
        assert_eq!(on_module.column, head + 1);
        assert!(!module_is_last, "`Console` is not the last segment");

        let (on_member, member_is_last) =
            dotted_name_start(text, Position::new(0, member + 2)).expect("a name");
        assert_eq!(
            on_member.column,
            head + 1,
            "the member resolves to the head of the path"
        );
        assert!(member_is_last, "`prompt` is the last segment");
    }

    #[test]
    fn a_lambda_is_not_part_of_the_name_it_binds() {
        let text = "  { display := λself.\n";
        // The character after the `λ`, in characters rather than bytes.
        let name = text.chars().position(|c| c == 'λ').expect("the binder") as u32 + 1;
        let start = name_start(text, Position::new(0, name + 2)).expect("a name");
        assert_eq!(
            start.column,
            name + 1,
            "`λ` is alphabetic, but it is not part of `self`"
        );
    }

    #[test]
    fn a_binder_dot_does_not_join_two_names() {
        let text = "f := λx. name\n";
        // In characters, not bytes: `λ` is two bytes and one column.
        let name = text.chars().position(|c| c == 'n').expect("the name") as u32;
        let (start, last) = dotted_name_start(text, Position::new(0, name + 1)).expect("a name");
        assert_eq!(start.column, name + 1, "`λx.` is not part of the path");
        assert!(last);
    }

    #[test]
    fn a_cursor_on_nothing_is_not_a_name() {
        let text = "mag2 :: Point -> Int\n";
        assert!(name_start(text, Position::new(0, 5)).is_none());
    }

    #[test]
    fn a_name_after_wide_characters_is_still_found() {
        let text = "f := λx. name\n";
        let at = text.chars().position(|c| c == 'n').expect("name") as u32;
        let start = name_start(text, Position::new(0, at + 2)).expect("a name");
        assert_eq!(start.column, at + 1);
    }
}
