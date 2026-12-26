use std::{fmt, mem::discriminant};

#[derive(Debug)]
pub struct LexicalAnalyzer {
    location: SourceLocation,
    indentation_level: u32,
    indentation: Vec<u32>,
    paren_marks: Vec<usize>,
    /// Where a line began, when that line began with a comment. The offside
    /// decision is owed to the next real token, and is judged here rather than at
    /// the comment's end. See `scan_whitespace`.
    pending_layout_at: Option<SourceLocation>,
    output: Vec<Token>,
}

impl LexicalAnalyzer {
    pub fn tokens(&self) -> &[Token] {
        &self.output
    }

    pub fn tokenize(&mut self, mut input: &[char]) -> &[Token] {
        loop {
            input = match input {
                [c, ..] if c.is_whitespace() => self.scan_whitespace(input),
                ['(', '*', ..] => self.scan_block_comment(input),
                [c, remains @ ..] if is_special_symbol(*c) => {
                    self.emit(1, TokenKind::decode_reserved_words(c.to_string()), remains)
                }
                ['l', 'e', 't', '*', remains @ ..] => self.emit(
                    4,
                    TokenKind::Keyword(Keyword::Let(BindingOperator::Monadic)),
                    remains,
                ),
                ['l', 'e', 't', '+', remains @ ..] => self.emit(
                    4,
                    TokenKind::Keyword(Keyword::Let(BindingOperator::Applicative)),
                    remains,
                ),
                [c, ..] if is_identifier_prefix(*c) => self.scan_identifier(input),
                ['0', 'x', input @ ..] => {
                    self.location.move_right(2); // 0x
                    self.scan_hex_number(input)
                }
                ['#', c, ..] if is_number_prefix(*c) => {
                    self.location.move_right(1); // #
                    self.scan_number(&input[1..])
                }
                [c, ..] if is_number_prefix(*c) => self.scan_number(input),
                ['"', remains @ ..] => self.scan_text_literal(remains),
                ['\'', '\\', esc, '\'', remains @ ..] => self.emit(
                    4,
                    TokenKind::Literal(Literal::Char(decode_escape(*esc))),
                    remains,
                ),
                ['\'', c, '\'', remains @ ..] => {
                    self.emit(3, TokenKind::Literal(Literal::Char(*c)), remains)
                }

                [':', ':', '=', remains @ ..] => self.emit(3, TokenKind::TypeAssign, remains),
                [':', '=', remains @ ..] => self.emit(2, TokenKind::Assign, remains),
                [':', ':', remains @ ..] => self.emit(2, TokenKind::TypeAscribe, remains),
                ['-', '>', remains @ ..] => self.emit(2, TokenKind::Arrow, remains),
                ['|', '-', remains @ ..] => self.emit(2, TokenKind::TypeConstraint, remains),
                ['|', '>', remains @ ..] => self.emit(2, TokenKind::PipeForward, remains),

                ['>', '>', remains @ ..] => self.emit(2, TokenKind::ComposeForward, remains),
                ['>', '=', remains @ ..] => self.emit(2, TokenKind::Gte, remains),
                ['<', '=', remains @ ..] => self.emit(2, TokenKind::Lte, remains),
                ['>', remains @ ..] => self.emit(1, TokenKind::Gt, remains),
                ['<', remains @ ..] => self.emit(1, TokenKind::Lt, remains),

                ['∘', remains @ ..] => self.emit(1, TokenKind::ComposeBackward, remains),

                ['=', remains @ ..] => self.emit(1, TokenKind::Equals, remains),
                [',', remains @ ..] => self.emit(1, TokenKind::Comma, remains),
                ['(', ')', remains @ ..] => {
                    self.emit(2, TokenKind::Literal(Literal::Unit), remains)
                }
                ['(', remains @ ..] => {
                    self.paren_marks.push(self.indentation.len());
                    self.emit(1, TokenKind::LeftParen, remains)
                }
                [')', remains @ ..] => {
                    self.close_paren();
                    self.emit(1, TokenKind::RightParen, remains)
                }
                ['{', remains @ ..] => {
                    self.paren_marks.push(self.indentation.len());
                    self.emit(1, TokenKind::LeftBrace, remains)
                }
                ['}', remains @ ..] => {
                    self.close_paren();
                    self.emit(1, TokenKind::RightBrace, remains)
                }
                ['[', remains @ ..] => {
                    self.paren_marks.push(self.indentation.len());
                    self.emit(1, TokenKind::LeftBracket, remains)
                }
                [']', remains @ ..] => {
                    self.close_paren();
                    self.emit(1, TokenKind::RightBracket, remains)
                }
                ['?', '?', '?', remains @ ..] => self.emit(3, TokenKind::Hole, remains),
                ['_', remains @ ..] => self.emit(1, TokenKind::Underscore, remains),
                ['|', remains @ ..] => self.emit(1, TokenKind::Pipe, remains),
                [';', remains @ ..] => self.emit(1, TokenKind::Semicolon, remains),
                [':', remains @ ..] => self.emit(1, TokenKind::Colon, remains),
                ['.', remains @ ..] => self.emit(1, TokenKind::Period, remains),

                ['+', remains @ ..] => self.emit(1, TokenKind::Plus, remains),
                ['-', remains @ ..] => self.emit(1, TokenKind::Minus, remains),
                ['*', remains @ ..] => self.emit(1, TokenKind::Star, remains),
                ['/', remains @ ..] => self.emit(1, TokenKind::Slash, remains),
                ['%', remains @ ..] => self.emit(1, TokenKind::Percent, remains),

                [c, remains @ ..] => self.emit(1, TokenKind::Invalid(*c), remains),

                [] => {
                    self.emit(0, TokenKind::End, &[]);
                    break &self.output;
                }
            };
        }
    }

    fn scan_block_comment<'a>(&mut self, input: &'a [char]) -> &'a [char] {
        // `input` starts with the opening `(*`. A comment is whitespace: consume it up
        // to (and including) the first closing `*)`, advancing the source location over
        // its contents -- newlines included -- but WITHOUT emitting any layout tokens.
        // The interior of a comment must not drive the offside rule; layout for the
        // following token is decided by the next `scan_whitespace`/token at its real
        // position. Comments do not nest: a stray `(*` in the text (e.g. an operator
        // section like `(*2)` written in prose) is just more comment text.
        let mut remains = input;

        loop {
            remains = match remains {
                ['*', ')', rest @ ..] => {
                    self.location.move_right(2);
                    return rest;
                }
                ['\n', rest @ ..] => {
                    self.location.new_line();
                    rest
                }
                [_c, rest @ ..] => {
                    self.location.move_right(1);
                    rest
                }
                // Unterminated comment: consume to end of input.
                [] => return remains,
            };
        }
    }

    fn scan_identifier<'a>(&mut self, input: &'a [char]) -> &'a [char] {
        let (prefix, remains) = if let Some(end) = input[1..]
            .iter()
            .position(|c| !is_identifier_continuation(*c))
        {
            input.split_at(end + 1)
        } else {
            (input, &input[..0])
        };

        let identifier = prefix.iter().collect::<String>();
        // The width is `prefix`'s, not the `String`'s: columns are counted in
        // characters everywhere else in this lexer, and `String::len` is bytes. An
        // identifier holding any non-ASCII character would otherwise push every token
        // after it on the line to the right of where it is written.
        self.emit(
            prefix.len() as u32,
            TokenKind::decode_reserved_words(identifier),
            remains,
        )
    }

    /// Scan a text segment up to (but not including) the next unescaped `"` (end of the
    /// literal) or `` ` `` (an interpolation splice), decoding backslash escapes. Returns
    /// the decoded text, the number of SOURCE characters consumed (so escapes still
    /// advance the column correctly, even though the decoded text is shorter), and the
    /// terminating delimiter (`"`, `` ` ``, or `None` at end of input).
    ///
    /// A backslash escapes the delimiters, so `\"` and `` \` `` are literal characters
    /// rather than terminators; the usual `\n \t \r \0 \\` are decoded too. An unknown
    /// escape (`\x`) yields the character verbatim (`x`).
    fn scan_text_segment(input: &[char]) -> (String, usize, Option<char>) {
        let mut image = String::new();
        let mut consumed = 0;
        while let Some(&c) = input.get(consumed) {
            match c {
                '"' | '`' => return (image, consumed, Some(c)),
                '\\' if consumed + 1 < input.len() => {
                    image.push(decode_escape(input[consumed + 1]));
                    consumed += 2;
                }
                _ => {
                    image.push(c);
                    consumed += 1;
                }
            }
        }
        (image, consumed, None)
    }

    fn scan_text_literal<'a>(&mut self, input: &'a [char]) -> &'a [char] {
        // The opening `"` was taken from the input by the caller without moving the
        // location: every delimiter consumed here has to be stepped over explicitly,
        // or everything after it -- and everything *inside* an interpolation splice,
        // which is tokenised in place -- is reported a column or two to the left.
        // The literal's own token still starts at the quote.
        let quote = self.location;
        self.location.move_right(1);

        let (image, consumed, terminator) = Self::scan_text_segment(input);
        let mut content = &input[..consumed];
        let mut remains = &input[consumed..];

        match terminator {
            // A plain `"..."` literal (no interpolation), or an unterminated one at EOF.
            Some('"') => {
                let rest = self.emit_text_at(
                    quote,
                    content,
                    TokenKind::Literal(Literal::Text(image)),
                    &remains[1..],
                );
                self.location.move_right(1); // the closing `"`
                self.close_last_token();
                rest
            }
            None => self.emit_text_at(
                quote,
                content,
                TokenKind::Literal(Literal::Text(image)),
                remains,
            ),

            // An interpolation splice: emit the leading text, tokenize the `` `expr` ``,
            // then continue with the following segment (another splice, or the epilogue).
            _ => {
                let mut image = image;
                let mut at = quote;
                loop {
                    // remains starts with the opening `` ` ``.
                    remains = self.emit_text_at(
                        at,
                        content,
                        TokenKind::Interpolate(Interpolation::Interlude(Literal::Text(image))),
                        &remains[1..],
                    );
                    self.location.move_right(1); // the `` ` `` opening the splice

                    let (quoted_expression, after_expr) =
                        if let Some(end) = remains.iter().position(|&c| c == '`') {
                            (&remains[..end], &remains[end + 1..])
                        } else {
                            (remains, &remains[..0])
                        };
                    // Tokenised in place, so the splice's tokens carry their real
                    // positions -- which is what a diagnostic or a hover inside an
                    // interpolation points at.
                    self.tokenize(quoted_expression);
                    self.location.move_right(1); // the `` ` `` closing it
                    at = self.location;

                    let (segment, consumed, terminator) = Self::scan_text_segment(after_expr);
                    image = segment;
                    content = &after_expr[..consumed];
                    remains = &after_expr[consumed..];

                    match terminator {
                        // Another splice: loop and emit the next interlude.
                        Some('`') => continue,
                        // End of the literal (`"`), or unterminated at EOF: the epilogue.
                        Some('"') => {
                            let rest = self.emit_text_at(
                                at,
                                content,
                                TokenKind::Interpolate(Interpolation::Epilogue(Literal::Text(
                                    image,
                                ))),
                                &remains[1..],
                            );
                            self.location.move_right(1); // the closing `"`
                            self.close_last_token();
                            break rest;
                        }
                        _ => {
                            break self.emit_text_at(
                                at,
                                content,
                                TokenKind::Interpolate(Interpolation::Epilogue(Literal::Text(
                                    image,
                                ))),
                                remains,
                            );
                        }
                    }
                }
            }
        }
    }

    /// Emit a token spanning `content` source characters, advancing the location over
    /// them -- a real newline in the source bumps the row (a text literal may span
    /// lines), so tokens after a multiline literal keep correct positions. The token's
    /// position is the start of `content`. (Escapes still occupy their source columns:
    /// `content` is the raw source, so `\n` is two columns here, one real newline is a
    /// row.)
    fn emit_text<'a>(
        &mut self,
        content: &[char],
        token_type: TokenKind,
        remains: &'a [char],
    ) -> &'a [char] {
        self.emit_text_at(self.location, content, token_type, remains)
    }

    /// `emit_text`, for a token whose position is not where its content begins --
    /// a text literal starts at its quote, an interlude at the quote or backtick
    /// before it.
    fn emit_text_at<'a>(
        &mut self,
        at: SourceLocation,
        content: &[char],
        token_type: TokenKind,
        remains: &'a [char],
    ) -> &'a [char] {
        for &c in content {
            if c == '\n' {
                self.location.new_line();
            } else {
                self.location.move_right(1);
            }
        }
        self.output.push(Token {
            kind: token_type,
            position: at,
            end: self.location,
        });
        remains
    }

    /// Take the delimiter just stepped over into the token it closes. A text
    /// literal is emitted before its closing `"` is consumed -- the caller has to
    /// step over it -- so without this the literal's extent stops one character
    /// short of the quote that ends it.
    fn close_last_token(&mut self) {
        if let Some(last) = self.output.last_mut() {
            last.end = self.location;
        }
    }

    fn emit<'a>(&mut self, length: u32, token_type: TokenKind, remains: &'a [char]) -> &'a [char] {
        // A token abutting a comment's `*)` never re-enters `scan_whitespace`, so
        // settle anything that comment still owes.
        if let Some(at) = self.layout_position(self.location) {
            self.settle_layout(at);
        }
        let position = self.location;
        self.location.move_right(length);
        self.output.push(Token {
            kind: token_type,
            position,
            end: self.location,
        });
        remains
    }

    // This ought to merge itself with comments
    fn scan_whitespace<'a>(&mut self, input: &'a [char]) -> &'a [char] {
        let (whitespace_prefix, remains) =
            input.split_at(input.iter().take_while(|c| c.is_whitespace()).count());

        let next_location = self.compute_next_location(whitespace_prefix);

        // A comment is whitespace and must never drive the offside rule -- not even by
        // the column at which it happens to begin. If a comment follows this run of
        // whitespace, advance the location over it but DEFER the layout decision to the
        // next real token, whose own leading whitespace re-enters here. Otherwise a
        // comment that starts left of the enclosing block (e.g. at column 1 between two
        // indented statements) would emit a spurious dedent.
        if let ['(', '*', ..] = remains {
            // A comment decides no layout by itself. But if it *starts* a line, the
            // line's offside column is where the comment begins -- so remember it and
            // let the next real token settle the decision. Chained comments keep the
            // first one's column.
            if next_location.is_below(&self.location) {
                self.pending_layout_at.get_or_insert(next_location);
            }
            self.location = next_location;
        } else {
            self.update_location(next_location);
        }

        remains
    }

    fn compute_next_location(&self, whitespace: &[char]) -> SourceLocation {
        let mut next_location = self.location;

        for c in whitespace {
            match c {
                '\n' => next_location.new_line(),
                _c => next_location.move_right(1),
            }
        }

        next_location
    }

    fn update_location(&mut self, next: SourceLocation) {
        if let Some(at) = self.layout_position(next) {
            self.settle_layout(at);
        }

        self.location = next;
    }

    /// Where the offside decision for the token at `next` should be judged, if one is
    /// due at all.
    ///
    /// `self.location` is where the last comment ended, so a further line break means
    /// that comment sat alone on its line: it decides nothing, and the token's own line
    /// decides instead. Otherwise the comment runs into the token, the two share a
    /// logical line, and that line began at the comment -- however many lines the
    /// comment itself spanned.
    fn layout_position(&mut self, next: SourceLocation) -> Option<SourceLocation> {
        match self.pending_layout_at.take() {
            _ if next.is_below(&self.location) => Some(next),
            Some(at) => Some(at),
            None => None,
        }
    }

    /// Emit the layout implied by a line break, judged at `at` -- the column of the
    /// real token that follows it.
    fn settle_layout(&mut self, at: SourceLocation) {
        if at.is_left_of(self.indentation_level) {
            self.dedent_and_emit(at);
        } else if at.is_right_of(self.indentation_level) {
            self.indent_and_emit(at);
        } else {
            self.emit_layout(at, Layout::Newline);
        }
    }

    fn dedent_and_emit(&mut self, next: SourceLocation) {
        if next.is_left_of(self.indentation_level) {
            let enclosing = self.indentation.pop().unwrap();
            if next.is_right_of(enclosing) {
                // `next` lands between the enclosing level and the one we are leaving, so it is
                // a fresh indentation level -- not the enclosing block. Establish it here and
                // stop; the enclosing level stays on the stack.
                self.indentation.push(enclosing);
                self.indentation_level = next.column;
                self.emit_layout(next, Layout::Dedent);
            } else {
                self.indentation_level = enclosing;
                self.emit_layout(next.at_column(enclosing), Layout::Dedent);
                self.dedent_and_emit(next);
            }
        }
    }

    fn indent_and_emit(&mut self, next: SourceLocation) {
        self.indentation.push(self.indentation_level);
        self.indentation_level = next.column;
        self.emit_layout(next, Layout::Indent);
    }

    // Closing a bracket -- `)`, `}`, or `]` -- unwinds any indentation levels opened
    // inside it back to the depth recorded by its opener (`paren_marks`, a single stack
    // shared by all three bracket kinds since they nest). This keeps layout emitted
    // inside a bracketed group (e.g. a multi-line record literal `{ ... }` whose `{` is
    // not on its own indented line) from leaking a stray intermediate-level `Dedent`
    // past the closer, which would otherwise desync the enclosing declaration's layout.
    fn close_paren(&mut self) {
        if let Some(mark) = self.paren_marks.pop() {
            while self.indentation.len() > mark {
                self.indentation_level = self.indentation.pop().unwrap_or(self.indentation_level);
            }
        }
    }

    // Which location is the location of an Indent or Dedent?
    fn emit_layout(&mut self, location: SourceLocation, indentation: Layout) {
        if let Some(last) = self.output.last_mut() {
            if last.kind == TokenKind::Layout(Layout::Newline) {
                *last = Token {
                    kind: TokenKind::Layout(indentation),
                    position: location,
                    end: location,
                };
            } else {
                self.output.push(Token {
                    kind: TokenKind::Layout(indentation),
                    position: location,
                    end: location,
                });
            }
        }
    }

    fn scan_hex_number<'a>(&mut self, prefix: &'a [char]) -> &'a [char] {
        let (prefix, remains) =
            prefix.split_at(prefix.iter().take_while(|c| c.is_ascii_hexdigit()).count());

        // This has to be able to fail the tokenization here
        let prefix = prefix.iter().collect::<String>();
        let num = i64::from_str_radix(&prefix, 16).unwrap();

        self.emit(
            prefix.len() as u32,
            TokenKind::Literal(Literal::Integer(num)),
            remains,
        );

        remains
    }

    fn scan_number<'a>(&mut self, prefix: &'a [char]) -> &'a [char] {
        let mut buf = String::with_capacity(20);

        let (prefix, mut remains) =
            prefix.split_at(prefix.iter().take_while(|c| c.is_ascii_digit()).count());

        buf.extend(prefix.iter());

        let literal = if matches!(&remains, ['.', c, ..] if c.is_ascii_digit()) {
            buf.push('.');
            let prefix = &remains[1..];
            let (prefix, rem) =
                prefix.split_at(prefix.iter().take_while(|c| c.is_ascii_digit()).count());
            buf.extend(prefix.iter());
            remains = rem;
            Literal::Float(buf.parse().unwrap())
        } else {
            Literal::Integer(buf.parse().unwrap())
        };

        self.emit(buf.len() as u32, TokenKind::Literal(literal), remains);

        remains
    }
}

/// Decode the character following a backslash in a text or character literal.
/// `\n \t \r \0` map to the usual control characters; the delimiters, the escape
/// character itself, and any other escaped character all decode to themselves.
const fn decode_escape(escaped: char) -> char {
    match escaped {
        'n' => '\n',
        't' => '\t',
        'r' => '\r',
        '0' => '\0',
        other => other,
    }
}

const fn is_special_symbol(c: char) -> bool {
    matches!(c, '∀' | 'λ')
}

const fn is_number_prefix(c: char) -> bool {
    c.is_ascii_digit()
}

fn is_identifier_prefix(c: char) -> bool {
    c.is_alphabetic() || c == '_'
}

fn is_identifier_continuation(c: char) -> bool {
    c.is_alphabetic() || c == '_' || c.is_numeric() || c == '\''
}

impl Default for LexicalAnalyzer {
    fn default() -> Self {
        let location = SourceLocation::default();
        Self {
            location,
            indentation_level: location.column,
            indentation: Vec::default(),
            paren_marks: Vec::default(),
            pending_layout_at: None,
            output: Vec::default(), // This could actually be something a lot bigger.
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct SourceLocation {
    pub row: u32,
    pub column: u32,
}

impl SourceLocation {
    pub const fn new(row: u32, column: u32) -> Self {
        Self { row, column }
    }

    const fn move_right(&mut self, delta: u32) {
        self.column += delta;
    }

    const fn at_column(self, column: u32) -> Self {
        Self {
            row: self.row,
            column,
        }
    }

    const fn new_line(&mut self) {
        self.row += 1;
        self.column = 1;
    }

    pub const fn is_left_of(&self, indentation_level: u32) -> bool {
        self.column < indentation_level
    }

    pub const fn is_right_of(&self, indentation_level: u32) -> bool {
        self.column > indentation_level
    }

    pub const fn is_below(&self, rhs: &Self) -> bool {
        self.row > rhs.row
    }

    pub const fn is_same_block(&self, rhs: &Self) -> bool {
        self.column == rhs.column
    }

    pub const fn is_descendant_of(&self, rhs: &Self) -> bool {
        self.column > rhs.column && self.row >= rhs.row
    }
}

impl Default for SourceLocation {
    fn default() -> Self {
        Self { row: 1, column: 1 }
    }
}

// Flatten this?
// What does this hierarchy buy me?
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenKind {
    Equals,          // =
    TypeAssign,      // ::=
    TypeAscribe,     // ::
    TypeConstraint,  // |-
    PipeForward,     // |>
    ComposeForward,  // >>
    ComposeBackward, // ∘
    Assign,          // :=
    Arrow,           // ->
    Comma,           // ,
    LeftParen,       // (
    RightParen,      // )
    LeftBrace,       // {
    RightBrace,      // }
    LeftBracket,     // [
    RightBracket,    // ]
    Hole,            // ???
    Underscore,      // _
    Pipe,            // |
    DoubleQuote,     // "
    SingleQuote,     // '
    Colon,           // :
    Semicolon,       // ;
    Period,          // .
    Plus,            // +
    Minus,           // -
    Star,            // *
    Slash,           // /
    Percent,         // %
    Gte,             // >=
    Lte,             // <=
    Gt,              // >
    Lt,              // <

    Identifier(String),

    Keyword(Keyword),
    Literal(Literal),

    Interpolate(Interpolation),

    Layout(Layout),
    Invalid(char),
    End,
}

impl TokenKind {
    fn decode_reserved_words(id: String) -> Self {
        Keyword::try_from_identifier(&id).map_or_else(
            || {
                id.parse::<bool>().map_or_else(
                    |_| Self::Identifier(id),
                    |x| Self::Literal(Literal::Bool(x)),
                )
            },
            Self::Keyword,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Interpolation {
    Interlude(Literal),
    Epilogue(Literal),
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Operator {
    PipeForward,
    ComposeForward,
    ComposeBackward,

    Plus,
    Minus,
    Times,
    Division,
    Modulo,

    Equals,
    Gte,
    Lte,
    Gt,
    Lt,

    Tuple,
    Select,

    And,
    Or,
    Xor,

    Not,

    Juxtaposition,

    Ascribe,
}

impl Operator {
    pub const fn is_defined(token: &TokenKind) -> bool {
        Self::try_from(token).is_some()
    }

    pub const fn try_from(token: &TokenKind) -> Option<Self> {
        match token {
            TokenKind::Equals => Some(Self::Equals),
            TokenKind::PipeForward => Some(Self::PipeForward),
            TokenKind::ComposeForward => Some(Self::ComposeForward),
            TokenKind::ComposeBackward => Some(Self::ComposeBackward),
            TokenKind::Plus => Some(Self::Plus),
            TokenKind::Minus => Some(Self::Minus),
            TokenKind::Star => Some(Self::Times),
            TokenKind::Slash => Some(Self::Division),
            TokenKind::Percent => Some(Self::Modulo),
            TokenKind::Gte => Some(Self::Gte),
            TokenKind::Lte => Some(Self::Lte),
            TokenKind::Gt => Some(Self::Gt),
            TokenKind::Lt => Some(Self::Lt),
            TokenKind::Comma => Some(Self::Tuple),
            TokenKind::Period => Some(Self::Select),
            TokenKind::Keyword(Keyword::And) => Some(Self::And),
            TokenKind::Keyword(Keyword::Or) => Some(Self::Or),
            TokenKind::Keyword(Keyword::Xor) => Some(Self::Xor),
            TokenKind::Keyword(Keyword::Not) => Some(Self::Not),
            TokenKind::TypeAscribe => Some(Self::Ascribe),
            _otherwise => None,
        }
    }

    pub const fn is_right_associative(&self) -> bool {
        matches!(self, Self::ComposeBackward)
    }

    pub const fn precedence(&self) -> usize {
        match self {
            Self::Select => 26,
            Self::Juxtaposition => 25,

            Self::ComposeForward | Self::ComposeBackward => 20,

            Self::Times | Self::Division | Self::Modulo => 16,
            Self::Plus | Self::Minus => 15,

            Self::Tuple => 14,

            Self::Equals | Self::Gte | Self::Lte | Self::Gt | Self::Lt => 13,
            Self::Not => 12,

            Self::And => 11,
            Self::Xor | Self::Or => 10,

            Self::Ascribe => 8,
            Self::PipeForward => 7,
        }
    }

    pub const fn name(&self) -> &str {
        // These mappings are highly dubious
        match self {
            Self::PipeForward => "|>",
            Self::ComposeForward => ">>",
            Self::ComposeBackward => "∘",

            Self::Plus => "+",
            Self::Minus => "-",
            Self::Times => "*",
            Self::Division => "/",
            Self::Modulo => "%",

            Self::Equals => "=",
            Self::Gte => ">=",
            Self::Lte => "<=",
            Self::Gt => ">",
            Self::Lt => "<",

            Self::Tuple => ",",
            Self::Select => ".",

            Self::And => "and",
            Self::Or => "or",
            Self::Xor => "xor",
            Self::Not => "not",

            Self::Juxtaposition => "ap",
            Self::Ascribe => "::",
        }
    }

    /// The term-level name an infix operator desugars to when it is applied.
    /// The ordering operators route to the polymorphic, `Ord`-constrained
    /// `lt/gt/lte/gte` in the Prelude (which delegate to `compare`); `=` routes to
    /// the `Eq` method `eq` (whose primitive witnesses bottom out in `prim_eq`);
    /// every other operator still resolves to the like-named builtin.
    pub const fn term_name(&self) -> &str {
        match self {
            Self::PipeForward => "pipe_forward",
            Self::ComposeForward => "compose_forward",
            Self::ComposeBackward => "compose",
            Self::Lt => "lt",
            Self::Gt => "gt",
            Self::Lte => "lte",
            Self::Gte => "gte",
            Self::Equals => "eq",
            other => other.name(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Layout {
    Indent,
    Dedent,
    Newline,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum BindingOperator {
    Identity,
    Monadic,
    Applicative,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Keyword {
    Let(BindingOperator),
    In,

    If,
    Then,
    Else,

    Struct,
    Coproduct,
    Alias,
    Module,
    Use,

    Lambda,
    Forall,

    Deconstruct,
    Into,

    And,
    Or,
    Xor,
    Not,

    Where,

    Signature,
    Witness,
    Foreign,
    Opaque,
    Confined,
    Unconfined,
}

impl Keyword {
    /// Spellings that an editor can offer while source is being written.
    ///
    /// `lambda` and `forall` are the textual alternatives to `λ` and `∀`. The
    /// glyphs themselves are intentionally absent: once one has been inserted there
    /// is nothing left to complete.
    pub const COMPLETIONS: &[&str] = &[
        "let",
        "let*",
        "let+",
        "in",
        "if",
        "then",
        "else",
        "struct",
        "coproduct",
        "alias",
        "module",
        "use",
        "lambda",
        "forall",
        "deconstruct",
        "into",
        "and",
        "or",
        "xor",
        "not",
        "where",
        "signature",
        "witness",
        "foreign",
        "opaque",
        "confined",
        "unconfined",
    ];

    /// Whether a word is a keyword rather than a name. The language server asks this
    /// too: a cursor on `let` is not on a name, however much it looks like one.
    pub fn try_from_identifier(id: &str) -> Option<Self> {
        match id {
            "let" => Some(Self::Let(BindingOperator::Identity)),
            "in" => Some(Self::In),
            "if" => Some(Self::If),
            "then" => Some(Self::Then),
            "else" => Some(Self::Else),
            "struct" => Some(Self::Struct),
            "coproduct" => Some(Self::Coproduct),
            "alias" => Some(Self::Alias),
            "module" => Some(Self::Module),
            "use" => Some(Self::Use),
            "lambda" | "λ" => Some(Self::Lambda),
            "and" => Some(Self::And),
            "or" => Some(Self::Or),
            "xor" => Some(Self::Xor),
            "not" => Some(Self::Not),
            "forall" | "∀" => Some(Self::Forall),
            "deconstruct" => Some(Self::Deconstruct),
            "into" => Some(Self::Into),
            "where" => Some(Self::Where),
            "signature" => Some(Self::Signature),
            "witness" => Some(Self::Witness),
            "foreign" => Some(Self::Foreign),
            "opaque" => Some(Self::Opaque),
            "confined" => Some(Self::Confined),
            "unconfined" => Some(Self::Unconfined),
            _otherwise => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Literal {
    Integer(i64),
    Float(f64),
    Text(String),
    Bool(bool),
    Unit,
    Char(char),
}

impl Eq for Literal {}

#[derive(Debug, Clone)]
pub struct Token {
    pub kind: TokenKind,
    pub position: SourceLocation,
    /// One past the token's last character: where the next one would start if
    /// nothing separated them. This is what lets a parser hand a node the extent of
    /// what it parsed rather than only where it began.
    pub end: SourceLocation,
}

impl Token {
    pub const fn is_identifier(&self) -> bool {
        matches!(self.kind, TokenKind::Identifier(..))
    }

    pub const fn is_indent(&self) -> bool {
        matches!(self.kind, TokenKind::Layout(Layout::Indent))
    }

    pub const fn is_newline(&self) -> bool {
        matches!(self.kind, TokenKind::Layout(Layout::Newline))
    }

    pub const fn is_sequence_separator(&self) -> bool {
        matches!(
            self.kind,
            TokenKind::Layout(Layout::Newline) | TokenKind::Semicolon
        )
    }

    pub const fn is_dedent(&self) -> bool {
        matches!(self.kind, TokenKind::Layout(Layout::Dedent))
    }

    pub fn is_keyword(&self, keyword: Keyword) -> bool {
        self.kind == TokenKind::Keyword(keyword)
    }

    pub const fn location(&self) -> &SourceLocation {
        &self.position
    }

    pub const fn is_layout(&self) -> bool {
        matches!(self.kind, TokenKind::Layout(..))
    }

    pub const fn is_literal(&self) -> bool {
        matches!(self.kind, TokenKind::Literal(..))
    }

    pub const fn is_end(&self) -> bool {
        matches!(self.kind, TokenKind::End)
    }
}

impl fmt::Display for Layout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Indent => write!(f, "<Ind>"),
            Self::Dedent => write!(f, "<Ded>"),
            Self::Newline => write!(f, "<NL>"),
        }
    }
}

impl fmt::Display for Token {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<{} {}>", self.position, self.kind)
    }
}

impl fmt::Display for TokenKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Equals => write!(f, "="),
            Self::TypeAssign => write!(f, "::="),
            Self::TypeAscribe => write!(f, "::"),
            Self::TypeConstraint => write!(f, "|-"),
            Self::PipeForward => write!(f, "|>"),
            Self::ComposeForward => write!(f, ">>"),
            Self::ComposeBackward => write!(f, "∘"),
            Self::Assign => write!(f, ":="),
            Self::Arrow => write!(f, "->"),
            Self::Comma => write!(f, ","),
            Self::LeftParen => write!(f, "("),
            Self::RightParen => write!(f, ")"),
            Self::LeftBrace => write!(f, "{{"),
            Self::LeftBracket => write!(f, "["),
            Self::RightBracket => write!(f, "]"),
            Self::RightBrace => write!(f, "}}"),
            Self::Hole => write!(f, "???"),
            Self::Underscore => write!(f, "_"),
            Self::Pipe => write!(f, "|"),
            Self::DoubleQuote => write!(f, "\""),
            Self::SingleQuote => write!(f, "'"),
            Self::Colon => write!(f, ":"),
            Self::Semicolon => write!(f, ";"),
            Self::Period => write!(f, "."),
            Self::Plus => write!(f, "+"),
            Self::Minus => write!(f, "-"),
            Self::Star => write!(f, "*"),
            Self::Slash => write!(f, "/"),
            Self::Percent => write!(f, "%"),
            Self::Gte => write!(f, ">="),
            Self::Lte => write!(f, "<="),
            Self::Gt => write!(f, ">"),
            Self::Lt => write!(f, "<"),
            Self::Identifier(id) => write!(f, "{id}"),
            Self::Keyword(keyword) => write!(f, "{keyword}"),
            Self::Literal(literal) => write!(f, "{literal}"),
            Self::Interpolate(prefix) => write!(f, "{prefix}`"),
            Self::Layout(layout) => write!(f, "{layout}"),
            Self::Invalid(character) => write!(f, "invalid character {character:?}"),
            Self::End => write!(f, "<end of input>"),
        }
    }
}

impl fmt::Display for SourceLocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { row, column } = self;
        write!(f, "{row}:{column}")
    }
}

impl fmt::Display for Literal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Integer(x) => write!(f, "{x}"),
            Self::Float(x) => write!(f, "{x}"),
            Self::Text(x) => write!(f, "{x}"),
            Self::Bool(x) => write!(f, "{x}"),
            Self::Unit => write!(f, "()"),
            Self::Char(x) => write!(f, "{x}"),
        }
    }
}

impl fmt::Display for Interpolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Interlude(literal) => write!(f, "|{literal}"),
            Self::Epilogue(literal) => write!(f, "{literal}|"),
        }
    }
}

impl fmt::Display for Operator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PipeForward => write!(f, "|>"),
            Self::ComposeForward => write!(f, ">>"),
            Self::ComposeBackward => write!(f, "∘"),

            Self::Plus => write!(f, "+"),
            Self::Minus => write!(f, "-"),
            Self::Times => write!(f, "*"),
            Self::Division => write!(f, "/"),
            Self::Modulo => write!(f, "%"),

            Self::Equals => write!(f, "="),

            Self::Gte => write!(f, ">="),
            Self::Lte => write!(f, "<="),
            Self::Gt => write!(f, ">"),
            Self::Lt => write!(f, "<"),

            Self::Tuple => write!(f, ","),
            Self::Select => write!(f, "."),

            Self::And => write!(f, "and"),
            Self::Or => write!(f, "or"),
            Self::Xor => write!(f, "xor"),
            Self::Not => write!(f, "not"),

            Self::Juxtaposition => write!(f, "ap"),
            Self::Ascribe => write!(f, "::"),
        }
    }
}

impl fmt::Display for Keyword {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Let(op) => write!(f, "let{op}"),
            Self::In => write!(f, "in"),
            Self::If => write!(f, "if"),
            Self::Then => write!(f, "then"),
            Self::Else => write!(f, "else"),
            Self::Struct => write!(f, "struct"),
            Self::Coproduct => write!(f, "coproduct"),
            Self::Alias => write!(f, "alias"),
            Self::Module => write!(f, "module"),
            Self::Use => write!(f, "use"),
            Self::Lambda => write!(f, "lambda"),
            Self::And => write!(f, "and"),
            Self::Or => write!(f, "or"),
            Self::Xor => write!(f, "xor"),
            Self::Not => write!(f, "not"),
            Self::Forall => write!(f, "forall"),
            Self::Deconstruct => write!(f, "deconstruct"),
            Self::Into => write!(f, "into"),
            Self::Where => write!(f, "where"),
            Self::Signature => write!(f, "signature"),
            Self::Witness => write!(f, "witness"),
            Self::Foreign => write!(f, "foreign"),
            Self::Opaque => write!(f, "opaque"),
            Self::Confined => write!(f, "confined"),
            Self::Unconfined => write!(f, "unconfined"),
        }
    }
}

impl fmt::Display for BindingOperator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Identity => write!(f, ""),
            Self::Monadic => write!(f, "*"),
            Self::Applicative => write!(f, "+"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_pipeline_and_composition_operators() {
        let input = "x |> f >> g ∘ h".chars().collect::<Vec<_>>();
        let mut lexer = LexicalAnalyzer::default();
        let kinds = lexer
            .tokenize(&input)
            .iter()
            .filter(|token| !token.is_layout() && !token.is_end())
            .map(|token| token.kind.clone())
            .collect::<Vec<_>>();

        assert_eq!(
            kinds,
            vec![
                TokenKind::Identifier("x".to_owned()),
                TokenKind::PipeForward,
                TokenKind::Identifier("f".to_owned()),
                TokenKind::ComposeForward,
                TokenKind::Identifier("g".to_owned()),
                TokenKind::ComposeBackward,
                TokenKind::Identifier("h".to_owned()),
            ]
        );
    }

    fn char_literals(source: &str) -> Vec<char> {
        let input: Vec<char> = source.chars().collect();
        let mut lexer = LexicalAnalyzer::default();
        lexer
            .tokenize(&input)
            .iter()
            .filter_map(|token| match token.kind {
                TokenKind::Literal(Literal::Char(c)) => Some(c),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn plain_char_literal() {
        assert_eq!(char_literals("'a'"), vec!['a']);
    }

    #[test]
    fn escaped_char_literals_decode() {
        // Control escapes decode to their control character, exactly as in text literals.
        assert_eq!(char_literals(r"'\n'"), vec!['\n']);
        assert_eq!(char_literals(r"'\t'"), vec!['\t']);
        assert_eq!(char_literals(r"'\r'"), vec!['\r']);
        assert_eq!(char_literals(r"'\0'"), vec!['\0']);
    }

    #[test]
    fn escaped_delimiters_and_backslash() {
        // A quote or backslash can only appear in a char literal via an escape.
        assert_eq!(char_literals(r"'\''"), vec!['\'']);
        assert_eq!(char_literals(r"'\\'"), vec!['\\']);
    }

    #[test]
    fn unknown_escape_is_verbatim() {
        assert_eq!(char_literals(r"'\x'"), vec!['x']);
    }

    /// Everything inside `` `...` `` is tokenised in place, so its tokens have to
    /// carry their real columns -- a diagnostic, a hover or a jump inside an
    /// interpolation points at them. The delimiters (`"` and both backticks) are
    /// consumed from the input without being scanned, so each one has to be stepped
    /// over by hand; when they were not, everything in the splice was two columns
    /// to the left.
    #[test]
    fn an_interpolated_expression_keeps_its_real_columns() {
        let source = "  print_endline \"`four`\"\n";
        let characters = source.chars().collect::<Vec<_>>();
        let mut lexer = LexicalAnalyzer::default();
        let tokens = lexer.tokenize(&characters);

        let four = tokens
            .iter()
            .find(|token| matches!(&token.kind, TokenKind::Identifier(id) if id == "four"))
            .expect("the spliced identifier");

        // `  print_endline "` is 17 characters, then the backtick, so `four` is at 19.
        assert_eq!((four.position.row, four.position.column), (1, 19));

        // And the literal itself is still anchored at its opening quote.
        let interlude = tokens
            .iter()
            .find(|token| matches!(token.kind, TokenKind::Interpolate(..)))
            .expect("the interlude");
        assert_eq!(interlude.position.column, 17);
    }

    /// `String::len` is bytes; a column is a character. An identifier with a
    /// non-ASCII character in it used to advance the column by its byte length, so
    /// everything after it on the line was reported to the right of where it is
    /// written -- diagnostics included.
    #[test]
    fn a_wide_identifier_is_one_column_per_character() {
        let source = "  let l\u{e5}d\u{f6} = double 10 in\n";
        let characters = source.chars().collect::<Vec<_>>();
        let mut lexer = LexicalAnalyzer::default();
        let tokens = lexer.tokenize(&characters);

        let double = tokens
            .iter()
            .find(|token| matches!(&token.kind, TokenKind::Identifier(id) if id == "double"))
            .expect("the identifier after the wide one");

        // In characters, not bytes -- which is the whole point.
        let byte = source.find("double").expect("`double`");
        let expected = source[..byte].chars().count() as u32 + 1;
        assert_eq!(
            (double.position.row, double.position.column),
            (1, expected),
            "two two-byte characters must not move the next token two columns right"
        );
    }

    #[test]
    fn char_literal_advances_columns() {
        // `'\n'` is four source columns; the token after it must not have drifted.
        let input: Vec<char> = r"'\n' 'a'".chars().collect();
        let mut lexer = LexicalAnalyzer::default();
        let positions: Vec<u32> = lexer
            .tokenize(&input)
            .iter()
            .filter(|t| matches!(t.kind, TokenKind::Literal(Literal::Char(_))))
            .map(|t| t.position.column)
            .collect();
        // Columns are 1-based: `'\n'` spans columns 1-4, a space is column 5, `'a'`
        // starts at column 6. With the old length-1 advance the second token drifted to 3.
        assert_eq!(positions, vec![1, 6]);
    }
}
