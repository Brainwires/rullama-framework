//! Cutting text into the pieces that are synthesized one at a time.
//!
//! Speech should start quickly and then never run dry, so the pieces grow:
//! the first is the first sentence (cut at a clause mark when it is long),
//! and each later one may be half again as long as everything before it, up
//! to [`CHUNK_CHARS`]. While piece `n + 1` is being synthesized, pieces
//! `1..=n` are what is playing, so this keeps the audio ahead of the listener
//! on any machine that synthesizes at 2.5 times real time or better, without
//! paying the latency of a long first piece. Whole sentences are kept together
//! where the budget allows (the model's prosody is better across a sentence
//! than across two inferences), and the phoneme ids are split again if a piece
//! still turns out longer than the model's 510-token context (`vocab::split`).

/// The first piece is closed as soon as it has this many characters ("Yes."
/// alone is too short to carry the voice).
pub const FIRST_MIN_CHARS: usize = 12;
/// The first piece is cut at a clause mark when it would pass this (about six
/// seconds of speech: about a second of synthesis).
pub const FIRST_MAX_CHARS: usize = 100;
/// No later piece has a smaller budget than this.
pub const MIN_BUDGET_CHARS: usize = 60;
/// No piece passes this many characters (short of a single unbreakable word).
pub const CHUNK_CHARS: usize = 250;

/// Abbreviations whose full stop does not end a sentence.
const ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "fig", "approx",
    "inc", "ltd",
];

fn is_terminator(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '…')
}

/// Closing marks that still belong to the sentence that just ended.
fn is_closer(c: char) -> bool {
    matches!(c, '"' | '\'' | ')' | ']' | '”' | '’')
}

/// Whether the full stop that ends `before` is an abbreviation's or an
/// initial's ("J. R. R. Tolkien") rather than a sentence end.
fn is_abbreviation(before: &str) -> bool {
    let word = before
        .rsplit(|c: char| c.is_whitespace() || c == '(')
        .next()
        .unwrap_or("");
    let word = word.trim_end_matches('.');
    if word.chars().count() == 1 && word.chars().all(|c| c.is_alphabetic() && c.is_uppercase()) {
        return true;
    }
    let lower = word.to_lowercase();
    ABBREVIATIONS.contains(&lower.as_str())
}

/// `text` as sentences, in order, each trimmed and non-empty.
///
/// A sentence ends at `.`, `!`, `?` or `…` (with any closing quotes or
/// brackets) followed by whitespace, or at a line break. A full stop inside a
/// number or a name (`3.14`, `v0.8.2`, `main.rs`) is followed by no
/// whitespace and so never splits; one after a known abbreviation or a single
/// capital, or before a lower-case word, does not split either.
pub fn sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    let mut push = |from: usize, to: usize| {
        let s = text[from..to].trim();
        if !s.is_empty() {
            out.push(s.to_string());
        }
    };
    while let Some((i, c)) = chars.next() {
        if c == '\n' || c == '\r' {
            push(start, i);
            start = i + c.len_utf8();
            continue;
        }
        if !is_terminator(c) {
            continue;
        }
        // Take the whole run of terminators ("?!", "...") and closers.
        let mut end = i + c.len_utf8();
        while let Some(&(j, n)) = chars.peek() {
            if is_terminator(n) || is_closer(n) {
                end = j + n.len_utf8();
                chars.next();
            } else {
                break;
            }
        }
        let Some(&(_, next)) = chars.peek() else {
            break;
        };
        if !next.is_whitespace() {
            continue;
        }
        // The first character of what follows the whitespace.
        let after = text[end..].chars().find(|n| !n.is_whitespace());
        let single_stop = c == '.' && end == i + 1;
        if single_stop
            && (is_abbreviation(&text[start..i]) || after.is_some_and(|n| n.is_lowercase()))
        {
            continue;
        }
        push(start, end);
        start = end;
    }
    push(start, text.len());
    out
}

/// Byte offset just past the `chars`th character of `s` (its length when it
/// has fewer).
fn byte_at(s: &str, chars: usize) -> usize {
    s.char_indices().nth(chars).map_or(s.len(), |(i, _)| i)
}

fn is_clause_mark(c: char) -> bool {
    matches!(c, ',' | ';' | ':' | '—' | '–')
}

/// Where to cut `text` so the head has at most `max` characters: after the
/// last clause mark in reach that leaves a head of at least a third of `max`.
fn clause_cut(text: &str, max: usize) -> Option<usize> {
    let limit = byte_at(text, max);
    text[..limit]
        .char_indices()
        .filter(|(_, c)| is_clause_mark(*c))
        .map(|(i, c)| i + c.len_utf8())
        // A mark inside a number or a time (`1,000`, `12:30`) is not a pause.
        .filter(|&at| text[at..].starts_with(char::is_whitespace))
        .rfind(|&at| at >= limit / 3)
}

/// Cut one over-long sentence at clause marks, else at spaces, into pieces of
/// at most `max` characters (a single word longer than that stays whole).
fn split_long(sentence: &str, max: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = sentence.trim();
    while rest.chars().count() > max {
        let limit = byte_at(rest, max);
        let cut = clause_cut(rest, max)
            .or_else(|| {
                rest[..limit]
                    .rfind(char::is_whitespace)
                    .filter(|&at| at > 0)
            })
            .or_else(|| {
                // No break in reach: keep the whole word.
                rest[limit..].find(char::is_whitespace).map(|at| limit + at)
            })
            .unwrap_or(rest.len());
        let piece = rest[..cut].trim();
        if !piece.is_empty() {
            out.push(piece.to_string());
        }
        rest = rest[cut..].trim_start();
    }
    if !rest.is_empty() {
        out.push(rest.to_string());
    }
    out
}

/// The most characters the next piece may have, after `said` characters in
/// the pieces before it.
fn budget(said: usize) -> usize {
    if said == 0 {
        FIRST_MAX_CHARS
    } else {
        (said + said / 2).clamp(MIN_BUDGET_CHARS, CHUNK_CHARS)
    }
}

/// `text` as the pieces to synthesize, in order (see the module docs).
pub fn chunks(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut said = 0usize;
    let mut current = String::new();
    let mut current_len = 0usize;
    let mut close = |current: &mut String, current_len: &mut usize, said: &mut usize| {
        *said += *current_len;
        *current_len = 0;
        out.push(std::mem::take(current));
    };
    // What is left to place: sentences, and the tails of ones that were cut.
    let mut units: std::collections::VecDeque<String> = sentences(text)
        .into_iter()
        .flat_map(|s| split_long(&s, CHUNK_CHARS))
        .collect();
    while let Some(unit) = units.pop_front() {
        let len = unit.chars().count();
        let limit = budget(said);
        if current_len > 0 {
            let first = said == 0;
            // The first piece does not wait for a second sentence.
            let ready = first && current_len >= FIRST_MIN_CHARS;
            if !ready && current_len + 1 + len <= limit {
                current.push(' ');
                current.push_str(&unit);
                current_len += 1 + len;
                continue;
            }
            if !ready
                && first
                && let Some(cut) = clause_cut(&unit, limit.saturating_sub(current_len + 1))
            {
                // Still too short to stand alone, and the next sentence does
                // not fit: take that sentence's first clauses along.
                let (head, tail) = unit.split_at(cut);
                current.push(' ');
                current.push_str(head.trim());
                current_len = current.chars().count();
                units.push_front(tail.trim().to_string());
                continue;
            }
            close(&mut current, &mut current_len, &mut said);
            units.push_front(unit);
            continue;
        }
        if len > limit
            && let Some(cut) = clause_cut(&unit, limit)
        {
            // Too long for this piece: say its first clauses now, the rest next.
            let (head, tail) = unit.split_at(cut);
            current.push_str(head.trim());
            current_len = current.chars().count();
            close(&mut current, &mut current_len, &mut said);
            units.push_front(tail.trim().to_string());
            continue;
        }
        // It fits, or it has no clause to cut at: one piece of its own at most.
        current.push_str(&unit);
        current_len = len;
    }
    if current_len > 0 {
        close(&mut current, &mut current_len, &mut said);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_at_sentence_ends() {
        assert_eq!(
            sentences("The build passed. All 42 tests are green! Ship it?  Yes."),
            [
                "The build passed.",
                "All 42 tests are green!",
                "Ship it?",
                "Yes."
            ]
        );
        assert_eq!(
            sentences("One line\nand another\r\n\r\nthird"),
            ["One line", "and another", "third"]
        );
        assert_eq!(sentences("  no terminator  "), ["no terminator"]);
        assert!(sentences("").is_empty());
        assert!(sentences(" \n ").is_empty());
    }

    #[test]
    fn keeps_numbers_names_and_abbreviations_whole() {
        assert_eq!(
            sentences("Pi is 3.14 and the file is main.rs in v0.8.2. Done."),
            ["Pi is 3.14 and the file is main.rs in v0.8.2.", "Done."]
        );
        assert_eq!(
            sentences("Ask Dr. Smith, e.g. about J. R. Tolkien. He knows."),
            ["Ask Dr. Smith, e.g. about J. R. Tolkien.", "He knows."]
        );
        // A full stop before a lower-case word is not a sentence end.
        assert_eq!(
            sentences("It ran approx. ten times."),
            ["It ran approx. ten times."]
        );
    }

    #[test]
    fn keeps_quotes_and_runs_with_their_sentence() {
        assert_eq!(
            sentences("She said \"stop.\" Then left... Really?! Yes."),
            ["She said \"stop.\"", "Then left...", "Really?!", "Yes."]
        );
        assert_eq!(sentences("Wait… what"), ["Wait…", "what"]);
    }

    #[test]
    fn the_first_piece_is_the_first_sentence() {
        let text = "The build finished. All tests passed, and the refactor is done! Ship it?";
        let c = chunks(text);
        assert_eq!(c[0], "The build finished.");
        assert_eq!(c.join(" "), text);

        // A sentence too short to carry the voice takes the next one along.
        assert_eq!(
            chunks("Yes. That works for me. Go ahead."),
            ["Yes. That works for me.", "Go ahead."]
        );
        assert_eq!(chunks("Hi."), ["Hi."]);
        assert!(chunks("").is_empty());
        assert!(chunks(" \n ").is_empty());
    }

    #[test]
    fn pieces_grow_with_what_was_said_before() {
        assert_eq!(budget(0), FIRST_MAX_CHARS);
        assert_eq!(budget(19), MIN_BUDGET_CHARS);
        assert_eq!(budget(100), 150);
        assert_eq!(budget(10_000), CHUNK_CHARS);

        let sentence = "This sentence has exactly fifty characters in it!!";
        assert_eq!(sentence.chars().count(), 50);
        let text = [sentence; 12].join(" ");
        let c = chunks(&text);
        let lens: Vec<usize> = c.iter().map(|p| p.chars().count()).collect();
        // One sentence, then a budget of 75 (one), of 150 (two), of 250 (four, twice).
        assert_eq!(lens, [50, 50, 101, 203, 203]);
        assert_eq!(c.join(" "), text);
        // Each piece is no longer than half again what came before it (or the floor).
        let mut said = 0;
        for len in lens {
            assert!(len <= budget(said));
            said += len;
        }
    }

    #[test]
    fn a_long_sentence_is_cut_at_a_clause_to_start_sooner() {
        let text = "Done. All 42 tests passed in the second tile, and the refactoring of the \
                    wrapper is finished at last!";
        assert_eq!(
            chunks(text),
            [
                "Done. All 42 tests passed in the second tile,",
                "and the refactoring of the wrapper is finished at last!"
            ]
        );
        // The first sentence too, when it is long.
        let long = "After a careful look at every failing case in the suite, which took a while, \
                    I found the bug in the parser. Fixed.";
        let c = chunks(long);
        assert_eq!(
            c[0],
            "After a careful look at every failing case in the suite, which took a while,"
        );
        assert_eq!(c.join(" "), long);
        // No clause to cut at: the sentence stays whole.
        let plain = "This second sentence simply runs on and on without any pause in it at all.";
        assert_eq!(
            chunks(&format!("The build is done now. {plain}")),
            ["The build is done now.", plain]
        );
        // Marks inside numbers and times are not pauses.
        assert_eq!(clause_cut("It took 1,000 tries at 12:30 today", 30), None);
    }

    #[test]
    fn splits_an_over_long_sentence_at_clauses_then_spaces() {
        let clause = "alpha beta gamma delta epsilon zeta eta theta iota kappa";
        let long = format!("{}.", [clause; 8].join(", "));
        let pieces = split_long(&long, 120);
        assert!(pieces.len() > 3);
        assert!(pieces.iter().all(|p| p.chars().count() <= 120));
        assert!(pieces[..pieces.len() - 1].iter().all(|p| p.ends_with(',')));
        assert_eq!(pieces.join(" "), long);

        let words = ["word"; 100].join(" ");
        let pieces = split_long(&words, 49);
        assert!(pieces.iter().all(|p| p.chars().count() <= 49));
        assert_eq!(pieces.join(" "), words);

        // A single unbreakable word is kept whole; multi-byte text is cut on characters.
        let blob = "x".repeat(300);
        assert_eq!(split_long(&blob, 100), std::slice::from_ref(&blob));
        let accents = "é".repeat(30) + " " + &"ü".repeat(30);
        assert_eq!(split_long(&accents, 40).len(), 2);
    }
}
