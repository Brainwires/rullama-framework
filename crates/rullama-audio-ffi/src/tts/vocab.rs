//! Kokoro's phoneme vocabulary: the symbol → token id table from the model's
//! `config.json` (hexgrad/Kokoro-82M, Apache-2.0).
//!
//! The model reads a sequence of these ids with a pad id (0) on both ends, at
//! most [`MAX_TOKENS`] of them between the pads.

/// The most phoneme tokens one inference takes (the context is 512 with the
/// two pads).
pub const MAX_TOKENS: usize = 510;

/// The pad token that starts and ends every input.
pub const PAD: i64 = 0;

/// `(symbol, id)`, sorted by id.
const VOCAB: &[(char, i64)] = &[
    ('\u{003b}', 1),
    ('\u{003a}', 2),
    ('\u{002c}', 3),
    ('\u{002e}', 4),
    ('\u{0021}', 5),
    ('\u{003f}', 6),
    ('\u{2014}', 9),
    ('\u{2026}', 10),
    ('\u{0022}', 11),
    ('\u{0028}', 12),
    ('\u{0029}', 13),
    ('\u{201c}', 14),
    ('\u{201d}', 15),
    ('\u{0020}', 16),
    ('\u{0303}', 17),
    ('\u{02a3}', 18),
    ('\u{02a5}', 19),
    ('\u{02a6}', 20),
    ('\u{02a8}', 21),
    ('\u{1d5d}', 22),
    ('\u{ab67}', 23),
    ('\u{0041}', 24),
    ('\u{0049}', 25),
    ('\u{004f}', 31),
    ('\u{0051}', 33),
    ('\u{0053}', 35),
    ('\u{0054}', 36),
    ('\u{0057}', 39),
    ('\u{0059}', 41),
    ('\u{1d4a}', 42),
    ('\u{0061}', 43),
    ('\u{0062}', 44),
    ('\u{0063}', 45),
    ('\u{0064}', 46),
    ('\u{0065}', 47),
    ('\u{0066}', 48),
    ('\u{0068}', 50),
    ('\u{0069}', 51),
    ('\u{006a}', 52),
    ('\u{006b}', 53),
    ('\u{006c}', 54),
    ('\u{006d}', 55),
    ('\u{006e}', 56),
    ('\u{006f}', 57),
    ('\u{0070}', 58),
    ('\u{0071}', 59),
    ('\u{0072}', 60),
    ('\u{0073}', 61),
    ('\u{0074}', 62),
    ('\u{0075}', 63),
    ('\u{0076}', 64),
    ('\u{0077}', 65),
    ('\u{0078}', 66),
    ('\u{0079}', 67),
    ('\u{007a}', 68),
    ('\u{0251}', 69),
    ('\u{0250}', 70),
    ('\u{0252}', 71),
    ('\u{00e6}', 72),
    ('\u{03b2}', 75),
    ('\u{0254}', 76),
    ('\u{0255}', 77),
    ('\u{00e7}', 78),
    ('\u{0256}', 80),
    ('\u{00f0}', 81),
    ('\u{02a4}', 82),
    ('\u{0259}', 83),
    ('\u{025a}', 85),
    ('\u{025b}', 86),
    ('\u{025c}', 87),
    ('\u{025f}', 90),
    ('\u{0261}', 92),
    ('\u{0265}', 99),
    ('\u{0268}', 101),
    ('\u{026a}', 102),
    ('\u{029d}', 103),
    ('\u{026f}', 110),
    ('\u{0270}', 111),
    ('\u{014b}', 112),
    ('\u{0273}', 113),
    ('\u{0272}', 114),
    ('\u{0274}', 115),
    ('\u{00f8}', 116),
    ('\u{0278}', 118),
    ('\u{03b8}', 119),
    ('\u{0153}', 120),
    ('\u{0279}', 123),
    ('\u{027e}', 125),
    ('\u{027b}', 126),
    ('\u{0281}', 128),
    ('\u{027d}', 129),
    ('\u{0282}', 130),
    ('\u{0283}', 131),
    ('\u{0288}', 132),
    ('\u{02a7}', 133),
    ('\u{028a}', 135),
    ('\u{028b}', 136),
    ('\u{028c}', 138),
    ('\u{0263}', 139),
    ('\u{0264}', 140),
    ('\u{03c7}', 142),
    ('\u{028e}', 143),
    ('\u{0292}', 147),
    ('\u{0294}', 148),
    ('\u{02c8}', 156),
    ('\u{02cc}', 157),
    ('\u{02d0}', 158),
    ('\u{02b0}', 162),
    ('\u{02b2}', 164),
    ('\u{2193}', 169),
    ('\u{2192}', 171),
    ('\u{2197}', 172),
    ('\u{2198}', 173),
    ('\u{1d7b}', 177),
];

/// The id of the space token.
const SPACE: i64 = 16;
/// Ids 1..=10 are punctuation: `; : , . ! ? — …`.
const LAST_PUNCTUATION: i64 = 10;

/// The token id of `symbol`, if the model knows it.
pub fn id(symbol: char) -> Option<i64> {
    VOCAB.iter().find(|(c, _)| *c == symbol).map(|(_, i)| *i)
}

/// `phonemes` as token ids (no pads). Symbols the model does not know are
/// dropped, as Kokoro's own pipeline does.
pub fn encode(phonemes: &str) -> Vec<i64> {
    phonemes.chars().filter_map(id).collect()
}

/// Cut `ids` into pieces of at most `max` tokens, each cut made after the
/// last punctuation token in reach, else after the last space, else at `max`.
pub fn split(ids: &[i64], max: usize) -> Vec<&[i64]> {
    let max = max.max(1);
    let mut out = Vec::new();
    let mut rest = ids;
    while rest.len() > max {
        let window = &rest[..max];
        let cut = window
            .iter()
            .rposition(|&t| (1..=LAST_PUNCTUATION).contains(&t))
            .or_else(|| window.iter().rposition(|&t| t == SPACE))
            // A cut in the first quarter would leave a stub: take the full window.
            .filter(|&at| at >= max / 4)
            .map_or(max, |at| at + 1);
        out.push(&rest[..cut]);
        rest = &rest[cut..];
    }
    if !rest.is_empty() {
        out.push(rest);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_is_sorted_and_unique() {
        assert_eq!(VOCAB.len(), 114);
        assert!(VOCAB.windows(2).all(|w| w[0].1 < w[1].1));
        let mut symbols: Vec<char> = VOCAB.iter().map(|(c, _)| *c).collect();
        symbols.sort_unstable();
        symbols.dedup();
        assert_eq!(symbols.len(), VOCAB.len());
        assert_eq!(id(' '), Some(SPACE));
        assert_eq!(id('…'), Some(LAST_PUNCTUATION));
    }

    #[test]
    fn encodes_known_symbols_and_drops_the_rest() {
        // "hello" as misaki writes it for American English.
        assert_eq!(encode("həlˈO"), vec![50, 83, 54, 156, 31]);
        assert_eq!(encode("hi, ❓ you."), encode("hi,  you."));
        assert_eq!(encode("ɡ"), vec![92]);
        // An ASCII g is not in the vocabulary (the model uses U+0261).
        assert_eq!(encode("g"), Vec::<i64>::new());
        assert!(encode("").is_empty());
    }

    #[test]
    fn split_prefers_punctuation_then_spaces() {
        let ids = encode("aaa, bbb ccc. ddd eee");
        let parts = split(&ids, 12);
        assert_eq!(parts.concat(), ids);
        assert!(parts.iter().all(|p| p.len() <= 12 && !p.is_empty()));
        // The first cut lands after the comma-space run's punctuation.
        assert_eq!(parts[0], &encode("aaa,")[..]);

        let no_breaks = encode("aaaaaaaaaaaaaaaaaaaaaaaaa");
        let parts = split(&no_breaks, 10);
        assert_eq!(
            parts.iter().map(|p| p.len()).collect::<Vec<_>>(),
            [10, 10, 5]
        );
        assert_eq!(split(&ids, 1000), vec![&ids[..]]);
        assert!(split(&[], 10).is_empty());
    }
}
