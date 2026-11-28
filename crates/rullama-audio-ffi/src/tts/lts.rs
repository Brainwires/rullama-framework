//! Letter-to-sound for words the pronunciation dictionary does not have.
//!
//! Kokoro's reference pipeline hands such words to espeak-ng, which is
//! GPL-3.0 and so is not linked here. This module does the job with
//! permissively licensed parts instead:
//!
//! - the seq2seq model of [g2p_en](https://github.com/Kyubyong/g2p)
//!   (Apache-2.0; a GRU encoder/decoder trained on CMUdict, which is
//!   BSD-2-Clause), run in plain Rust from the weights in `data/g2p_en.f16`
//!   (`tools/convert_g2p_en.py` writes that file). It predicts ARPAbet, which
//!   [`arpabet_to_misaki`] writes in the phoneme alphabet Kokoro was trained
//!   on;
//! - spelling: a word with no vowel letter (`zsh`, `tmpfs`), a short
//!   all-capitals word, and digits are read letter by letter.

use std::sync::LazyLock;

/// Half-float weights, see `tools/convert_g2p_en.py` for the layout.
static WEIGHTS: &[u8] = include_bytes!("../../data/g2p_en.f16");
const MAGIC: &[u8; 8] = b"RLG2P\x01\0\0";

/// The encoder's symbols: `<pad> <unk> </s>` then `a`–`z`.
const GRAPHEMES: usize = 29;
const GRAPHEME_UNK: usize = 1;
const GRAPHEME_END: usize = 2;
/// The decoder's symbols (index = id); the first four are specials.
const PHONEMES: [&str; 74] = [
    "<pad>", "<unk>", "<s>", "</s>", "AA0", "AA1", "AA2", "AE0", "AE1", "AE2", "AH0", "AH1", "AH2",
    "AO0", "AO1", "AO2", "AW0", "AW1", "AW2", "AY0", "AY1", "AY2", "B", "CH", "D", "DH", "EH0",
    "EH1", "EH2", "ER0", "ER1", "ER2", "EY0", "EY1", "EY2", "F", "G", "HH", "IH0", "IH1", "IH2",
    "IY0", "IY1", "IY2", "JH", "K", "L", "M", "N", "NG", "OW0", "OW1", "OW2", "OY0", "OY1", "OY2",
    "P", "R", "S", "SH", "T", "TH", "UH0", "UH1", "UH2", "UW", "UW0", "UW1", "UW2", "V", "W", "Y",
    "Z", "ZH",
];
const PHONEME_START: usize = 2;
const PHONEME_END: usize = 3;

/// The longest word given to the model, and the most phonemes it may answer.
const MAX_LETTERS: usize = 32;
const MAX_PHONEMES: usize = 48;

/// A row-major matrix.
struct Matrix {
    cols: usize,
    data: Vec<f32>,
}

impl Matrix {
    fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    /// `self · x` (one dot product per row).
    fn mul(&self, x: &[f32]) -> Vec<f32> {
        self.data
            .chunks_exact(self.cols)
            .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    }
}

/// One GRU cell's weights (PyTorch layout: gates r, z, n stacked).
struct Gru {
    w_ih: Matrix,
    w_hh: Matrix,
    b_ih: Vec<f32>,
    b_hh: Vec<f32>,
}

impl Gru {
    fn step(&self, x: &[f32], h: &[f32]) -> Vec<f32> {
        let hid = h.len();
        let a = self.w_ih.mul(x);
        let b = self.w_hh.mul(h);
        let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
        (0..hid)
            .map(|i| {
                let r = sigmoid(a[i] + self.b_ih[i] + b[i] + self.b_hh[i]);
                let z = sigmoid(a[hid + i] + self.b_ih[hid + i] + b[hid + i] + self.b_hh[hid + i]);
                let n = (a[2 * hid + i]
                    + self.b_ih[2 * hid + i]
                    + r * (b[2 * hid + i] + self.b_hh[2 * hid + i]))
                    .tanh();
                (1.0 - z) * n + z * h[i]
            })
            .collect()
    }
}

struct Model {
    hidden: usize,
    enc_emb: Matrix,
    enc: Gru,
    dec_emb: Matrix,
    dec: Gru,
    fc_w: Matrix,
    fc_b: Vec<f32>,
}

/// An IEEE 754 half float as `f32`.
fn half_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1f);
    let frac = f32::from(bits & 0x3ff);
    let magnitude = match exp {
        0 => frac * 2f32.powi(-24),
        31 => {
            if frac == 0.0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => (1.0 + frac / 1024.0) * 2f32.powi(exp - 15),
    };
    sign * magnitude
}

impl Model {
    fn parse(bytes: &[u8]) -> Result<Self, String> {
        let bad = || "the letter-to-sound weights are damaged".to_string();
        if bytes.len() < 16 || &bytes[..8] != MAGIC {
            return Err(bad());
        }
        let word = |at: usize| {
            u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]) as usize
        };
        let (emb, hid) = (word(8), word(12));
        let mut at = 16usize;
        let mut take = |rows: usize, cols: usize| -> Result<Matrix, String> {
            let n = rows * cols;
            let end = at + n * 2;
            let raw = bytes.get(at..end).ok_or_else(bad)?;
            at = end;
            Ok(Matrix {
                cols,
                data: raw
                    .chunks_exact(2)
                    .map(|b| half_to_f32(u16::from_le_bytes([b[0], b[1]])))
                    .collect(),
            })
        };
        let gru = |take: &mut dyn FnMut(usize, usize) -> Result<Matrix, String>| {
            Ok::<Gru, String>(Gru {
                w_ih: take(3 * hid, emb)?,
                w_hh: take(3 * hid, hid)?,
                b_ih: take(1, 3 * hid)?.data,
                b_hh: take(1, 3 * hid)?.data,
            })
        };
        let enc_emb = take(GRAPHEMES, emb)?;
        let enc = gru(&mut take)?;
        let dec_emb = take(PHONEMES.len(), emb)?;
        let dec = gru(&mut take)?;
        let fc_w = take(PHONEMES.len(), hid)?;
        let fc_b = take(1, PHONEMES.len())?.data;
        if at != bytes.len() {
            return Err(bad());
        }
        Ok(Self {
            hidden: hid,
            enc_emb,
            enc,
            dec_emb,
            dec,
            fc_w,
            fc_b,
        })
    }

    /// ARPAbet for a lower-case ASCII `word` (greedy decoding).
    fn predict(&self, word: &str) -> Vec<&'static str> {
        let mut h = vec![0.0f32; self.hidden];
        let letters = word.bytes().take(MAX_LETTERS).map(|b| {
            if b.is_ascii_lowercase() {
                usize::from(b - b'a') + 3
            } else {
                GRAPHEME_UNK
            }
        });
        for g in letters.chain(std::iter::once(GRAPHEME_END)) {
            h = self.enc.step(self.enc_emb.row(g), &h);
        }
        let mut out = Vec::new();
        let mut prev = PHONEME_START;
        for _ in 0..MAX_PHONEMES {
            h = self.dec.step(self.dec_emb.row(prev), &h);
            let logits = self.fc_w.mul(&h);
            let best = logits
                .iter()
                .zip(&self.fc_b)
                .map(|(l, b)| l + b)
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |acc, (i, v)| {
                    if v > acc.1 { (i, v) } else { acc }
                })
                .0;
            if best == PHONEME_END {
                break;
            }
            if best > PHONEME_END {
                out.push(PHONEMES[best]);
            }
            prev = best;
        }
        out
    }
}

static MODEL: LazyLock<Result<Model, String>> = LazyLock::new(|| Model::parse(WEIGHTS));

/// ARPAbet (with stress digits) for a lower-case ASCII word.
pub fn predict_arpabet(word: &str) -> Result<Vec<&'static str>, String> {
    MODEL
        .as_ref()
        .map(|m| m.predict(word))
        .map_err(Clone::clone)
}

/// Whether an ARPAbet symbol (stress digit removed) is a vowel.
fn is_vowel(base: &str) -> bool {
    matches!(
        base,
        "AA" | "AE"
            | "AH"
            | "AO"
            | "AW"
            | "AY"
            | "EH"
            | "ER"
            | "EY"
            | "IH"
            | "IY"
            | "OW"
            | "OY"
            | "UH"
            | "UW"
    )
}

/// ARPAbet as the phonemes misaki writes (the alphabet Kokoro reads): a
/// stress mark right before each stressed vowel, diphthongs as single capital
/// letters. `british` uses the British vowels and drops an R that no vowel
/// follows.
pub fn arpabet_to_misaki(arpabet: &[&str], british: bool) -> String {
    let mut out = String::new();
    for (i, symbol) in arpabet.iter().enumerate() {
        let (base, stress) = match symbol.as_bytes().last() {
            Some(d @ b'0'..=b'2') => (&symbol[..symbol.len() - 1], Some(d - b'0')),
            _ => (*symbol, None),
        };
        let next = arpabet
            .get(i + 1)
            .map(|n| n.trim_end_matches(|c: char| c.is_ascii_digit()));
        let next_is_vowel = next.is_some_and(is_vowel);
        if is_vowel(base) {
            match stress {
                Some(1) => out.push('ˈ'),
                Some(2) => out.push('ˌ'),
                _ => {}
            }
            let stressed = matches!(stress, Some(1 | 2));
            out.push_str(match (base, british) {
                ("AA", false) => "ɑ",
                // British: the vowel of "car" before an R, of "lot" elsewhere.
                ("AA", true) if next == Some("R") => "ɑː",
                ("AA", true) => "ɒ",
                ("AE", false) => "æ",
                ("AE", true) => "a",
                ("AH", _) if stressed => "ʌ",
                ("AH", _) => "ə",
                ("AO", false) => "ɔ",
                ("AO", true) => "ɔː",
                ("AW", _) => "W",
                ("AY", _) => "I",
                ("EH", _) => "ɛ",
                ("ER", false) if stressed => "ɜɹ",
                ("ER", false) => "əɹ",
                // British: the R is said only when a vowel follows it.
                ("ER", true) if stressed && next_is_vowel => "ɜːɹ",
                ("ER", true) if stressed => "ɜː",
                ("ER", true) if next_is_vowel => "əɹ",
                ("ER", true) => "ə",
                ("EY", _) => "A",
                ("IH", _) => "ɪ",
                ("IY", false) => "i",
                ("IY", true) if stressed => "iː",
                ("IY", true) => "i",
                ("OW", false) => "O",
                ("OW", true) => "Q",
                ("OY", _) => "Y",
                ("UH", _) => "ʊ",
                ("UW", false) => "u",
                (_, _) => "uː",
            });
            continue;
        }
        out.push_str(match base {
            "B" => "b",
            "CH" => "ʧ",
            "D" => "d",
            "DH" => "ð",
            "F" => "f",
            "G" => "ɡ",
            "HH" => "h",
            "JH" => "ʤ",
            "K" => "k",
            "L" => "l",
            "M" => "m",
            "N" => "n",
            "NG" => "ŋ",
            "P" => "p",
            "R" if british && !next_is_vowel => "",
            "R" => "ɹ",
            "S" => "s",
            "SH" => "ʃ",
            "T" => "t",
            "TH" => "θ",
            "V" => "v",
            "W" => "w",
            "Y" => "j",
            "Z" => "z",
            "ZH" => "ʒ",
            _ => "",
        });
    }
    out
}

/// A letter's name in misaki phonemes.
fn letter_name(letter: char, british: bool) -> &'static str {
    match letter.to_ascii_lowercase() {
        'a' => "ˈA",
        'b' => "bˈi",
        'c' => "sˈi",
        'd' => "dˈi",
        'e' => "ˈi",
        'f' => "ˈɛf",
        'g' => "ʤˈi",
        'h' => "ˈAʧ",
        'i' => "ˈI",
        'j' => "ʤˈA",
        'k' => "kˈA",
        'l' => "ˈɛl",
        'm' => "ˈɛm",
        'n' => "ˈɛn",
        'o' if british => "ˈQ",
        'o' => "ˈO",
        'p' => "pˈi",
        'q' => "kjˈu",
        'r' if british => "ˈɑː",
        'r' => "ˈɑɹ",
        's' => "ˈɛs",
        't' => "tˈi",
        'u' => "jˈu",
        'v' => "vˈi",
        'w' => "dˈʌbᵊljˌu",
        'x' => "ˈɛks",
        'y' => "wˈI",
        'z' if british => "zˈɛd",
        'z' => "zˈi",
        '0' if british => "zˈɪəɹQ",
        '0' => "zˈɪɹO",
        '1' => "wˈʌn",
        '2' => "tˈu",
        '3' => "θɹˈi",
        '4' if british => "fˈɔː",
        '4' => "fˈɔɹ",
        '5' => "fˈIv",
        '6' => "sˈɪks",
        '7' => "sˈɛvən",
        '8' => "ˈAt",
        '9' => "nˈIn",
        _ => "",
    }
}

/// `piece` read letter by letter.
fn spell(piece: &str, british: bool) -> String {
    piece
        .chars()
        .map(|c| letter_name(c, british))
        .filter(|name| !name.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// The parts of `word` to pronounce one by one: runs of ASCII letters, cut
/// where a lower-case letter meets a capital (`getUser` → `get`, `User`), and
/// runs of digits. Everything else separates.
fn pieces(word: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    let mut prev: Option<char> = None;
    for (i, c) in word.char_indices() {
        let keep = c.is_ascii_alphanumeric();
        let boundary = match (prev, keep) {
            (Some(p), true) => {
                (p.is_ascii_lowercase() && c.is_ascii_uppercase())
                    || (p.is_ascii_digit() != c.is_ascii_digit())
            }
            _ => false,
        };
        if let Some(s) = start
            && (!keep || boundary)
        {
            out.push(&word[s..i]);
            start = None;
        }
        if keep && start.is_none() {
            start = Some(i);
        }
        prev = keep.then_some(c);
    }
    if let Some(s) = start {
        out.push(&word[s..]);
    }
    out
}

/// Phonemes (misaki's alphabet) for a word the dictionary does not have, or
/// `None` when it has nothing to say (no letters or digits).
pub fn phonemize(word: &str, british: bool) -> Result<Option<String>, String> {
    // A possessive: say the word, then its s.
    let (word, possessive) = match word.strip_suffix("'s").or_else(|| word.strip_suffix("’s")) {
        Some(stem) if !stem.is_empty() => (stem, true),
        _ => (word, false),
    };
    let mut said = Vec::new();
    for piece in pieces(word) {
        let digits = piece.as_bytes()[0].is_ascii_digit();
        let has_vowel = piece
            .chars()
            .any(|c| matches!(c.to_ascii_lowercase(), 'a' | 'e' | 'i' | 'o' | 'u' | 'y'));
        let acronym =
            piece.len() > 1 && piece.len() <= 4 && piece.chars().all(|c| c.is_ascii_uppercase());
        let phonemes = if digits || !has_vowel || acronym || piece.len() == 1 {
            spell(piece, british)
        } else {
            let arpabet = predict_arpabet(&piece.to_ascii_lowercase())?;
            let ps = arpabet_to_misaki(&arpabet, british);
            if ps.is_empty() {
                spell(piece, british)
            } else {
                ps
            }
        };
        if !phonemes.is_empty() {
            said.push(phonemes);
        }
    }
    if said.is_empty() {
        return Ok(None);
    }
    let mut out = said.join(" ");
    if possessive {
        out.push('z');
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats_decode() {
        assert_eq!(half_to_f32(0x0000), 0.0);
        assert_eq!(half_to_f32(0x3c00), 1.0);
        assert_eq!(half_to_f32(0xc000), -2.0);
        assert_eq!(half_to_f32(0x3555), 1365.0 / 4096.0);
        assert_eq!(half_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(half_to_f32(0x7c00), f32::INFINITY);
        assert!(half_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn weights_parse_and_damage_is_reported() {
        assert!(MODEL.is_ok());
        assert!(Model::parse(&WEIGHTS[..WEIGHTS.len() - 2]).is_err());
        assert!(Model::parse(b"not weights at all").is_err());
        assert!(Model::parse(&[]).is_err());
    }

    // The same words through g2p_en's own numpy code, with these (half-float) weights.
    #[test]
    fn predictions_match_g2p_en() {
        let cases = [
            ("activationist", "AE2 K T IH0 V EY1 SH AH0 N IH0 S T"),
            ("refactoring", "R IY0 F AE1 K T ER0 IH0 NG"),
            ("grep", "G R EH1 P"),
            ("rullama", "R UW0 L AA1 M AH0"),
            ("kokoro", "K OW0 K AO1 R OW0"),
            ("denext", "D EH1 N IH0 K S T"),
        ];
        for (word, expected) in cases {
            assert_eq!(predict_arpabet(word).unwrap().join(" "), expected, "{word}");
        }
    }

    #[test]
    fn arpabet_becomes_misaki_phonemes() {
        let us = |s: &str| arpabet_to_misaki(&s.split(' ').collect::<Vec<_>>(), false);
        let gb = |s: &str| arpabet_to_misaki(&s.split(' ').collect::<Vec<_>>(), true);
        assert_eq!(us("HH AH0 L OW1"), "həlˈO");
        assert_eq!(gb("HH AH0 L OW1"), "həlˈQ");
        assert_eq!(us("R IY0 F AE1 K T ER0 IH0 NG"), "ɹifˈæktəɹɪŋ");
        assert_eq!(gb("R IY0 F AE1 K T ER0 IH0 NG"), "ɹifˈaktəɹɪŋ");
        assert_eq!(us("B ER1 D"), "bˈɜɹd");
        assert_eq!(gb("B ER1 D"), "bˈɜːd");
        // British drops an R that no vowel follows, and keeps one that a vowel does.
        assert_eq!(gb("K AA1 R"), "kˈɑː");
        assert_eq!(gb("L AA1 T"), "lˈɒt");
        assert_eq!(gb("K AE1 R IY0"), "kˈaɹi");
        assert_eq!(
            us("CH OY1 S JH AH1 JH TH IH1 NG Y UW2 ZH"),
            "ʧˈYsʤˈʌʤθˈɪŋjˌuʒ"
        );
        assert_eq!(us("UW"), "u");
        assert_eq!(us(""), "");
    }

    #[test]
    fn words_are_cut_into_pieces() {
        assert_eq!(pieces("getUserName"), ["get", "User", "Name"]);
        assert_eq!(pieces("foo_bar-baz"), ["foo", "bar", "baz"]);
        assert_eq!(pieces("x86"), ["x", "86"]);
        assert_eq!(pieces("HTTP2"), ["HTTP", "2"]);
        assert_eq!(pieces("naïve"), ["na", "ve"]);
        assert!(pieces("—…").is_empty());
        assert!(pieces("").is_empty());
    }

    #[test]
    fn unknown_words_get_phonemes() {
        let us = |w: &str| phonemize(w, false).unwrap();
        assert_eq!(us("grep").as_deref(), Some("ɡɹˈɛp"));
        // No vowel letter: spelled.
        assert_eq!(us("zsh").as_deref(), Some("zˈi ˈɛs ˈAʧ"));
        assert_eq!(
            phonemize("zsh", true).unwrap().as_deref(),
            Some("zˈɛd ˈɛs ˈAʧ")
        );
        // Short capitals and digits: spelled; pieces are separate words.
        assert_eq!(us("PTY").as_deref(), Some("pˈi tˈi wˈI"));
        assert_eq!(us("x86").as_deref(), Some("ˈɛks ˈAt sˈɪks"));
        assert_eq!(us("grep's").as_deref(), Some("ɡɹˈɛpz"));
        assert_eq!(us("grep_PTY").as_deref(), Some("ɡɹˈɛp pˈi tˈi wˈI"));
        assert_eq!(us("…").as_deref(), None);
        assert_eq!(us("").as_deref(), None);
        // Every symbol it writes is one Kokoro reads.
        for word in ["activationist", "getUserName", "W3C", "qwertyuiop"] {
            let ps = us(word).unwrap();
            assert!(
                ps.chars().all(|c| crate::tts::vocab::id(c).is_some()),
                "{word}: {ps}"
            );
        }
    }
}
