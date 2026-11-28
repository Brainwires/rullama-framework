//! Text to Kokoro's phonemes.
//!
//! Kokoro was trained on the phonemes of [misaki](https://github.com/hexgrad/misaki)
//! (Apache-2.0): a pronunciation dictionary with part-of-speech-aware lookups,
//! number and symbol reading, and stress rules. [misaki-rs](https://crates.io/crates/misaki-rs)
//! (MIT) is its Rust port, with misaki's dictionaries and a spaCy-compatible
//! tagger compiled in.
//!
//! misaki's reference setup sends words the dictionary lacks to espeak-ng,
//! which is GPL-3.0. That is deliberately not used: misaki-rs is built
//! without its `espeak` feature, and unknown words go to [`super::lts`]
//! instead.

use std::sync::OnceLock;

use misaki_rs::fallback::FallbackError;
use misaki_rs::{Fallback, G2P, Language};

use super::lts;

/// misaki's mark for a word it could not pronounce.
const UNKNOWN: char = '❓';

/// Unknown words through the letter-to-sound model.
struct LetterToSound {
    british: bool,
}

impl Fallback for LetterToSound {
    fn phonemize(&self, word: &str) -> Result<String, FallbackError> {
        match lts::phonemize(word, self.british) {
            Ok(Some(phonemes)) => Ok(phonemes),
            // Nothing to say (or the weights are unusable): the word is skipped.
            Ok(None) | Err(_) => Err(FallbackError::NoPhonemes {
                word: word.to_string(),
            }),
        }
    }
}

/// American and British English phonemizers, each built on first use (the
/// dictionaries take a moment to parse and a few tens of megabytes).
#[derive(Default)]
pub struct Phonemizer {
    american: OnceLock<G2P>,
    british: OnceLock<G2P>,
}

impl Phonemizer {
    fn engine(&self, british: bool) -> &G2P {
        let (slot, language) = if british {
            (&self.british, Language::EnglishGB)
        } else {
            (&self.american, Language::EnglishUS)
        };
        slot.get_or_init(|| G2P::with_fallback(language, Some(Box::new(LetterToSound { british }))))
    }

    /// Build the phonemizer for a language now rather than on the first
    /// sentence.
    pub fn warm(&self, british: bool) {
        self.engine(british);
    }

    /// `text` as misaki phonemes (American, or British when `british`).
    pub fn phonemize(&self, text: &str, british: bool) -> Result<String, String> {
        let (phonemes, _tokens) = self
            .engine(british)
            .g2p(text)
            .map_err(|e| format!("cannot phonemize the text: {e}"))?;
        Ok(phonemes.replace(UNKNOWN, ""))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tts::vocab;

    /// One phonemizer for the whole test binary: building it parses the
    /// dictionaries.
    fn phonemizer() -> &'static Phonemizer {
        static SHARED: OnceLock<Phonemizer> = OnceLock::new();
        SHARED.get_or_init(Phonemizer::default)
    }

    fn us(text: &str) -> String {
        phonemizer().phonemize(text, false).unwrap()
    }

    #[test]
    fn dictionary_words_match_misaki() {
        // misaki 0.9.4's own output for these sentences (misaki-rs's parity samples).
        assert_eq!(
            us("Please read the report I read yesterday."),
            "plˈiz ɹˈid ðə ɹəpˈɔɹt ˌI ɹˈɛd jˈɛstəɹdˌA."
        );
        assert_eq!(
            us("They record a record every week."),
            "ðˌA ɹəkˈɔɹd ɐ ɹˈɛkəɹd ˈɛvəɹi wˈik."
        );
    }

    #[test]
    fn british_differs_from_american() {
        let gb = phonemizer()
            .phonemize("The schedule is not hot.", true)
            .unwrap();
        let american = us("The schedule is not hot.");
        assert_ne!(gb, american);
        assert!(gb.contains('ɒ'), "{gb}");
        assert!(!american.contains('ɒ'), "{american}");
    }

    #[test]
    fn unknown_words_are_spoken_not_dropped() {
        // Not in misaki's dictionaries: the letter-to-sound model answers.
        let said = us("Run zsh then qwfpgj.");
        assert!(!said.contains(UNKNOWN), "{said}");
        // zsh has no vowel letter, so it is spelled.
        assert!(said.contains("zˈi ˈɛs ˈAʧ"), "{said}");
        // Every other symbol is one the model reads.
        assert!(said.chars().all(|c| vocab::id(c).is_some()), "{said}");
        assert!(us("activationist").chars().count() > 8);
    }

    #[test]
    fn numbers_are_read_out() {
        let said = us("It costs 42 dollars.");
        assert!(said.contains("fˈɔɹTi tˈu"), "{said}");
        assert!(!vocab::encode(&us("Hello, world!")).is_empty());
    }
}
