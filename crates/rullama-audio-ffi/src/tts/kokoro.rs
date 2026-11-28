//! Kokoro-82M inference through ONNX Runtime.
//!
//! The model (an ONNX export of hexgrad/Kokoro-82M v1.0: onnx-community's
//! `model*.onnx` or kokoro-onnx's `kokoro-v1.0*.onnx`) takes phoneme token
//! ids padded with a zero on each end, a 256-float style vector chosen from
//! the voice by the input's length, and a speed; it answers mono audio at
//! 24 kHz. Text is cut into pieces ([`chunk`]) so the first audio is ready
//! after one sentence.

use std::path::Path;
use std::sync::Mutex;

use ort::logging::LogLevel;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;

use super::g2p::Phonemizer;
use super::voices::{STYLE_DIM, Voices};
use super::{Synthesizer, chunk, vocab};
use crate::engine::lock;

/// Upper bound on inference threads (as for whisper).
const MAX_THREADS: usize = 4;

/// The first token id that is a sound: 1..=16 are punctuation and the space.
const FIRST_VOICED_TOKEN: i64 = 17;

/// A loaded Kokoro model with its voices.
pub struct Kokoro {
    /// `Session::run` needs exclusive access: one inference at a time.
    session: Mutex<Session>,
    /// The name of the token input: `input_ids` or (older exports) `tokens`.
    tokens_input: String,
    voices: Voices,
    phonemizer: Phonemizer,
}

fn ort_error(what: &str, e: ort::Error) -> String {
    format!("{what}: {e}")
}

impl Kokoro {
    /// Load the ONNX model at `model` and the voices at `voices` (see
    /// [`Voices::load`] for the layouts).
    pub fn load(model: &Path, voices: &Path) -> Result<Self, String> {
        if !model.is_file() {
            return Err(format!("speech model not found: {}", model.display()));
        }
        let voices = Voices::load(voices)?;
        let threads = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(MAX_THREADS);
        let failed = |e| {
            ort_error(
                &format!("cannot load the speech model {}", model.display()),
                e,
            )
        };
        let session = Session::builder()
            .and_then(|b| b.with_optimization_level(GraphOptimizationLevel::Level3))
            .and_then(|b| b.with_intra_threads(threads))
            .and_then(|b| b.with_log_level(LogLevel::Fatal))
            .and_then(|b| b.commit_from_file(model))
            .map_err(failed)?;
        let names: Vec<&str> = session.inputs.iter().map(|i| i.name.as_str()).collect();
        let tokens_input = ["input_ids", "tokens"]
            .into_iter()
            .find(|n| names.contains(n))
            .filter(|_| names.contains(&"style") && names.contains(&"speed"))
            .ok_or_else(|| {
                format!(
                    "{} is not a Kokoro model (its inputs are {})",
                    model.display(),
                    names.join(", ")
                )
            })?
            .to_string();
        Ok(Self {
            session: Mutex::new(session),
            tokens_input,
            voices,
            phonemizer: Phonemizer::default(),
        })
    }

    /// The voices this model was loaded with.
    pub fn voices(&self) -> &Voices {
        &self.voices
    }

    /// `text` as the phonemes the model is given (for inspection).
    pub fn phonemes(&self, text: &str, british: bool) -> Result<String, String> {
        self.phonemizer.phonemize(text, british)
    }

    /// One inference: `ids` (no pads, at most `vocab::MAX_TOKENS`) to audio.
    fn infer(&self, ids: &[i64], style: &[f32], speed: f32) -> Result<Vec<f32>, String> {
        let failed = |e| ort_error("speech synthesis failed", e);
        let mut padded = Vec::with_capacity(ids.len() + 2);
        padded.push(vocab::PAD);
        padded.extend_from_slice(ids);
        padded.push(vocab::PAD);
        let tokens = Tensor::from_array(([1usize, padded.len()], padded)).map_err(failed)?;
        let style = Tensor::from_array(([1usize, STYLE_DIM], style.to_vec())).map_err(failed)?;
        let speed = Tensor::from_array(([1usize], vec![speed])).map_err(failed)?;
        let mut session = lock(&self.session);
        let outputs = session
            .run(ort::inputs![
                self.tokens_input.as_str() => tokens,
                "style" => style,
                "speed" => speed,
            ])
            .map_err(failed)?;
        let (_, audio) = outputs[0].try_extract_tensor::<f32>().map_err(failed)?;
        Ok(audio.to_vec())
    }
}

impl Synthesizer for Kokoro {
    fn voices_json(&self) -> String {
        self.voices.to_json()
    }

    fn resolve_voice(&self, voice: &str) -> Result<String, String> {
        let found = if voice.is_empty() {
            self.voices.default_voice()
        } else {
            self.voices.get(voice)
        };
        found
            .map(|v| v.id.clone())
            .ok_or_else(|| format!("unknown voice {voice:?}"))
    }

    fn synthesize(
        &self,
        text: &str,
        voice: &str,
        speed: f32,
        cancelled: &dyn Fn() -> bool,
        sink: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<bool, String> {
        let info = self
            .voices
            .get(voice)
            .ok_or_else(|| format!("unknown voice {voice:?}"))?;
        for piece in chunk::chunks(text) {
            if cancelled() {
                return Ok(false);
            }
            let phonemes = self.phonemizer.phonemize(&piece, info.british())?;
            let ids = vocab::encode(&phonemes);
            for part in vocab::split(&ids, vocab::MAX_TOKENS) {
                // Only punctuation and spaces (an ellipsis, a stray dash): nothing to say.
                if !part.iter().any(|&t| t >= FIRST_VOICED_TOKEN) {
                    continue;
                }
                if cancelled() {
                    return Ok(false);
                }
                let style = self
                    .voices
                    .style(&info.id, part.len())
                    .ok_or_else(|| format!("voice {voice} has no style data"))?;
                let audio = self.infer(part, style, speed)?;
                if !sink(&audio) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
}
