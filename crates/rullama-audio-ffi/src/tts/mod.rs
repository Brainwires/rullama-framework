//! Local text-to-speech: Kokoro-82M (Apache-2.0 weights) through ONNX
//! Runtime, with English phonemes from misaki-rs and a letter-to-sound model
//! for unknown words. No espeak-ng (GPL) is involved.
//!
//! The pieces that need neither a model nor the `tts-kokoro` feature
//! ([`chunk`], [`vocab`], [`voices`], the [`speech`] state machine and the
//! handle [`Registry`]) are always built, and tested against a fake
//! [`Synthesizer`] and a fake audio output.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::engine::lock;

pub mod chunk;
#[cfg(feature = "tts-kokoro")]
pub mod g2p;
#[cfg(feature = "tts-kokoro")]
pub mod kokoro;
#[cfg(feature = "tts-kokoro")]
pub mod lts;
pub mod speech;
pub mod vocab;
pub mod voices;

use speech::{Speaker, SpeechOutput};

/// The sample rate of synthesized audio (mono `f32`).
pub const SAMPLE_RATE: u32 = 24_000;
/// The slowest and the fastest speech (1 is normal).
pub const MIN_SPEED: f32 = 0.5;
/// See [`MIN_SPEED`].
pub const MAX_SPEED: f32 = 2.0;

/// `speed` as synthesis takes it: within the limits, 1 for a NaN.
pub fn clamp_speed(speed: f32) -> f32 {
    if speed.is_nan() {
        1.0
    } else {
        speed.clamp(MIN_SPEED, MAX_SPEED)
    }
}

/// A loaded speech model.
pub trait Synthesizer: Send + Sync {
    /// Its voices as JSON (see `Voices::to_json`).
    fn voices_json(&self) -> String;

    /// The id of the voice `voice` names (`""`: the default voice), or why
    /// there is none.
    fn resolve_voice(&self, voice: &str) -> Result<String, String>;

    /// Synthesize `text` piece by piece, handing each piece's audio (mono
    /// `f32` at [`SAMPLE_RATE`]) to `sink` as soon as it is ready. Stops
    /// before the next piece when `cancelled` says so or `sink` returns
    /// `false`. `Ok(true)`: all of it was said; `Ok(false)`: stopped early.
    fn synthesize(
        &self,
        text: &str,
        voice: &str,
        speed: f32,
        cancelled: &dyn Fn() -> bool,
        sink: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<bool, String>;
}

/// One loaded model, as a C handle names it.
pub struct Handle {
    synth: Arc<dyn Synthesizer>,
    /// Bumped by [`Handle::cancel`]: a synthesis of an older epoch stops.
    epoch: AtomicU64,
    speaker: Speaker,
}

impl Handle {
    fn new(synth: Arc<dyn Synthesizer>) -> Self {
        Self {
            synth,
            epoch: AtomicU64::new(0),
            speaker: Speaker::default(),
        }
    }

    /// The model's voices as JSON.
    pub fn voices_json(&self) -> String {
        self.synth.voices_json()
    }

    /// Synthesize on the calling thread; `sink` gets each piece. `Ok(true)`
    /// when everything was synthesized, `Ok(false)` when [`Handle::cancel`]
    /// or the sink stopped it.
    pub fn synthesize(
        &self,
        text: &str,
        voice: &str,
        speed: f32,
        sink: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<bool, String> {
        let voice = self.synth.resolve_voice(voice)?;
        let epoch = self.epoch.load(Ordering::SeqCst);
        self.synth.synthesize(
            text,
            &voice,
            clamp_speed(speed),
            &|| self.epoch.load(Ordering::SeqCst) != epoch,
            sink,
        )
    }

    /// Start saying `text` through `output` on a worker thread, replacing
    /// whatever this handle is saying. Returns at once.
    pub fn speak(
        &self,
        output: Arc<dyn SpeechOutput>,
        text: &str,
        voice: &str,
        speed: f32,
        volume: f32,
    ) -> Result<(), String> {
        let voice = self.synth.resolve_voice(voice)?;
        let volume = if volume.is_nan() {
            1.0
        } else {
            volume.clamp(0.0, 1.0)
        };
        self.speaker.speak(
            self.synth.clone(),
            output,
            text.to_string(),
            voice,
            clamp_speed(speed),
            volume,
        )
    }

    /// Stop the speech and any synthesis in flight.
    pub fn cancel(&self) {
        self.epoch.fetch_add(1, Ordering::SeqCst);
        self.speaker.stop();
    }

    /// Whether a speech started with [`Handle::speak`] is still being said;
    /// the error of one that failed, once.
    pub fn speaking(&self) -> Result<bool, String> {
        self.speaker.speaking()
    }

    /// Stop everything and wait for the worker threads.
    fn shutdown(&self) {
        self.epoch.fetch_add(1, Ordering::SeqCst);
        self.speaker.shutdown();
    }
}

/// The loaded models, by handle.
#[derive(Default)]
pub struct Registry {
    inner: Mutex<RegistryInner>,
}

#[derive(Default)]
struct RegistryInner {
    last: i32,
    handles: HashMap<i32, Arc<Handle>>,
}

impl Registry {
    /// Keep `synth` and give it a handle (always > 0, never reused while the
    /// process lives, short of 2³¹ loads).
    pub fn insert(&self, synth: Arc<dyn Synthesizer>) -> i32 {
        let mut inner = lock(&self.inner);
        inner.last = inner.last.checked_add(1).unwrap_or(1);
        let id = inner.last;
        inner.handles.insert(id, Arc::new(Handle::new(synth)));
        id
    }

    /// Load a Kokoro model and its voices, and give them a handle.
    #[cfg(feature = "tts-kokoro")]
    pub fn load(&self, model: &Path, voices: &Path) -> Result<i32, String> {
        Ok(self.insert(Arc::new(kokoro::Kokoro::load(model, voices)?)))
    }

    /// Built without the `tts-kokoro` feature: there is nothing to load.
    #[cfg(not(feature = "tts-kokoro"))]
    pub fn load(&self, _model: &Path, _voices: &Path) -> Result<i32, String> {
        Err("this build has no text-to-speech (the tts-kokoro feature is off)".to_string())
    }

    /// The model behind `handle`.
    pub fn get(&self, handle: i32) -> Result<Arc<Handle>, String> {
        lock(&self.inner)
            .handles
            .get(&handle)
            .cloned()
            .ok_or_else(|| format!("unknown speech handle {handle}"))
    }

    /// Stop and forget `handle`. `false` when there is no such handle.
    pub fn free(&self, handle: i32) -> bool {
        let removed = lock(&self.inner).handles.remove(&handle);
        match removed {
            Some(h) => {
                h.shutdown();
                true
            }
            None => false,
        }
    }

    /// Stop and forget every handle (the library is about to be unloaded).
    pub fn shutdown(&self) {
        let handles: Vec<Arc<Handle>> = lock(&self.inner).handles.drain().map(|(_, h)| h).collect();
        for h in handles {
            h.shutdown();
        }
    }
}

#[cfg(test)]
pub(crate) mod testing {
    //! A fake model and a fake audio output, for tests that must not load a
    //! model or open a device.

    use std::sync::atomic::AtomicBool;
    use std::sync::mpsc;
    use std::time::Duration;

    use super::speech::SpeechSink;
    use super::*;

    /// Says each sentence of the text as `sentence.len()` samples of 0.25,
    /// after waiting for a permit when `gate` is set.
    #[derive(Default)]
    pub struct FakeSynth {
        pub gate: Option<Mutex<mpsc::Receiver<()>>>,
        pub fail_on: Option<&'static str>,
    }

    impl Synthesizer for FakeSynth {
        fn voices_json(&self) -> String {
            r#"[{"id":"af_fake"}]"#.to_string()
        }

        fn resolve_voice(&self, voice: &str) -> Result<String, String> {
            match voice {
                "" | "af_fake" => Ok("af_fake".to_string()),
                other => Err(format!("unknown voice {other}")),
            }
        }

        fn synthesize(
            &self,
            text: &str,
            _voice: &str,
            _speed: f32,
            cancelled: &dyn Fn() -> bool,
            sink: &mut dyn FnMut(&[f32]) -> bool,
        ) -> Result<bool, String> {
            for sentence in chunk::sentences(text) {
                if let Some(gate) = &self.gate {
                    // A dropped sender opens the gate for good.
                    let _ = lock(gate).recv_timeout(Duration::from_secs(10));
                }
                if cancelled() {
                    return Ok(false);
                }
                if self.fail_on == Some(sentence.as_str()) {
                    return Err(format!("cannot say {sentence}"));
                }
                if !sink(&vec![0.25; sentence.len()]) {
                    return Ok(false);
                }
            }
            Ok(true)
        }
    }

    /// What a [`FakeOutput`] was given.
    #[derive(Default)]
    pub struct Played {
        pub opened: usize,
        pub chunks: Vec<usize>,
        pub finished: usize,
        pub volume: f32,
    }

    /// Records what is played instead of opening a device.
    #[derive(Default)]
    pub struct FakeOutput {
        pub played: Arc<Mutex<Played>>,
        pub fail_open: bool,
    }

    struct FakeSink {
        played: Arc<Mutex<Played>>,
        stop: Arc<AtomicBool>,
    }

    impl SpeechSink for FakeSink {
        fn push(&mut self, pcm: &[f32]) -> Result<(), String> {
            if !self.stop.load(Ordering::SeqCst) {
                lock(&self.played).chunks.push(pcm.len());
            }
            Ok(())
        }

        fn finish(self: Box<Self>) {
            lock(&self.played).finished += 1;
        }
    }

    impl SpeechOutput for FakeOutput {
        fn open(&self, stop: Arc<AtomicBool>, volume: f32) -> Result<Box<dyn SpeechSink>, String> {
            if self.fail_open {
                return Err("no default audio output device".to_string());
            }
            let mut played = lock(&self.played);
            played.opened += 1;
            played.volume = volume;
            Ok(Box::new(FakeSink {
                played: self.played.clone(),
                stop,
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    use super::testing::{FakeOutput, FakeSynth};
    use super::*;

    /// Wait (bounded) until `done` holds.
    fn wait_for(what: &str, done: impl Fn() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !done() {
            assert!(Instant::now() < deadline, "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    fn wait_until_silent(handle: &Handle) -> Result<(), String> {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if !handle.speaking()? {
                return Ok(());
            }
            assert!(Instant::now() < deadline, "speech never ended");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn speeds_are_clamped() {
        assert_eq!(clamp_speed(1.25), 1.25);
        assert_eq!(clamp_speed(0.0), MIN_SPEED);
        assert_eq!(clamp_speed(9.0), MAX_SPEED);
        assert_eq!(clamp_speed(f32::NAN), 1.0);
        assert_eq!(clamp_speed(f32::INFINITY), MAX_SPEED);
    }

    #[test]
    fn handles_are_distinct_and_freed() {
        let registry = Registry::default();
        let a = registry.insert(Arc::new(FakeSynth::default()));
        let b = registry.insert(Arc::new(FakeSynth::default()));
        assert!(a > 0 && b > a);
        assert!(registry.get(a).is_ok());
        assert!(registry.free(a));
        assert!(!registry.free(a));
        assert_eq!(
            registry.get(a).err().unwrap(),
            format!("unknown speech handle {a}")
        );
        assert!(registry.get(0).is_err());
        assert!(registry.get(-3).is_err());
        let c = registry.insert(Arc::new(FakeSynth::default()));
        assert!(c > b, "a freed handle is not handed out again");
        registry.shutdown();
        assert!(registry.get(b).is_err());
        assert!(registry.get(c).is_err());
    }

    #[test]
    fn synthesize_streams_each_piece_and_can_be_stopped_by_the_sink() {
        let handle = Handle::new(Arc::new(FakeSynth::default()));
        let mut got = Vec::new();
        let done = handle.synthesize("One. Two two. Three.", "", 1.0, &mut |pcm| {
            got.push(pcm.len());
            true
        });
        assert_eq!(done, Ok(true));
        assert_eq!(got, [4, 8, 6]);

        let mut first = 0;
        let stopped = handle.synthesize("One. Two two. Three.", "af_fake", 1.0, &mut |pcm| {
            first = pcm.len();
            false
        });
        assert_eq!((stopped, first), (Ok(false), 4));

        let unknown = handle.synthesize("One.", "bm_nobody", 1.0, &mut |_| true);
        assert_eq!(unknown, Err("unknown voice bm_nobody".to_string()));
    }

    #[test]
    fn cancel_stops_a_synthesis_in_flight() {
        let (permit, gate) = mpsc::channel();
        let handle = Arc::new(Handle::new(Arc::new(FakeSynth {
            gate: Some(Mutex::new(gate)),
            fail_on: None,
        })));
        let (said, heard) = mpsc::channel();
        let worker = {
            let handle = handle.clone();
            std::thread::spawn(move || {
                let mut pieces = 0;
                let done = handle.synthesize("One. Two. Three.", "", 1.0, &mut |_| {
                    pieces += 1;
                    let _ = said.send(());
                    true
                });
                (done, pieces)
            })
        };
        permit.send(()).unwrap();
        heard.recv_timeout(Duration::from_secs(10)).unwrap();
        // The model now waits for its second permit: cancel, then let it go on.
        handle.cancel();
        permit.send(()).unwrap();
        assert_eq!(worker.join().unwrap(), (Ok(false), 1));
        // A cancel only stops what was running: the next synthesis is whole.
        drop(permit);
        assert_eq!(
            handle.synthesize("One. Two.", "", 1.0, &mut |_| true),
            Ok(true)
        );
    }

    #[test]
    fn speak_plays_every_piece_then_falls_silent() {
        let handle = Handle::new(Arc::new(FakeSynth::default()));
        let output = Arc::new(FakeOutput::default());
        handle
            .speak(output.clone(), "One. Two two. Three.", "", 1.0, 0.5)
            .unwrap();
        wait_until_silent(&handle).unwrap();
        let played = lock(&output.played);
        assert_eq!(played.opened, 1);
        assert_eq!(played.chunks, [4, 8, 6]);
        assert_eq!(played.finished, 1);
        assert_eq!(played.volume, 0.5);
        drop(played);
        assert_eq!(handle.speaking(), Ok(false));
        // Nothing to say opens no device.
        handle.speak(output.clone(), "  ", "", 1.0, 1.0).unwrap();
        wait_until_silent(&handle).unwrap();
        assert_eq!(lock(&output.played).opened, 1);
        assert!(handle.speak(output, "One.", "nobody", 1.0, 1.0).is_err());
    }

    #[test]
    fn cancel_silences_a_speech_at_once() {
        let (permit, gate) = mpsc::channel();
        let handle = Handle::new(Arc::new(FakeSynth {
            gate: Some(Mutex::new(gate)),
            fail_on: None,
        }));
        let output = Arc::new(FakeOutput::default());
        handle
            .speak(output.clone(), "One. Two. Three.", "", 1.0, 1.0)
            .unwrap();
        assert_eq!(handle.speaking(), Ok(true));
        permit.send(()).unwrap();
        wait_for("the first piece", || lock(&output.played).chunks.len() == 1);
        handle.cancel();
        // Silent to the caller at once, though the worker is still inside the model.
        assert_eq!(handle.speaking(), Ok(false));
        drop(permit);
        handle.shutdown();
        assert_eq!(lock(&output.played).chunks, [4]);
        assert_eq!(lock(&output.played).finished, 1);
    }

    #[test]
    fn a_new_speech_replaces_the_one_in_flight() {
        let (permit, gate) = mpsc::channel();
        let handle = Handle::new(Arc::new(FakeSynth {
            gate: Some(Mutex::new(gate)),
            fail_on: None,
        }));
        let output = Arc::new(FakeOutput::default());
        handle
            .speak(output.clone(), "Old one. Old two.", "", 1.0, 1.0)
            .unwrap();
        handle.speak(output.clone(), "New.", "", 1.0, 1.0).unwrap();
        drop(permit);
        wait_until_silent(&handle).unwrap();
        handle.shutdown();
        // The old speech was stopped before it said anything.
        assert_eq!(lock(&output.played).chunks, [4]);
    }

    #[test]
    fn failures_are_reported_once() {
        let handle = Handle::new(Arc::new(FakeSynth {
            gate: None,
            fail_on: Some("Two."),
        }));
        let output = Arc::new(FakeOutput::default());
        handle
            .speak(output.clone(), "One. Two. Three.", "", 1.0, 1.0)
            .unwrap();
        assert_eq!(
            wait_until_silent(&handle),
            Err("cannot say Two.".to_string())
        );
        assert_eq!(handle.speaking(), Ok(false));
        assert_eq!(lock(&output.played).chunks, [4]);
        assert_eq!(lock(&output.played).finished, 1);

        // No output device: the speech fails, nothing is played.
        let handle = Handle::new(Arc::new(FakeSynth::default()));
        let deaf = Arc::new(FakeOutput {
            fail_open: true,
            ..FakeOutput::default()
        });
        handle.speak(deaf.clone(), "One.", "", 1.0, 1.0).unwrap();
        assert_eq!(
            wait_until_silent(&handle),
            Err("no default audio output device".to_string())
        );
        assert!(lock(&deaf.played).chunks.is_empty());
    }
}
