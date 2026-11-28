//! Saying synthesized speech out loud: one speech at a time per model, on a
//! worker thread that synthesizes piece by piece and hands each piece to the
//! audio output as soon as it is ready, so speech starts after the first
//! sentence rather than after the whole text.
//!
//! The output is a trait ([`SpeechOutput`]) so the state machine is tested
//! without a device; `cpal_io::CpalSpeechOutput` is the real one.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use super::Synthesizer;
use crate::engine::lock;
use crate::error::panic_message;

/// How long [`Speaker::shutdown`] waits for a worker that is stuck (inside
/// the audio backend, say) before leaving it behind.
const JOIN_TIMEOUT: Duration = Duration::from_secs(8);

/// Where a speech's audio goes once the first piece is ready.
pub trait SpeechOutput: Send + Sync {
    /// Open the output. `stop` is set when the speech is cancelled: the
    /// output must fall silent at once. `volume` is 0–1.
    fn open(&self, stop: Arc<AtomicBool>, volume: f32) -> Result<Box<dyn SpeechSink>, String>;
}

/// An open output. It lives on the speech's worker thread only (a cpal
/// stream cannot move between threads).
pub trait SpeechSink {
    /// Queue a piece (mono `f32` at `tts::SAMPLE_RATE`) to play after what is
    /// already queued.
    fn push(&mut self, pcm: &[f32]) -> Result<(), String>;

    /// No more pieces follow: play out what is queued (unless stopped), then
    /// close.
    fn finish(self: Box<Self>);
}

const SPEAKING: i32 = 1;
const DONE: i32 = 0;
const FAILED: i32 = -1;

struct Status {
    state: AtomicI32,
    error: Mutex<String>,
}

/// A speech's worker thread.
struct Worker {
    thread: JoinHandle<()>,
    /// Closed when the thread is about to return.
    ended: mpsc::Receiver<()>,
}

impl Worker {
    fn has_ended(&self) -> bool {
        self.thread.is_finished()
    }

    /// Wait for the thread, at most [`JOIN_TIMEOUT`].
    fn join(self) {
        // `recv` fails when the worker dropped its sender: it is returning.
        if let Err(mpsc::RecvTimeoutError::Timeout) = self.ended.recv_timeout(JOIN_TIMEOUT) {
            return;
        }
        let _ = self.thread.join();
    }
}

struct Speech {
    stop: Arc<AtomicBool>,
    status: Arc<Status>,
    worker: Worker,
}

/// Says one text at a time.
#[derive(Default)]
pub struct Speaker {
    current: Mutex<Option<Speech>>,
    /// Workers of stopped speeches that may still be inside the model.
    retired: Mutex<Vec<Worker>>,
}

/// The worker: synthesize, play, record how it ended.
fn run(
    synth: &dyn Synthesizer,
    output: &dyn SpeechOutput,
    stop: &Arc<AtomicBool>,
    text: &str,
    voice: &str,
    speed: f32,
    volume: f32,
) -> Result<(), String> {
    let mut sink: Option<Box<dyn SpeechSink>> = None;
    let mut failure: Option<String> = None;
    let result = synth.synthesize(
        text,
        voice,
        speed,
        &|| stop.load(Ordering::SeqCst),
        &mut |pcm| {
            if sink.is_none() {
                match output.open(stop.clone(), volume) {
                    Ok(opened) => sink = Some(opened),
                    Err(e) => {
                        failure = Some(e);
                        return false;
                    }
                }
            }
            if let Some(open) = sink.as_mut()
                && let Err(e) = open.push(pcm)
            {
                failure = Some(e);
                return false;
            }
            !stop.load(Ordering::SeqCst)
        },
    );
    if let Some(open) = sink {
        open.finish();
    }
    match (failure, result) {
        (Some(e), _) | (None, Err(e)) => Err(e),
        (None, Ok(_)) => Ok(()),
    }
}

impl Speaker {
    /// Stop what is being said and start saying `text`. Returns once the
    /// worker thread is started; a later failure (no output device, a model
    /// error) is reported by [`Speaker::speaking`].
    pub fn speak(
        &self,
        synth: Arc<dyn Synthesizer>,
        output: Arc<dyn SpeechOutput>,
        text: String,
        voice: String,
        speed: f32,
        volume: f32,
    ) -> Result<(), String> {
        let mut current = lock(&self.current);
        if let Some(old) = current.take() {
            self.retire(old);
        }
        let stop = Arc::new(AtomicBool::new(false));
        let status = Arc::new(Status {
            state: AtomicI32::new(SPEAKING),
            error: Mutex::new(String::new()),
        });
        let (ended_tx, ended) = mpsc::channel::<()>();
        let (thread_stop, thread_status) = (stop.clone(), status.clone());
        let thread = std::thread::Builder::new()
            .name("rla-tts".into())
            .spawn(move || {
                let outcome = catch_unwind(AssertUnwindSafe(|| {
                    run(
                        synth.as_ref(),
                        output.as_ref(),
                        &thread_stop,
                        &text,
                        &voice,
                        speed,
                        volume,
                    )
                }))
                .unwrap_or_else(|p| Err(format!("internal panic: {}", panic_message(&p))));
                match outcome {
                    // A speech that was stopped did not fail, whatever it ran into.
                    Err(e) if !thread_stop.load(Ordering::SeqCst) => {
                        *lock(&thread_status.error) = e;
                        thread_status.state.store(FAILED, Ordering::SeqCst);
                    }
                    _ => thread_status.state.store(DONE, Ordering::SeqCst),
                }
                drop(ended_tx);
            })
            .map_err(|e| format!("cannot start the speech thread: {e}"))?;
        *current = Some(Speech {
            stop,
            status,
            worker: Worker { thread, ended },
        });
        Ok(())
    }

    /// Silence `speech` now and keep its worker until it has returned.
    fn retire(&self, speech: Speech) {
        speech.stop.store(true, Ordering::SeqCst);
        let mut retired = lock(&self.retired);
        retired.retain(|w| !w.has_ended());
        retired.push(speech.worker);
    }

    /// Stop what is being said (a no-op when silent). Does not wait for the
    /// worker: the output is silenced at once and the model is left to finish
    /// the piece it is on.
    pub fn stop(&self) {
        let taken = lock(&self.current).take();
        if let Some(speech) = taken {
            self.retire(speech);
        }
    }

    /// `Ok(true)` while a speech is being synthesized or played, `Ok(false)`
    /// when silent. A speech that failed gives its error once, then
    /// `Ok(false)`.
    pub fn speaking(&self) -> Result<bool, String> {
        let mut current = lock(&self.current);
        let Some(speech) = current.as_ref() else {
            return Ok(false);
        };
        match speech.status.state.load(Ordering::SeqCst) {
            SPEAKING => Ok(true),
            state => {
                let error = std::mem::take(&mut *lock(&speech.status.error));
                if let Some(done) = current.take() {
                    let mut retired = lock(&self.retired);
                    retired.retain(|w| !w.has_ended());
                    retired.push(done.worker);
                }
                if state == FAILED {
                    Err(error)
                } else {
                    Ok(false)
                }
            }
        }
    }

    /// Stop, and wait for every worker thread (bounded: one stuck in the
    /// audio backend is left behind after eight seconds).
    pub fn shutdown(&self) {
        self.stop();
        let workers: Vec<Worker> = std::mem::take(&mut *lock(&self.retired));
        for worker in workers {
            worker.join();
        }
    }
}
