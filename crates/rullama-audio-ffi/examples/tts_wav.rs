//! Synthesize text to a WAV file with Kokoro, without opening an audio
//! device: a quick check of a model, a voice and the phonemizer.
//!
//! ```sh
//! cargo run -p rullama-audio-ffi --release --example tts_wav -- \
//!     model.onnx voices-v1.0.bin out.wav af_heart 1.0 "Text to say."
//! ```
//!
//! Prints the voices, the phonemes of each piece and how fast it was
//! synthesized (audio seconds per second of work).

use std::path::Path;
use std::time::Instant;

use rullama_audio_ffi::tts::kokoro::Kokoro;
use rullama_audio_ffi::tts::{SAMPLE_RATE, Synthesizer, chunk};

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model, voices, out, voice, speed, text] = args.as_slice() else {
        return Err("usage: tts_wav <model.onnx> <voices> <out.wav> <voice> <speed> <text>".into());
    };
    let speed: f32 = speed.parse().map_err(|e| format!("speed: {e}"))?;

    let started = Instant::now();
    let kokoro = Kokoro::load(Path::new(model), Path::new(voices))?;
    println!("loaded in {:.2} s", started.elapsed().as_secs_f32());
    println!("voices: {}", kokoro.voices_json());
    let voice = kokoro.resolve_voice(voice)?;
    let british = kokoro.voices().get(&voice).is_some_and(|v| v.british());
    for piece in chunk::chunks(text) {
        println!("  {piece}\n    {}", kokoro.phonemes(&piece, british)?);
    }

    let mut audio: Vec<f32> = Vec::new();
    let started = Instant::now();
    let mut last = started;
    kokoro.synthesize(text, &voice, speed, &|| false, &mut |pcm| {
        let now = Instant::now();
        println!(
            "piece: {:.2} s of audio in {:.2} s (first audio after {:.2} s)",
            pcm.len() as f32 / SAMPLE_RATE as f32,
            (now - last).as_secs_f32(),
            (now - started).as_secs_f32(),
        );
        last = now;
        audio.extend_from_slice(pcm);
        true
    })?;
    let took = started.elapsed().as_secs_f32();
    let secs = audio.len() as f32 / SAMPLE_RATE as f32;
    println!(
        "{secs:.2} s of audio in {took:.2} s: {:.1}x real time",
        secs / took.max(1e-6)
    );

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(out, spec).map_err(|e| format!("{out}: {e}"))?;
    for sample in &audio {
        let s = (sample.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16;
        writer.write_sample(s).map_err(|e| format!("{out}: {e}"))?;
    }
    writer.finalize().map_err(|e| format!("{out}: {e}"))?;
    println!("wrote {out}");
    Ok(())
}
