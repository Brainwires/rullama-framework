# rullama-audio-ffi

A small C ABI over [rullama-hardware](../rullama-hardware/README.md)'s local
audio stack, built as a shared library for hosts that load native code at
runtime, such as Deno's `Deno.dlopen` (Qutty uses it this way).

It covers:

- **Capture**: the default microphone through cpal, in the device's native
  format, mixed to mono and capped at 120 s (buffered at the device rate,
  about 23 MB at 48 kHz), then resampled to 16 kHz `f32` when it stops.
- **Speech-to-text**: whisper.cpp through whisper-rs. English, greedy
  decoding, `min(4, cores)` threads, no timestamps, whisper's own logging
  silenced.
- **Silence trimming**: WebRTC VAD (least aggressive mode) cuts leading and
  trailing silence and keeps 250 ms of padding on each side. A capture with
  less than ~300 ms of speech gives an empty transcript, not an error.
  Building without the `vad` feature falls back to rullama-hardware's energy
  VAD.
- **Playback**: WAV files on the default output device through cpal. Playback
  can be stopped.
- **Text-to-speech** (the `tts-kokoro` feature, on by default):
  [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) v1.0 through ONNX
  Runtime, American and British English. Text is cut into pieces that grow
  (the first sentence first), each synthesized and played as soon as it is
  ready, so speech starts after about half a second and can be stopped at
  once. See [Text-to-speech](#text-to-speech).

Nothing is sent over the network at run time. (Building with `tts-kokoro`
downloads ONNX Runtime's prebuilt static library once, see below.)

## Build

```sh
cargo build -p rullama-audio-ffi --release
# -> target/release/librullama_audio_ffi.dylib (macOS)
# -> target/release/librullama_audio_ffi.so    (Linux)
```

Build requirements: a C/C++ toolchain, `cmake` (for whisper.cpp) and libclang
(whisper-rs-sys runs bindgen; set `WHISPER_DONT_GENERATE_BINDINGS=1` to use its
bundled bindings instead). macOS has all three with the Xcode command line
tools plus `cmake`. On Debian/Ubuntu: `cmake clang libclang-dev` and
`libasound2-dev` (ALSA, for cpal).

On macOS the dylib's install name is `@rpath/librullama_audio_ffi.dylib`, so
it can be copied into an app's support folder and loaded by absolute path.
Whisper runs on the CPU (using Accelerate). The optional `metal` feature
passes through to `whisper-rs/metal`.

| Feature | Default | Effect |
|---|---|---|
| `vad` | yes | WebRTC VAD trimming (otherwise energy VAD) |
| `metal` | no | whisper.cpp on the GPU via Metal |
| `tts-kokoro` | yes | Kokoro text-to-speech (`rla_tts_*`); adds ONNX Runtime and the phonemizer's dictionaries: the macOS arm64 library grows from 2.5 MB to 50 MB |

With `tts-kokoro`, the `ort` crate's build script downloads a prebuilt static
ONNX Runtime 1.22 for the target from `cdn.pyke.io` (checked against a hash
in the crate) and links it in: the build needs network access once, and TLS
through the system (`libssl-dev` on Debian/Ubuntu). `ort` is pinned to
`2.0.0-rc.10`, the last release with a prebuilt library for Intel macOS. The
shared library has no new runtime dependency: nothing but the one file is
shipped. Build with `--no-default-features --features vad` to leave speech
out; the `rla_tts_*` functions are still exported, `rla_tts_available`
returns 0 and `rla_tts_load` fails.

Models are not bundled. Use any ggml whisper model, e.g.
`ggml-base.en-q5_1.bin` from
[ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp).

## ABI

The header is [`include/rullama_audio.h`](include/rullama_audio.h); a test
(`tests/abi.rs`) checks that its prototypes and `#define`s match the Rust
exports. Paths passed in are NUL-terminated UTF-8. Return codes: `>= 0` ok,
`-1` error (message via `rla_last_error`), `-2` wrong state, `-3` no model
loaded, `-4` no audio device.

**Versions.** `rla_abi_version()` returns `RLA_ABI_VERSION`. Version 1 is the
capture / transcription / playback set below (up to `rla_shutdown`); it has no
`rla_abi_version`, so a host that must work with an older library treats a
missing symbol as version 1. Version 2 adds `rla_abi_version` and the
`rla_tts_*` functions and changes nothing in version 1.

**Ownership.** The library never returns memory for the caller to free, so
there are no free functions. `rla_version` returns a static string. Every
other output (error text, transcripts) is copied into a caller-owned
`(buf, cap)` buffer: at most `cap - 1` bytes plus a NUL, never splitting a
UTF-8 character. The return value is the full byte length without the NUL, so
`len >= cap` means the output was truncated; call again with a bigger buffer,
or pass `NULL, 0` first to ask for the size. Use the returned length rather
than looking for the NUL. Transcripts are valid UTF-8 (invalid bytes from the
model are replaced with U+FFFD).

**Threading.** Every function catches panics at the boundary (a panic returns
`-1`, or the neutral value for functions without an error code, and sets an
`internal panic: ...` last error). All state is held behind mutexes, so any
function can be called from any thread, including Deno `nonblocking` calls.
There is one engine per process. The last-error slot is process-wide, not per
thread (a thread-local slot would lose errors from Deno's `nonblocking` calls,
which run on another thread): read it right after the failing call, and
serialize calls if exact attribution matters. `rla_capture_start` and
`rla_play_wav` can block for up to 5 s while a device opens;
`rla_transcribe_wav` blocks for the whole transcription.

**Lifetime.** There is no init function; state is created on first use. Call
`rla_shutdown` before unloading the library (`Deno.dlopen(...).close()`): it
stops capture and playback (streams closed, threads joined), aborts and joins
the transcription worker, makes any `rla_transcribe_wav` running on another
thread return `-1` promptly, and unloads the model. Wait for such a call to
return before unloading. The library stays usable after `rla_shutdown`; load a
model again to transcribe.

**Limits.** Captures stop buffering at 120 s (what was captured is kept). WAV
files over 256 MiB are rejected by `rla_transcribe_wav` and `rla_play_wav`.
`rla_cancel` and `rla_shutdown` abort a whisper inference in flight through
whisper.cpp's abort callback, so abandoned transcriptions do not pile up.

```c
const char* rla_version(void);                          // static, "rullama-audio-ffi <version>"
int32_t  rla_last_error(uint8_t* buf, size_t cap);      // copy last error (truncated, NUL-terminated); returns full byte length
int32_t  rla_stt_load(const char* model_path);          // load or replace the whisper ggml model; 0 ok
int32_t  rla_stt_loaded(void);                          // 1 loaded, 0 not
int32_t  rla_capture_start(void);                       // open default input; -2 if not idle/done; -4 no device
int32_t  rla_capture_stop(void);                        // stop, transcribe on a worker (state -> 2); -2 not capturing; -3 no model
int32_t  rla_capture_stop_wav(const char* wav_path);    // stop WITHOUT transcribing, write trimmed 16 kHz mono 16-bit WAV; returns ms written; -2 / -1
int32_t  rla_cancel(void);                              // stop capture / abort transcription, state -> 0; always 0
int32_t  rla_state(void);                               // 0 idle, 1 capturing, 2 transcribing, 3 done, 4 error
float    rla_level(void);                               // input RMS 0..1 of the last ~100 ms while capturing, else 0
uint32_t rla_captured_ms(void);                         // ms captured in this capture
int32_t  rla_take_transcript(uint8_t* buf, size_t cap); // state 3: copy, return length, consume only if len < cap; -2 otherwise; state 4: -1 and reset
int32_t  rla_transcribe_wav(const char* wav_path, uint8_t* buf, size_t cap); // synchronous WAV -> text; does not touch capture state
int32_t  rla_play_wav(const char* wav_path);            // play on default output, returns at once (0), stops previous playback
int32_t  rla_play_stop(void);                           // stop playback; 0
int32_t  rla_playing(void);                             // 1 while playing
int32_t  rla_shutdown(void);                            // stop everything, join threads, unload model (call before unloading); 0
```

### State machine

```
            rla_capture_start            rla_capture_stop
  0 idle  ───────────────────►  1 capturing ───────────────► 2 transcribing ──► 3 done
    ▲  ▲                           │   │                          │      └────► 4 error
    │  └── rla_capture_stop_wav ───┘   │                          │
    └──────────── rla_cancel (from any state) ────────────────────┘
  3 done  ── rla_take_transcript (fits) ──► 0      3 done ── rla_capture_start ──► 1
  4 error ── rla_take_transcript (-1)   ──► 0
```

Details:

- `rla_capture_stop` without a model returns `-3` and leaves the capture
  running, so the caller can load a model and stop again, or cancel.
- `rla_capture_start` from state 3 discards the transcript that was not
  taken.
- `rla_captured_ms` counts up live while capturing and keeps the final length
  after a stop, until the next start or cancel.
- `rla_take_transcript` and `rla_transcribe_wav` copy at most `cap - 1` bytes
  (never splitting a UTF-8 character) and always return the full length.
  Pass `NULL, 0` to ask for the size.
- `rla_transcribe_wav` accepts any sample rate, mono or stereo, 16-bit int or
  32-bit float. It resamples and trims the audio the same way as a capture.
- On macOS the host app needs microphone permission
  (`NSMicrophoneUsageDescription`). Without it, cpal records silence and the
  transcript is empty.

### Text-to-speech

```c
int32_t  rla_abi_version(void);                          // RLA_ABI_VERSION (2)
int32_t  rla_tts_available(void);                        // 1 when built with tts-kokoro
uint32_t rla_tts_sample_rate(void);                      // 24000
int32_t  rla_tts_load(const char* model_path, const char* voices_path);      // handle > 0, or -1; blocks while the model loads
int32_t  rla_tts_list_voices(const char* voices_path, uint8_t* buf, size_t cap); // a voices file's voices as JSON, no model needed
int32_t  rla_tts_free(int32_t handle);                   // stop and unload; -1 unknown handle
int32_t  rla_tts_voices(int32_t handle, uint8_t* buf, size_t cap);           // the loaded voices as JSON; returns full byte length
int32_t  rla_tts_synthesize(int32_t handle, const char* text, const char* voice, float speed,
                            rla_tts_chunk_fn on_chunk, void* user_data);     // blocking; 0 done, 1 stopped early, -1 error
int32_t  rla_tts_speak(int32_t handle, const char* text, const char* voice, float speed, float volume); // play on the default output; returns at once
int32_t  rla_tts_cancel(int32_t handle);                 // silence the speech now, stop a synthesis in flight
int32_t  rla_tts_speaking(int32_t handle);               // 1 speaking, 0 silent, -1 once if the speech failed

typedef int32_t (*rla_tts_chunk_fn)(const float* samples, size_t len, void* user_data); // mono f32 at 24 kHz; return 0 to go on
```

- **Files.** Nothing is bundled or downloaded: the host provides a Kokoro
  v1.0 ONNX model and voices. `model_path` is any of the exports of
  [onnx-community/Kokoro-82M-v1.0-ONNX](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX)
  (`onnx/model.onnx` is the full-precision one, 326 MB) or of
  [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0).
  `voices_path` is kokoro-onnx's `voices-v1.0.bin` (a NumPy `.npz`, stored
  uncompressed), a folder of onnx-community's `voices/<voice>.bin` files, or
  one such file.
- **Handles** are positive integers, not pointers: a call on a freed or
  unknown handle returns `-1`, never touches freed memory. One model takes a
  few hundred MB of memory while loaded; `rla_tts_free` (or `rla_shutdown`)
  releases it.
- **Voices.** The JSON is an array, ordered by id, of
  `{"id":"af_heart","name":"Heart","lang":"en-US","language":"American English","gender":"female","default":true}`.
  Only the voices whose language can be phonemized are listed: American (`a?_*`)
  and British (`b?_*`) English, 28 of the 54 in v1.0. Pass a voice's `id`, or
  `NULL` / `""` for the default (`af_heart` when present).
- **Streaming.** Text is cut into pieces at sentence ends: the first piece is
  the first sentence (cut at a clause mark if it is long), and each later
  piece may be half again as long as everything before it, up to 250
  characters. `rla_tts_synthesize` calls `on_chunk` once per piece, on the
  calling thread, with mono `f32` samples at 24 kHz that are valid only
  during the call. `rla_tts_speak` plays the pieces through cpal (resampled to
  the device's rate with a windowed sinc) from a worker thread, one speech at
  a time per handle; a new `rla_tts_speak` replaces the one in progress.
- **Cancelling** (barge-in). `rla_tts_cancel` silences the output at once and
  makes a running `rla_tts_synthesize` return `1` before its next piece (the
  inference of the piece in progress is left to finish in the background;
  pieces take a fraction of a second).
- **Failures of a speech** that happen after `rla_tts_speak` returned (no
  output device, a model error) make `rla_tts_speaking` return `-1` once, with
  the message in `rla_last_error`.
- **Speed** is 0.5–2 (clamped; 1 is normal), **volume** 0–1.
- On an Apple M-series CPU with four threads the full-precision model
  synthesizes at four to five times real time, and the first audio of a
  reply is ready after about 0.4 s. The 8-bit exports are smaller but run at
  half that speed on a CPU.

To hear nothing and still check a model, a voice and the phonemes, write a
WAV:

```sh
cargo run -p rullama-audio-ffi --release --example tts_wav -- \
    model.onnx voices-v1.0.bin out.wav af_heart 1.0 "The build finished. All 42 tests passed."
```

#### How text becomes phonemes (and why there is no espeak)

Kokoro reads phonemes, and was trained on the ones
[misaki](https://github.com/hexgrad/misaki) writes. The usual Kokoro setups
phonemize with [espeak-ng](https://github.com/espeak-ng/espeak-ng), or use it
for the words misaki's dictionary lacks. espeak-ng is GPL-3.0, and linking it
into this library would put the library and the programs that load it under
the GPL, so it is **not used at all**:

- [misaki-rs](https://crates.io/crates/misaki-rs) (MIT), a Rust port of
  misaki's English pipeline that matches misaki 0.9.4 on its test corpora,
  does the main work: misaki's own dictionaries (Apache-2.0, well over
  100,000 words for each of American and British English), part-of-speech-aware lookups
  ("I *read* the report you *read* yesterday"), numbers, stress. It is built
  with its `espeak` feature off.
- Words the dictionary does not have go to `src/tts/lts.rs`: the small
  seq2seq model of [g2p_en](https://github.com/Kyubyong/g2p) (Apache-2.0,
  trained on CMUdict, which is BSD-2-Clause), run in plain Rust from
  `data/g2p_en.f16` (1.7 MB; `tools/convert_g2p_en.py` regenerates it from
  the g2p_en wheel), with its ARPAbet output written in misaki's alphabet.
  Words with no vowel letter, short all-capital words and digits are spelled
  out. Nothing is ever dropped silently.

Other languages need their own phonemizers (misaki has Japanese, Chinese and
more, with their own dependencies) and are not offered yet: the voices of
other languages in a voices file are not listed.

### Deno example

```ts
const lib = Deno.dlopen("/path/to/librullama_audio_ffi.dylib", {
  rla_stt_load: { parameters: ["buffer"], result: "i32" },
  rla_transcribe_wav: { parameters: ["buffer", "buffer", "usize"], result: "i32" },
});
const cstr = (s: string) => new TextEncoder().encode(s + "\0");
lib.symbols.rla_stt_load(cstr("/models/ggml-base.en-q5_1.bin"));
const buf = new Uint8Array(4096);
const n = lib.symbols.rla_transcribe_wav(cstr("/tmp/clip.wav"), buf, BigInt(buf.length));
console.log(new TextDecoder().decode(buf.subarray(0, Math.min(n, buf.length - 1))));
// Before lib.close(): (declare it as { parameters: [], result: "i32" })
// lib.symbols.rla_shutdown();
```

## Tests

```sh
cargo test -p rullama-audio-ffi
RLA_WHISPER_MODEL=/path/ggml-base.en-q5_1.bin cargo test -p rullama-audio-ffi
```

The state machine is tested against a fake audio source and a fake
transcriber, so no test opens a microphone. The speech tests use a fake model
and a fake output for the same reason (no model file, no output device); the
phonemizer, the chunking, the voice-file readers and the resampler are tested
for real. The whisper integration test
(`tests/whisper_wav.rs`) transcribes `tests/fixtures/phrase.wav` ("Run the
tests in the second tile.") through the C functions. It is skipped unless
`RLA_WHISPER_MODEL` is set.

## Licensing

The crate is MIT OR Apache-2.0, like the rest of the workspace. The shared
library statically links:

| Component | License |
|---|---|
| [whisper.cpp](https://github.com/ggml-org/whisper.cpp) / ggml (via whisper-rs-sys) | MIT |
| [whisper-rs](https://codeberg.org/tazz4843/whisper-rs) | Unlicense |
| [webrtc-vad](https://crates.io/crates/webrtc-vad) (crate) | MIT |
| libfvad / WebRTC VAD sources bundled by webrtc-vad | BSD-3-Clause (plus the WebRTC PATENTS grant) |
| [cpal](https://github.com/RustAudio/cpal) | Apache-2.0 |
| [hound](https://github.com/ruuda/hound) | Apache-2.0 |

With the `tts-kokoro` feature it also links or embeds:

| Component | License |
|---|---|
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) 1.22 (static, via [ort](https://github.com/pykeio/ort), MIT OR Apache-2.0) | MIT |
| [misaki-rs](https://github.com/MicheleYin/misaki-rs) (crate) | MIT |
| misaki-rs's dependencies: fancy-regex (MIT), num2words (MIT OR Apache-2.0), unicode-normalization (MIT OR Apache-2.0, Unicode-3.0), waken_snowball (BSD-3-Clause), language-tokenizer (WTFPL) | permissive |
| [misaki](https://github.com/hexgrad/misaki)'s English dictionaries, embedded by misaki-rs | Apache-2.0 |
| The part-of-speech tagger weights and tokenizer rules embedded by misaki-rs (extracted from [spaCy](https://github.com/explosion/spaCy)'s `en_core_web_sm`) | MIT |
| [g2p_en](https://github.com/Kyubyong/g2p)'s letter-to-sound weights (`data/g2p_en.f16`) | Apache-2.0 (trained on [CMUdict](https://github.com/cmusphinx/cmudict), BSD-2-Clause) |
| Kokoro's phoneme vocabulary (`src/tts/vocab.rs`, from [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)'s `config.json`) | Apache-2.0 |

All are permissive; ship their notices with an app that bundles the library
(`NOTICE.md` lists the embedded data). **No GPL code is linked**: espeak-ng,
which most Kokoro setups use for phonemes, is deliberately left out (see
[above](#how-text-becomes-phonemes-and-why-there-is-no-espeak)), and
`cargo tree -p rullama-audio-ffi | grep -i espeak` prints nothing.

Model weights are not part of the crate. The ggml conversions of OpenAI's
Whisper models are MIT-licensed; Kokoro-82M's weights and voices are
Apache-2.0.

## Why some pieces bypass rullama-hardware

The crate reuses rullama-hardware's WAV decoder (`decode_wav`), its VAD
(`WebRtcVad` / `EnergyVad` segment detection) and its audio types. It talks to
cpal and whisper-rs directly where rullama-hardware's async APIs don't fit a
synchronous C ABI:

- `CpalCapture` opens the device at the caller's rate and format (16 kHz i16
  is often rejected by CoreAudio and ALSA) and reports stream errors only
  asynchronously. The ABI needs a synchronous `-4`, the device's native
  format, and a level meter.
- `CpalPlayback::play` is async, blocks until the clip ends, and cannot be
  stopped. `rla_play_wav` must return at once and be stoppable.
- `WhisperStt` reloads the model on every call. The ABI loads it once
  (`rla_stt_load`) and reuses the context.
