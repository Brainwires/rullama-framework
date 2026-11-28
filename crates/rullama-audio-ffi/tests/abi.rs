//! C ABI behaviour that needs neither a model nor an audio device.
//!
//! Nothing here opens the microphone: only calls that are rejected before any
//! device is touched (wrong state, no model, bad path) are made.

use std::ffi::CStr;
use std::sync::{Mutex, MutexGuard};

use rullama_audio_ffi::*;

/// The last-error slot and the engine are process-wide: the tests that call
/// into the library take turns.
fn serial() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn last_error() -> String {
    let mut buf = [0u8; 512];
    let n = unsafe { rla_last_error(buf.as_mut_ptr(), buf.len()) };
    assert!(n >= 0);
    String::from_utf8(buf[..n as usize].to_vec()).unwrap()
}

#[test]
fn idle_abi_contract() {
    let _turn = serial();
    let v = unsafe { CStr::from_ptr(rla_version()) }.to_str().unwrap();
    assert!(v.starts_with("rullama-audio-ffi "), "{v}");

    assert_eq!(rla_state(), 0);
    assert_eq!(rla_stt_loaded(), 0);
    assert_eq!(rla_level(), 0.0);
    assert_eq!(rla_captured_ms(), 0);
    assert_eq!(rla_playing(), 0);

    assert_eq!(rla_capture_stop(), -2);
    assert!(last_error().contains("not capturing"));
    let out = c"/tmp/rla-should-not-exist.wav";
    assert_eq!(unsafe { rla_capture_stop_wav(out.as_ptr()) }, -2);

    let mut buf = [0u8; 16];
    assert_eq!(
        unsafe { rla_take_transcript(buf.as_mut_ptr(), buf.len()) },
        -2
    );
    assert_eq!(rla_cancel(), 0);
    assert_eq!(rla_state(), 0);
    assert_eq!(rla_play_stop(), 0);

    // No model: -3 (the WAV is never read).
    let fixture = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/phrase.wav\0");
    let n = unsafe { rla_transcribe_wav(fixture.as_ptr().cast(), buf.as_mut_ptr(), buf.len()) };
    assert_eq!(n, -3);
    assert!(last_error().contains("no speech model"));

    // Missing file for playback is an error, raised before any device access.
    let missing = c"/nonexistent/rla.wav";
    assert_eq!(unsafe { rla_play_wav(missing.as_ptr()) }, -1);
    assert!(last_error().contains("/nonexistent/rla.wav"));
    assert_eq!(rla_playing(), 0);

    // rla_last_error truncates and reports the full length.
    let full = last_error();
    let mut small = [0xAAu8; 5];
    let n = unsafe { rla_last_error(small.as_mut_ptr(), small.len()) };
    assert_eq!(n as usize, full.len());
    assert_eq!(&small[..4], &full.as_bytes()[..4]);
    assert_eq!(small[4], 0);

    // Shutdown is safe when idle and repeatable, and leaves the library usable.
    for _ in 0..3 {
        assert_eq!(rla_shutdown(), 0);
        assert_eq!(rla_state(), 0);
        assert_eq!(rla_stt_loaded(), 0);
        assert_eq!(rla_playing(), 0);
    }
    assert_eq!(rla_capture_stop(), -2);
}

/// The speech calls that need no model: versions, bad arguments, unknown
/// handles. Nothing here opens an output device.
#[test]
fn tts_abi_contract_without_a_model() {
    let _turn = serial();
    assert_eq!(rla_abi_version(), 2);
    assert_eq!(rla_tts_sample_rate(), 24_000);
    assert_eq!(rla_tts_available(), i32::from(cfg!(feature = "tts-kokoro")));

    // Loading: null and missing paths are errors with a message.
    let model = c"/nonexistent/kokoro.onnx";
    let voices = c"/nonexistent/voices.bin";
    assert_eq!(
        unsafe { rla_tts_load(std::ptr::null(), voices.as_ptr()) },
        -1
    );
    assert_eq!(last_error(), "path is null");
    assert_eq!(unsafe { rla_tts_load(model.as_ptr(), voices.as_ptr()) }, -1);
    if cfg!(feature = "tts-kokoro") {
        assert!(last_error().contains("/nonexistent/kokoro.onnx"));
    } else {
        assert!(last_error().contains("tts-kokoro"));
    }

    // Listing a voices file needs no model: a folder of raw voice tables.
    let dir = tempfile::tempdir().unwrap();
    let table: Vec<u8> = std::iter::repeat_n(0.5f32.to_le_bytes(), 2 * 256)
        .flatten()
        .collect();
    std::fs::write(dir.path().join("bf_emma.bin"), &table).unwrap();
    std::fs::write(dir.path().join("af_heart.bin"), &table).unwrap();
    let path = std::ffi::CString::new(dir.path().to_str().unwrap()).unwrap();
    let mut json = [0u8; 512];
    let n = unsafe { rla_tts_list_voices(path.as_ptr(), json.as_mut_ptr(), json.len()) };
    assert_eq!(
        std::str::from_utf8(&json[..n as usize]).unwrap(),
        concat!(
            r#"[{"id":"af_heart","name":"Heart","lang":"en-US","language":"American English","gender":"female","default":true},"#,
            r#"{"id":"bf_emma","name":"Emma","lang":"en-GB","language":"British English","gender":"female","default":false}]"#
        )
    );
    // The length alone (no buffer), and a missing file.
    let len = unsafe { rla_tts_list_voices(path.as_ptr(), std::ptr::null_mut(), 0) };
    assert_eq!(len, n);
    assert_eq!(
        unsafe { rla_tts_list_voices(voices.as_ptr(), json.as_mut_ptr(), json.len()) },
        -1
    );
    assert!(last_error().contains("/nonexistent/voices.bin"));

    // No handle exists: every call says so and touches nothing.
    unsafe extern "C" fn never(_: *const f32, _: usize, _: *mut std::ffi::c_void) -> i32 {
        panic!("no audio is synthesized without a model");
    }
    let text = c"Hello.";
    let mut buf = [0u8; 64];
    for handle in [0, 1, -7, i32::MAX] {
        let unknown = format!("unknown speech handle {handle}");
        assert_eq!(
            unsafe { rla_tts_voices(handle, buf.as_mut_ptr(), buf.len()) },
            -1
        );
        assert_eq!(last_error(), unknown);
        let n = unsafe {
            rla_tts_synthesize(
                handle,
                text.as_ptr(),
                std::ptr::null(),
                1.0,
                Some(never),
                std::ptr::null_mut(),
            )
        };
        assert_eq!((n, last_error()), (-1, unknown.clone()));
        let n = unsafe { rla_tts_speak(handle, text.as_ptr(), c"af_heart".as_ptr(), 1.0, 1.0) };
        assert_eq!((n, last_error()), (-1, unknown.clone()));
        assert_eq!(
            (rla_tts_cancel(handle), last_error()),
            (-1, unknown.clone())
        );
        assert_eq!(
            (rla_tts_speaking(handle), last_error()),
            (-1, unknown.clone())
        );
        assert_eq!((rla_tts_free(handle), last_error()), (-1, unknown));
    }

    // Bad arguments are caught before the handle is looked up.
    let n = unsafe { rla_tts_speak(1, std::ptr::null(), std::ptr::null(), 1.0, 1.0) };
    assert_eq!((n, last_error()), (-1, "text is null".to_string()));
    let bad = [0xFFu8, 0xFE, 0];
    let n = unsafe { rla_tts_speak(1, text.as_ptr(), bad.as_ptr().cast(), 1.0, 1.0) };
    assert_eq!(
        (n, last_error()),
        (-1, "voice is not valid UTF-8".to_string())
    );
    let n = unsafe {
        rla_tts_synthesize(
            1,
            text.as_ptr(),
            std::ptr::null(),
            1.0,
            None,
            std::ptr::null_mut(),
        )
    };
    assert_eq!((n, last_error()), (-1, "on_chunk is null".to_string()));

    assert_eq!(rla_shutdown(), 0);
}

/// The header's prototypes, as `name -> (return type, parameter types)`, with
/// the Rust signature each one must have. The fn-pointer coercions are checked
/// by the compiler; the strings are checked against `include/rullama_audio.h`.
#[test]
fn header_matches_rust_signatures() {
    use std::ffi::{c_char, c_void};

    // Rust side: fails to compile if any exported signature drifts.
    let _: extern "C" fn() -> *const c_char = rla_version;
    let _: unsafe extern "C" fn(*mut u8, usize) -> i32 = rla_last_error;
    let _: unsafe extern "C" fn(*const c_char) -> i32 = rla_stt_load;
    let _: extern "C" fn() -> i32 = rla_stt_loaded;
    let _: extern "C" fn() -> i32 = rla_capture_start;
    let _: extern "C" fn() -> i32 = rla_capture_stop;
    let _: unsafe extern "C" fn(*const c_char) -> i32 = rla_capture_stop_wav;
    let _: extern "C" fn() -> i32 = rla_cancel;
    let _: extern "C" fn() -> i32 = rla_state;
    let _: extern "C" fn() -> f32 = rla_level;
    let _: extern "C" fn() -> u32 = rla_captured_ms;
    let _: unsafe extern "C" fn(*mut u8, usize) -> i32 = rla_take_transcript;
    let _: unsafe extern "C" fn(*const c_char, *mut u8, usize) -> i32 = rla_transcribe_wav;
    let _: unsafe extern "C" fn(*const c_char) -> i32 = rla_play_wav;
    let _: extern "C" fn() -> i32 = rla_play_stop;
    let _: extern "C" fn() -> i32 = rla_playing;
    let _: extern "C" fn() -> i32 = rla_shutdown;
    let _: extern "C" fn() -> i32 = rla_abi_version;
    let _: extern "C" fn() -> i32 = rla_tts_available;
    let _: extern "C" fn() -> u32 = rla_tts_sample_rate;
    let _: unsafe extern "C" fn(*const c_char, *const c_char) -> i32 = rla_tts_load;
    let _: unsafe extern "C" fn(*const c_char, *mut u8, usize) -> i32 = rla_tts_list_voices;
    let _: extern "C" fn(i32) -> i32 = rla_tts_free;
    let _: unsafe extern "C" fn(i32, *mut u8, usize) -> i32 = rla_tts_voices;
    let _: unsafe extern "C" fn(
        i32,
        *const c_char,
        *const c_char,
        f32,
        Option<RlaTtsChunkFn>,
        *mut c_void,
    ) -> i32 = rla_tts_synthesize;
    let _: unsafe extern "C" fn(i32, *const c_char, *const c_char, f32, f32) -> i32 = rla_tts_speak;
    let _: extern "C" fn(i32) -> i32 = rla_tts_cancel;
    let _: extern "C" fn(i32) -> i32 = rla_tts_speaking;
    // The callback type the header's `rla_tts_chunk_fn` typedef declares.
    let _: Option<unsafe extern "C" fn(*const f32, usize, *mut c_void) -> i32> =
        None::<RlaTtsChunkFn>;

    // C side, with the C types that correspond to the Rust ones above
    // (int32_t = i32, uint32_t = u32, float = f32, size_t = usize,
    // uint8_t * = *mut u8, const char * = *const c_char, void * = *mut c_void,
    // rla_tts_chunk_fn = Option<RlaTtsChunkFn>).
    let expected: &[(&str, &str, &[&str])] = &[
        ("rla_version", "const char *", &[]),
        ("rla_last_error", "int32_t", &["uint8_t *", "size_t"]),
        ("rla_stt_load", "int32_t", &["const char *"]),
        ("rla_stt_loaded", "int32_t", &[]),
        ("rla_capture_start", "int32_t", &[]),
        ("rla_capture_stop", "int32_t", &[]),
        ("rla_capture_stop_wav", "int32_t", &["const char *"]),
        ("rla_cancel", "int32_t", &[]),
        ("rla_state", "int32_t", &[]),
        ("rla_level", "float", &[]),
        ("rla_captured_ms", "uint32_t", &[]),
        ("rla_take_transcript", "int32_t", &["uint8_t *", "size_t"]),
        (
            "rla_transcribe_wav",
            "int32_t",
            &["const char *", "uint8_t *", "size_t"],
        ),
        ("rla_play_wav", "int32_t", &["const char *"]),
        ("rla_play_stop", "int32_t", &[]),
        ("rla_playing", "int32_t", &[]),
        ("rla_shutdown", "int32_t", &[]),
        ("rla_abi_version", "int32_t", &[]),
        ("rla_tts_available", "int32_t", &[]),
        ("rla_tts_sample_rate", "uint32_t", &[]),
        ("rla_tts_load", "int32_t", &["const char *", "const char *"]),
        (
            "rla_tts_list_voices",
            "int32_t",
            &["const char *", "uint8_t *", "size_t"],
        ),
        ("rla_tts_free", "int32_t", &["int32_t"]),
        (
            "rla_tts_voices",
            "int32_t",
            &["int32_t", "uint8_t *", "size_t"],
        ),
        (
            "rla_tts_synthesize",
            "int32_t",
            &[
                "int32_t",
                "const char *",
                "const char *",
                "float",
                "rla_tts_chunk_fn",
                "void *",
            ],
        ),
        (
            "rla_tts_speak",
            "int32_t",
            &["int32_t", "const char *", "const char *", "float", "float"],
        ),
        ("rla_tts_cancel", "int32_t", &["int32_t"]),
        ("rla_tts_speaking", "int32_t", &["int32_t"]),
    ];

    let header = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/include/rullama_audio.h"
    ))
    .unwrap();
    let parsed = parse_prototypes(&header);
    let names: Vec<&str> = parsed.iter().map(|p| p.0.as_str()).collect();
    let expected_names: Vec<&str> = expected.iter().map(|e| e.0).collect();
    assert_eq!(
        names, expected_names,
        "header declares a different set of functions"
    );
    for ((name, ret, params), (ename, eret, eparams)) in parsed.iter().zip(expected) {
        assert_eq!(
            (name.as_str(), ret.as_str()),
            (*ename, *eret),
            "return type of {name}"
        );
        assert_eq!(params, eparams, "parameter types of {name}");
    }

    // The #defines match the Rust constants.
    let defines = [
        ("RLA_OK", rullama_audio_ffi::error::OK),
        ("RLA_ERROR", rullama_audio_ffi::error::ERROR),
        ("RLA_WRONG_STATE", rullama_audio_ffi::error::WRONG_STATE),
        ("RLA_NO_MODEL", rullama_audio_ffi::error::NO_MODEL),
        ("RLA_NO_DEVICE", rullama_audio_ffi::error::NO_DEVICE),
        ("RLA_STATE_IDLE", rullama_audio_ffi::engine::STATE_IDLE),
        (
            "RLA_STATE_CAPTURING",
            rullama_audio_ffi::engine::STATE_CAPTURING,
        ),
        (
            "RLA_STATE_TRANSCRIBING",
            rullama_audio_ffi::engine::STATE_TRANSCRIBING,
        ),
        ("RLA_STATE_DONE", rullama_audio_ffi::engine::STATE_DONE),
        ("RLA_STATE_ERROR", rullama_audio_ffi::engine::STATE_ERROR),
        ("RLA_ABI_VERSION", rullama_audio_ffi::ABI_VERSION),
        (
            "RLA_TTS_SAMPLE_RATE",
            rullama_audio_ffi::tts::SAMPLE_RATE as i32,
        ),
    ];
    for (name, value) in defines {
        let line = header
            .lines()
            .find(|l| l.split_whitespace().nth(1) == Some(name) && l.starts_with("#define"))
            .unwrap_or_else(|| panic!("missing #define {name}"));
        let text: String = line
            .split_whitespace()
            .nth(2)
            .unwrap()
            .chars()
            .filter(|c| *c != '(' && *c != ')')
            .collect();
        assert_eq!(text.parse::<i32>().unwrap(), value, "#define {name}");
    }
}

/// The header's `rla_tts_chunk_fn` typedef, spelled out.
#[test]
fn header_declares_the_chunk_callback() {
    let header = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/include/rullama_audio.h"
    ))
    .unwrap();
    assert!(header.contains(
        "typedef int32_t (*rla_tts_chunk_fn)(const float *samples, size_t len, void *user_data);"
    ));
}

/// Declarations of the form `<type> rla_x(<params>);`, comments stripped,
/// parameter names dropped, `*` spacing normalised to `type *`.
fn parse_prototypes(header: &str) -> Vec<(String, String, Vec<String>)> {
    let mut code = String::new();
    let mut rest = header;
    while let Some(start) = rest.find("/*") {
        code.push_str(&rest[..start]);
        let end = rest[start..].find("*/").expect("unterminated comment") + start + 2;
        rest = &rest[end..];
    }
    code.push_str(rest);

    let norm_type = |t: &str| {
        let t = t.replace('*', " * ");
        let words: Vec<&str> = t.split_whitespace().collect();
        words.join(" ")
    };
    // Each declaration ends with `;` and starts on its own line, after any
    // preprocessor lines or earlier declarations.
    code.split(';')
        .map(|chunk| chunk.trim().rsplit('\n').next().unwrap_or("").trim())
        .filter(|d| d.contains("rla_") && d.ends_with(')') && !d.starts_with('#'))
        // `typedef int32_t (*rla_tts_chunk_fn)(...)` declares a type, not a function.
        .filter(|d| !d.starts_with("typedef"))
        .map(|decl| {
            let open = decl.find('(').unwrap();
            let head = &decl[..open];
            let name_at = head
                .rfind(|c: char| !(c.is_alphanumeric() || c == '_'))
                .unwrap()
                + 1;
            let name = head[name_at..].to_string();
            let ret = norm_type(&head[..name_at]);
            let inner = &decl[open + 1..decl.len() - 1];
            let params = if inner.trim() == "void" {
                Vec::new()
            } else {
                inner
                    .split(',')
                    .map(|p| {
                        // Drop the parameter name (the last identifier).
                        let p = p.trim();
                        let cut = p
                            .rfind(|c: char| !(c.is_alphanumeric() || c == '_'))
                            .map_or(0, |i| i + 1);
                        norm_type(&p[..cut])
                    })
                    .collect()
            };
            (name, ret, params)
        })
        .collect()
}
