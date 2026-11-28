//! Kokoro voice packs: which voices a file holds, and each one's style
//! vectors.
//!
//! A voice is a table of 256-float style vectors, one row per input length
//! (510 rows in Kokoro v1.0): synthesis of `n` phoneme tokens uses row
//! `n - 1`. Two layouts are read:
//!
//! - a NumPy `.npz` archive of `<voice>.npy` arrays (kokoro-onnx's
//!   `voices-v1.0.bin`), stored without compression;
//! - a directory of `<voice>.bin` files of raw little-endian `f32`
//!   (onnx-community's `voices/` folder), or one such file.
//!
//! A voice id says what it is: `af_heart` is **A**merican, **f**emale,
//! "Heart". Only the languages the phonemizer speaks are offered (American
//! and British English); the packs' other voices are skipped.

use std::collections::BTreeMap;
use std::path::Path;

/// Floats per style vector.
pub const STYLE_DIM: usize = 256;

/// The largest voices file read (the full v1.0 set is 28 MB).
const MAX_VOICES_BYTES: u64 = 256 * 1024 * 1024;

/// What a voice id says about the voice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoiceInfo {
    /// The id synthesis takes, e.g. `af_heart`.
    pub id: String,
    /// A display name, e.g. `Heart`.
    pub name: String,
    /// BCP 47 language tag: `en-US` or `en-GB`.
    pub lang: &'static str,
    /// The language as shown to people: `American English`.
    pub language: &'static str,
    /// `female` or `male`.
    pub gender: &'static str,
}

impl VoiceInfo {
    /// Whether the voice speaks British English.
    pub fn british(&self) -> bool {
        self.lang == "en-GB"
    }
}

/// What `id` says about its voice, or `None` for an id of another shape or a
/// language that is not spoken here.
pub fn describe(id: &str) -> Option<VoiceInfo> {
    let (prefix, name) = id.split_once('_')?;
    let mut chars = prefix.chars();
    let (lang, gender) = (chars.next()?, chars.next()?);
    if chars.next().is_some() || name.is_empty() {
        return None;
    }
    let (lang, language) = match lang {
        'a' => ("en-US", "American English"),
        'b' => ("en-GB", "British English"),
        _ => return None,
    };
    let gender = match gender {
        'f' => "female",
        'm' => "male",
        _ => return None,
    };
    let mut display = String::new();
    for (i, word) in name.split('_').filter(|w| !w.is_empty()).enumerate() {
        if i > 0 {
            display.push(' ');
        }
        let mut letters = word.chars();
        if let Some(first) = letters.next() {
            display.extend(first.to_uppercase());
            display.push_str(letters.as_str());
        }
    }
    Some(VoiceInfo {
        id: id.to_string(),
        name: display,
        lang,
        language,
        gender,
    })
}

/// One voice's style table.
struct Pack {
    info: VoiceInfo,
    /// `rows × STYLE_DIM` floats.
    styles: Vec<f32>,
}

/// The voices of a file or folder.
#[derive(Default)]
pub struct Voices {
    packs: BTreeMap<String, Pack>,
}

fn floats(bytes: &[u8], what: &str) -> Result<Vec<f32>, String> {
    if bytes.is_empty() || !bytes.len().is_multiple_of(STYLE_DIM * 4) {
        return Err(format!(
            "{what}: {} bytes is not a table of {STYLE_DIM}-float styles",
            bytes.len()
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

/// The data of a `.npy` array of little-endian `f32` in C order.
fn npy_floats<'a>(npy: &'a [u8], what: &str) -> Result<&'a [u8], String> {
    let bad = |why: &str| format!("{what}: {why}");
    if npy.len() < 10 || &npy[..6] != b"\x93NUMPY" {
        return Err(bad("not a NumPy array"));
    }
    let (header_len, header_at) = match npy[6] {
        1 => (usize::from(u16::from_le_bytes([npy[8], npy[9]])), 10),
        2 | 3 => {
            if npy.len() < 12 {
                return Err(bad("truncated NumPy header"));
            }
            (
                u32::from_le_bytes([npy[8], npy[9], npy[10], npy[11]]) as usize,
                12,
            )
        }
        v => return Err(format!("{what}: NumPy format version {v} is not supported")),
    };
    let data_at = header_at + header_len;
    let header = npy
        .get(header_at..data_at)
        .ok_or_else(|| bad("truncated NumPy header"))?;
    let header = String::from_utf8_lossy(header);
    let compact: String = header.chars().filter(|c| !c.is_whitespace()).collect();
    if !compact.contains("'descr':'<f4'") {
        return Err(bad("the array is not little-endian float32"));
    }
    if !compact.contains("'fortran_order':False") {
        return Err(bad("the array is not in C order"));
    }
    Ok(&npy[data_at..])
}

/// The stored (uncompressed) members of a zip archive: `(name, data)`.
fn zip_members(zip: &[u8]) -> Result<Vec<(String, &[u8])>, String> {
    const EOCD: [u8; 4] = [0x50, 0x4b, 0x05, 0x06];
    const CENTRAL: [u8; 4] = [0x50, 0x4b, 0x01, 0x02];
    const LOCAL: [u8; 4] = [0x50, 0x4b, 0x03, 0x04];
    let bad = |why: &str| format!("not a readable voices archive ({why})");
    let u16_at = |at: usize| -> Result<usize, String> {
        zip.get(at..at + 2)
            .map(|b| usize::from(u16::from_le_bytes([b[0], b[1]])))
            .ok_or_else(|| bad("truncated"))
    };
    let u32_at = |at: usize| -> Result<usize, String> {
        zip.get(at..at + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
            .ok_or_else(|| bad("truncated"))
    };
    // The end-of-central-directory record is the last 22 bytes plus a comment.
    let eocd = (0..=zip.len().saturating_sub(22))
        .rev()
        .take(66_000)
        .find(|&at| zip.get(at..at + 4) == Some(&EOCD[..]))
        .ok_or_else(|| bad("no zip directory"))?;
    let count = u16_at(eocd + 10)?;
    let mut at = u32_at(eocd + 16)?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        if zip.get(at..at + 4) != Some(&CENTRAL[..]) {
            return Err(bad("bad directory entry"));
        }
        let method = u16_at(at + 10)?;
        let size = u32_at(at + 20)?;
        let stored = u32_at(at + 24)?;
        let name_len = u16_at(at + 28)?;
        let extra_len = u16_at(at + 30)?;
        let comment_len = u16_at(at + 32)?;
        let local = u32_at(at + 42)?;
        let name = zip
            .get(at + 46..at + 46 + name_len)
            .ok_or_else(|| bad("truncated"))?;
        let name = String::from_utf8_lossy(name).into_owned();
        at += 46 + name_len + extra_len + comment_len;
        if method != 0 || size != stored {
            return Err(format!(
                "the voices archive member {name} is compressed (only stored archives are read)"
            ));
        }
        if size == u32::MAX as usize || local == u32::MAX as usize {
            return Err(bad("zip64 members are not supported"));
        }
        if zip.get(local..local + 4) != Some(&LOCAL[..]) {
            return Err(bad("bad member header"));
        }
        let data_at = local + 30 + u16_at(local + 26)? + u16_at(local + 28)?;
        let data = zip
            .get(data_at..data_at + size)
            .ok_or_else(|| bad("truncated"))?;
        out.push((name, data));
    }
    Ok(out)
}

fn read_capped(path: &Path) -> Result<Vec<u8>, String> {
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("cannot read voices {}: {e}", path.display()))?;
    if meta.len() > MAX_VOICES_BYTES {
        return Err(format!(
            "voices file {} is too large ({} bytes)",
            path.display(),
            meta.len()
        ));
    }
    std::fs::read(path).map_err(|e| format!("cannot read voices {}: {e}", path.display()))
}

impl Voices {
    /// Read the voices at `path`: an `.npz` archive, a folder of `.bin`
    /// files, or one `.bin` file. Fails when it holds no voice spoken here.
    pub fn load(path: &Path) -> Result<Self, String> {
        let mut voices = Self::default();
        if path.is_dir() {
            let entries = std::fs::read_dir(path)
                .map_err(|e| format!("cannot read voices {}: {e}", path.display()))?;
            for entry in entries.flatten() {
                let file = entry.path();
                if file.extension().and_then(|e| e.to_str()) != Some("bin") {
                    continue;
                }
                let Some(id) = file.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                if describe(id).is_some() {
                    voices.add(id, floats(&read_capped(&file)?, id)?);
                }
            }
        } else {
            let bytes = read_capped(path)?;
            if bytes.starts_with(b"PK") {
                for (name, data) in zip_members(&bytes)? {
                    let id = name.strip_suffix(".npy").unwrap_or(&name);
                    if describe(id).is_some() {
                        voices.add(id, floats(npy_floats(data, id)?, id)?);
                    }
                }
            } else {
                let id = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
                if describe(id).is_some() {
                    voices.add(id, floats(&bytes, id)?);
                }
            }
        }
        if voices.packs.is_empty() {
            return Err(format!(
                "no English Kokoro voices found in {}",
                path.display()
            ));
        }
        Ok(voices)
    }

    /// Add a voice (ids that [`describe`] does not know are ignored).
    pub fn add(&mut self, id: &str, styles: Vec<f32>) {
        if let Some(info) = describe(id) {
            self.packs.insert(id.to_string(), Pack { info, styles });
        }
    }

    /// The voices, ordered by id.
    pub fn list(&self) -> Vec<&VoiceInfo> {
        self.packs.values().map(|p| &p.info).collect()
    }

    /// The voice `id`.
    pub fn get(&self, id: &str) -> Option<&VoiceInfo> {
        self.packs.get(id).map(|p| &p.info)
    }

    /// The voice used when none is named: `af_heart`, else the first.
    pub fn default_voice(&self) -> Option<&VoiceInfo> {
        self.get("af_heart")
            .or_else(|| self.list().into_iter().next())
    }

    /// The style vector of `id` for an input of `tokens` phoneme tokens.
    pub fn style(&self, id: &str, tokens: usize) -> Option<&[f32]> {
        let styles = &self.packs.get(id)?.styles;
        let rows = styles.len() / STYLE_DIM;
        let row = tokens.saturating_sub(1).min(rows.checked_sub(1)?);
        styles.get(row * STYLE_DIM..(row + 1) * STYLE_DIM)
    }

    /// The voices as a JSON array of
    /// `{"id","name","lang","language","gender","default"}`, ordered by id.
    pub fn to_json(&self) -> String {
        let default = self.default_voice().map(|v| v.id.clone());
        let mut out = String::from("[");
        for (i, v) in self.list().into_iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            // Ids and names are ASCII letters, digits, spaces and underscores
            // (`describe` only passes those through file names), so nothing
            // needs escaping beyond what `json_string` does.
            out.push_str(&format!(
                "{{\"id\":{},\"name\":{},\"lang\":\"{}\",\"language\":\"{}\",\"gender\":\"{}\",\"default\":{}}}",
                json_string(&v.id),
                json_string(&v.name),
                v.lang,
                v.language,
                v.gender,
                default.as_deref() == Some(v.id.as_str()),
            ));
        }
        out.push(']');
        out
    }
}

/// `s` as a JSON string literal.
fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A style table of `rows` rows whose row `r` is filled with `base + r`.
    fn table(rows: usize, base: f32) -> Vec<f32> {
        (0..rows)
            .flat_map(|r| std::iter::repeat_n(base + r as f32, STYLE_DIM))
            .collect()
    }

    fn le_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// A `.npy` (format 1.0) of `values` shaped `(rows, 1, 256)`.
    fn npy(values: &[f32]) -> Vec<u8> {
        let mut header = format!(
            "{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, 1, {STYLE_DIM}), }}",
            values.len() / STYLE_DIM
        );
        while (10 + header.len() + 1) % 64 != 0 {
            header.push(' ');
        }
        header.push('\n');
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend((header.len() as u16).to_le_bytes());
        out.extend(header.as_bytes());
        out.extend(le_bytes(values));
        out
    }

    /// A stored zip of `members`, as `numpy.savez` writes one.
    fn zip(members: &[(&str, Vec<u8>)], method: u16) -> Vec<u8> {
        let mut out = Vec::new();
        let mut central = Vec::new();
        for (name, data) in members {
            let local = out.len() as u32;
            let size = data.len() as u32;
            // An extra field in the local header only, as zip64-ready writers add.
            let extra = [0x01u8, 0x00, 0x04, 0x00, 0, 0, 0, 0];
            out.extend([0x50, 0x4b, 0x03, 0x04]);
            out.extend(45u16.to_le_bytes()); // version
            out.extend([0u8; 2]); // flags
            out.extend(method.to_le_bytes());
            out.extend([0u8; 8]); // time, date, crc
            out.extend(size.to_le_bytes());
            out.extend(size.to_le_bytes());
            out.extend((name.len() as u16).to_le_bytes());
            out.extend((extra.len() as u16).to_le_bytes());
            out.extend(name.as_bytes());
            out.extend(extra);
            out.extend(data);

            central.extend([0x50, 0x4b, 0x01, 0x02]);
            central.extend([0u8; 6]); // versions, flags
            central.extend(method.to_le_bytes());
            central.extend([0u8; 8]); // time, date, crc
            central.extend(size.to_le_bytes());
            central.extend(size.to_le_bytes());
            central.extend((name.len() as u16).to_le_bytes());
            central.extend([0u8; 12]); // extra, comment, disk, attributes
            central.extend(local.to_le_bytes());
            central.extend(name.as_bytes());
        }
        let directory_at = out.len() as u32;
        let directory_len = central.len() as u32;
        out.extend(central);
        out.extend([0x50, 0x4b, 0x05, 0x06]);
        out.extend([0u8; 4]); // disk numbers
        out.extend((members.len() as u16).to_le_bytes());
        out.extend((members.len() as u16).to_le_bytes());
        out.extend(directory_len.to_le_bytes());
        out.extend(directory_at.to_le_bytes());
        out.extend([0u8; 2]); // comment length
        out
    }

    #[test]
    fn ids_describe_their_voice() {
        let heart = describe("af_heart").unwrap();
        assert_eq!(
            (
                heart.name.as_str(),
                heart.lang,
                heart.language,
                heart.gender
            ),
            ("Heart", "en-US", "American English", "female")
        );
        assert!(!heart.british());
        let george = describe("bm_george").unwrap();
        assert_eq!(
            (george.name.as_str(), george.lang, george.gender),
            ("George", "en-GB", "male")
        );
        assert!(george.british());
        assert_eq!(describe("af_v0_nicole").unwrap().name, "V0 Nicole");
        // Other languages, blends and odd names are not offered.
        for id in [
            "jf_alpha", "zm_yunxi", "ef_dora", "af", "af_", "afx_sky", "ax_sky", "", "heart",
        ] {
            assert_eq!(describe(id), None, "{id}");
        }
    }

    #[test]
    fn style_rows_follow_the_input_length() {
        let mut voices = Voices::default();
        voices.add("af_heart", table(510, 100.0));
        voices.add("jf_alpha", table(510, 0.0));
        assert_eq!(voices.list().len(), 1);
        let row = |tokens: usize| voices.style("af_heart", tokens).unwrap()[0];
        assert_eq!(row(1), 100.0);
        assert_eq!(row(0), 100.0);
        assert_eq!(row(42), 141.0);
        assert_eq!(row(510), 609.0);
        assert_eq!(row(5000), 609.0);
        assert_eq!(voices.style("af_heart", 7).unwrap().len(), STYLE_DIM);
        assert!(voices.style("af_bella", 7).is_none());
    }

    #[test]
    fn reads_an_npz_archive() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("voices-v1.0.bin");
        let archive = zip(
            &[
                ("af_heart.npy", npy(&table(3, 1.0))),
                ("bm_george.npy", npy(&table(2, 50.0))),
                ("zf_xiaobei.npy", npy(&table(2, 9.0))),
            ],
            0,
        );
        std::fs::write(&path, &archive).unwrap();
        let voices = Voices::load(&path).unwrap();
        let ids: Vec<&str> = voices.list().iter().map(|v| v.id.as_str()).collect();
        assert_eq!(ids, ["af_heart", "bm_george"]);
        assert_eq!(voices.style("af_heart", 3).unwrap()[STYLE_DIM - 1], 3.0);
        assert_eq!(voices.style("bm_george", 1).unwrap()[0], 50.0);
        assert_eq!(voices.default_voice().unwrap().id, "af_heart");
        assert_eq!(
            voices.to_json(),
            concat!(
                r#"[{"id":"af_heart","name":"Heart","lang":"en-US","language":"American English","gender":"female","default":true},"#,
                r#"{"id":"bm_george","name":"George","lang":"en-GB","language":"British English","gender":"male","default":false}]"#
            )
        );

        // A compressed archive, a damaged one and one with no English voice are errors.
        std::fs::write(&path, zip(&[("af_heart.npy", npy(&table(1, 0.0)))], 8)).unwrap();
        assert!(Voices::load(&path).err().unwrap().contains("compressed"));
        std::fs::write(&path, &archive[..archive.len() - 30]).unwrap();
        assert!(Voices::load(&path).is_err());
        std::fs::write(&path, zip(&[("zf_xiaobei.npy", npy(&table(1, 0.0)))], 0)).unwrap();
        assert!(Voices::load(&path).err().unwrap().contains("no English"));
        assert!(Voices::load(&dir.path().join("missing.bin")).is_err());
    }

    #[test]
    fn reads_raw_bin_files() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("af_sky.bin"), le_bytes(&table(4, 7.0))).unwrap();
        std::fs::write(dir.path().join("bf_emma.bin"), le_bytes(&table(4, 8.0))).unwrap();
        std::fs::write(dir.path().join("notes.txt"), b"not a voice").unwrap();
        std::fs::write(dir.path().join("pf_dora.bin"), b"skipped unread").unwrap();
        let voices = Voices::load(dir.path()).unwrap();
        let ids: Vec<&str> = voices.list().iter().map(|v| v.id.as_str()).collect();
        assert_eq!(ids, ["af_sky", "bf_emma"]);
        assert_eq!(voices.default_voice().unwrap().id, "af_sky");
        assert_eq!(voices.style("bf_emma", 2).unwrap()[0], 9.0);

        let one = Voices::load(&dir.path().join("bf_emma.bin")).unwrap();
        assert_eq!(one.list().len(), 1);

        std::fs::write(dir.path().join("am_adam.bin"), [0u8; 100]).unwrap();
        assert!(Voices::load(dir.path()).err().unwrap().contains("am_adam"));
    }

    #[test]
    fn rejects_arrays_of_another_type() {
        let mut wrong = npy(&table(1, 0.0));
        let at = wrong.windows(3).position(|w| w == b"<f4").unwrap();
        wrong[at..at + 3].copy_from_slice(b"<f8");
        assert!(npy_floats(&wrong, "v").err().unwrap().contains("float32"));
        assert!(npy_floats(b"junk", "v").is_err());
        assert_eq!(json_string("a\"b\\c\n"), "\"a\\\"b\\\\c\\u000a\"");
    }
}
