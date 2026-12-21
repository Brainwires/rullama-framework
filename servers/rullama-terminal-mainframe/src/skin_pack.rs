//! Phase 3 Sandboxed Community Skin Pack format & ECDSA P-256 signature verifier.
//!
//! Community Skin Packs customize the visual design tokens, declarative vector
//! chrome templates, procedural audio earcons, voice persona hints, and
//! form-factor layout rules of Brainwires Terminal Fabric endpoints while
//! maintaining strict sandboxing:
//! - **Zero executable JavaScript or dynamic code** (no `<script>`, no inline
//!   event handlers, no `javascript:` / `data:` / `url()` CSS injection).
//! - **Zero elevated privileges** (the `privileges` list must be empty).
//! - **Deterministic canonical digest + ECDSA P-256 signature** over the
//!   serialized manifest (`SHA-256("brainwires.skin_pack.v1\0" || canonical_json)`).
//! - **IP-clean built-in packs**: [`builtin_futuristic_skin`],
//!   [`builtin_industrial_skin`], and [`builtin_minimal_skin`].

use std::collections::BTreeMap;

use p256::ecdsa::signature::{Signer, Verifier};
use p256::ecdsa::{Signature, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Current Skin Pack manifest schema version.
pub const SKIN_PACK_SCHEMA_VERSION: u16 = 1;

/// Domain-separation prefix for Skin Pack SHA-256 signing digests.
pub const SKIN_PACK_DIGEST_DOMAIN: &[u8] = b"brainwires.skin_pack.v1\0";

/// Maximum serialized manifest byte length accepted by the sandbox (128 KiB).
pub const MAX_SKIN_PACK_BYTES: usize = 128 * 1024;

/// Maximum number of vector component templates permitted in a single Skin Pack.
pub const MAX_VECTOR_TEMPLATES: usize = 64;

/// Maximum number of vector primitives inside a single component template.
pub const MAX_PRIMITIVES_PER_TEMPLATE: usize = 32;

/// Validation and signature verification errors for Skin Packs.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum SkinPackError {
    /// Schema version does not match [`SKIN_PACK_SCHEMA_VERSION`].
    #[error("unsupported skin pack schema version {got} (expected {expected})")]
    UnsupportedSchemaVersion {
        /// Version found in manifest.
        got: u16,
        /// Expected version.
        expected: u16,
    },

    /// Serialized manifest exceeded [`MAX_SKIN_PACK_BYTES`].
    #[error("skin pack manifest size {size} exceeds sandbox ceiling {max} bytes")]
    ManifestTooLarge {
        /// Actual byte length.
        size: usize,
        /// Maximum allowed bytes.
        max: usize,
    },

    /// Skin Pack requested forbidden runtime privileges or violated sandbox constraints.
    #[error("skin pack sandbox violation: {reason}")]
    SandboxViolation {
        /// Explanation of the rejected construct.
        reason: String,
    },

    /// Manifest version string is not valid SemVer.
    #[error("invalid skin pack SemVer `{version}`: {reason}")]
    InvalidVersion {
        /// Offending version string.
        version: String,
        /// Parse diagnostic.
        reason: String,
    },

    /// Publisher key id is not registered in the trusted publisher keyring.
    #[error("untrusted skin pack publisher key `{0}`")]
    UntrustedPublisher(String),

    /// Signature hex encoding or DER/fixed bytes were malformed.
    #[error("malformed skin pack signature: {reason}")]
    MalformedSignature {
        /// Parse diagnostic.
        reason: String,
    },

    /// Cryptographic ECDSA P-256 signature verification failed.
    #[error("invalid ECDSA P-256 signature for skin pack `{pack_id}` from publisher `{key_id}`")]
    InvalidSignature {
        /// Skin pack identifier.
        pack_id: String,
        /// Publisher key identifier.
        key_id: String,
    },

    /// Canonical serialization failed.
    #[error("canonical manifest serialization error: {0}")]
    Serialization(String),
}

/// Terminal form factor keys for responsive Skin Pack layout rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkinFormFactor {
    /// Handheld touchscreen phone.
    Phone,
    /// Wall-mounted touchscreen panel.
    WallPanel,
    /// 10-foot living-room television with remote.
    Tv,
    /// Desktop workstation or browser window.
    Desktop,
    /// Spatial XR headset (Quest 3 / Vision Pro / Android XR).
    SpatialXr,
    /// Monocular/binocular AR smart glasses.
    HudGlasses,
}

/// Declarative visual design tokens (strictly validated CSS primitives; zero code).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesignTokens {
    /// Primary background color (`#RRGGBB`, `#RRGGBBAA`, `rgb(...)`, or `rgba(...)`).
    pub bg_primary: String,
    /// Elevated card surface color.
    pub bg_surface: String,
    /// Primary foreground text color.
    pub fg_primary: String,
    /// Muted / secondary text color.
    pub fg_muted: String,
    /// Primary accent color.
    pub accent_primary: String,
    /// Warning status tone color.
    pub tone_warn: String,
    /// Critical / alert status tone color.
    pub tone_critical: String,
    /// Nominal / healthy status tone color.
    pub tone_ok: String,
    /// Safe CSS font-family stack (alphanumeric, spaces, commas, quotes, hyphens only).
    pub font_family: String,
    /// Base corner radius in pixels (`0..=48`).
    pub radius_px: u16,
    /// Base spacing unit in pixels (`2..=32`).
    pub spacing_unit_px: u16,
    /// Transition duration in milliseconds (`0..=600`).
    pub motion_ms: u16,
}

/// Strictly declarative vector geometry primitives (no raw HTML/SVG strings, no scripts).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VectorPrimitive {
    /// Safe SVG path `d` attribute (restricted to path commands `M L H V C S Q T A Z` + numbers).
    Path {
        /// Validated SVG path command sequence.
        d: String,
        /// Optional validated stroke color token or hex color.
        stroke: Option<String>,
        /// Optional validated fill color token or hex color.
        fill: Option<String>,
        /// Stroke width (`0.0..=16.0`).
        stroke_width: f32,
    },
    /// Rounded or sharp rectangle.
    Rect {
        /// Top-left X coordinate.
        x: f32,
        /// Top-left Y coordinate.
        y: f32,
        /// Width.
        width: f32,
        /// Height.
        height: f32,
        /// Corner radius.
        rx: f32,
        /// Optional validated fill color.
        fill: Option<String>,
        /// Optional validated stroke color.
        stroke: Option<String>,
    },
    /// Circle primitive.
    Circle {
        /// Center X coordinate.
        cx: f32,
        /// Center Y coordinate.
        cy: f32,
        /// Radius.
        r: f32,
        /// Optional validated fill color.
        fill: Option<String>,
        /// Optional validated stroke color.
        stroke: Option<String>,
    },
    /// Straight line segment.
    Line {
        /// Start X.
        x1: f32,
        /// Start Y.
        y1: f32,
        /// End X.
        x2: f32,
        /// End Y.
        y2: f32,
        /// Validated stroke color.
        stroke: String,
        /// Stroke width (`0.1..=16.0`).
        stroke_width: f32,
    },
}

/// Sandboxed declarative vector template for a semantic widget frame or icon.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorComponentTemplate {
    /// ViewBox dimensions `[min_x, min_y, width, height]`.
    pub view_box: [f32; 4],
    /// Bounded list of strictly typed vector primitives.
    pub primitives: Vec<VectorPrimitive>,
}

/// Interaction events that may trigger an audio earcon cue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EarconEvent {
    /// Wake word recognized / voice floor acquired.
    WakeAck,
    /// Semantic UI action acknowledged.
    ActionConfirm,
    /// Surface handed off to another terminal.
    HandoffChime,
    /// Hardware Passkey step-up prompt opened.
    StepUpPrompt,
    /// Alert / policy denial tone.
    Alert,
}

/// Procedural oscillator waveform for sandboxed earcon synthesis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EarconWaveform {
    /// Pure sine wave.
    Sine,
    /// Soft triangle wave.
    Triangle,
    /// Crisp square wave.
    Square,
}

/// Declarative procedural earcon definition (synthesized locally; zero external media fetches).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProceduralEarcon {
    /// Oscillator waveform.
    pub waveform: EarconWaveform,
    /// Primary frequency in Hz (`80.0..=8000.0`).
    pub frequency_hz: f32,
    /// Optional second chord/arpeggio step frequency in Hz (`80.0..=8000.0`).
    pub secondary_frequency_hz: Option<f32>,
    /// Duration in milliseconds (`10..=1500`).
    pub duration_ms: u16,
    /// Output gain (`0.0..=1.0`).
    pub gain: f32,
}

/// Optional declarative TTS voice persona hint (e.g., Kokoro voice preset).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoicePersonaSpec {
    /// Voice identifier (alphanumeric, `_`, `-` only).
    pub voice_id: String,
    /// Speech rate multiplier (`0.5..=2.0`).
    pub speaking_rate: f32,
    /// Pitch multiplier (`0.5..=2.0`).
    pub pitch: f32,
    /// Optional short descriptive style label (e.g., `"calm"`, `"crisp"`).
    pub style: String,
}

/// Per-form-factor layout ergonomics rule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FormFactorLayoutRule {
    /// Maximum grid columns (`1..=6`).
    pub columns: u8,
    /// Minimum interactive target size in logical pixels (touch devices require `>= 44`).
    pub min_target_px: u16,
    /// Typography scale factor (`0.75..=2.5`).
    pub font_scale: f32,
    /// Optional maximum simultaneously visible HUD cards (used by `HudGlasses`).
    pub max_visible_cards: Option<u8>,
}

/// Complete declarative community Skin Pack manifest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkinPackManifest {
    /// Schema version (must equal [`SKIN_PACK_SCHEMA_VERSION`]).
    pub schema_version: u16,
    /// Stable lowercase slug identifier (e.g., `"futuristic"`, `"nordic-slate"`).
    pub id: String,
    /// Display name shown in terminal theme pickers.
    pub name: String,
    /// Publisher or author attribution.
    pub author: String,
    /// SemVer version string (e.g., `"1.0.0"`).
    pub version: String,
    /// SPDX license identifier (e.g., `"MIT"`, `"Apache-2.0"`, `"CC-BY-4.0"`).
    pub license: String,
    /// Short plain-text description.
    pub description: String,
    /// Declarative color, typography, and motion tokens.
    pub tokens: DesignTokens,
    /// Optional declarative vector templates keyed by semantic component slot.
    pub components: BTreeMap<String, VectorComponentTemplate>,
    /// Procedural audio earcons keyed by UI/voice event.
    pub earcons: BTreeMap<EarconEvent, ProceduralEarcon>,
    /// Optional declarative TTS voice persona hint.
    pub voice_persona: Option<VoicePersonaSpec>,
    /// Form-factor ergonomics and layout rules.
    pub form_factor_rules: BTreeMap<SkinFormFactor, FormFactorLayoutRule>,
    /// Explicit privilege list — MUST remain empty in the sandboxed format.
    #[serde(default)]
    pub privileges: Vec<String>,
}

impl SkinPackManifest {
    /// Validates every sandbox, syntax, numeric, and zero-privilege invariant.
    pub fn validate_sandbox(&self) -> Result<(), SkinPackError> {
        if self.schema_version != SKIN_PACK_SCHEMA_VERSION {
            return Err(SkinPackError::UnsupportedSchemaVersion {
                got: self.schema_version,
                expected: SKIN_PACK_SCHEMA_VERSION,
            });
        }

        if !self.privileges.is_empty() {
            return Err(SkinPackError::SandboxViolation {
                reason: format!(
                    "skin packs are strictly unprivileged; rejected requested privileges: {:?}",
                    self.privileges
                ),
            });
        }

        validate_slug(&self.id, "id")?;
        validate_plain_text(&self.name, "name", 64)?;
        validate_plain_text(&self.author, "author", 64)?;
        validate_plain_text(&self.license, "license", 48)?;
        validate_plain_text(&self.description, "description", 240)?;

        semver::Version::parse(&self.version).map_err(|e| SkinPackError::InvalidVersion {
            version: self.version.clone(),
            reason: e.to_string(),
        })?;

        validate_tokens(&self.tokens)?;

        if self.components.len() > MAX_VECTOR_TEMPLATES {
            return Err(SkinPackError::SandboxViolation {
                reason: format!(
                    "component template count {} exceeds maximum {}",
                    self.components.len(),
                    MAX_VECTOR_TEMPLATES
                ),
            });
        }
        for (slot, tpl) in &self.components {
            validate_slug(slot, "component slot")?;
            validate_vector_template(slot, tpl)?;
        }

        for (event, earcon) in &self.earcons {
            validate_earcon(*event, earcon)?;
        }

        if let Some(persona) = &self.voice_persona {
            validate_slug(&persona.voice_id, "voice_persona.voice_id")?;
            if !(0.5..=2.0).contains(&persona.speaking_rate) || !persona.speaking_rate.is_finite() {
                return Err(SkinPackError::SandboxViolation {
                    reason: "voice_persona.speaking_rate must be within 0.5..=2.0".to_owned(),
                });
            }
            if !(0.5..=2.0).contains(&persona.pitch) || !persona.pitch.is_finite() {
                return Err(SkinPackError::SandboxViolation {
                    reason: "voice_persona.pitch must be within 0.5..=2.0".to_owned(),
                });
            }
            validate_plain_text(&persona.style, "voice_persona.style", 32)?;
        }

        for (ff, rule) in &self.form_factor_rules {
            if rule.columns == 0 || rule.columns > 6 {
                return Err(SkinPackError::SandboxViolation {
                    reason: format!("form_factor {:?} columns must be 1..=6", ff),
                });
            }
            if matches!(ff, SkinFormFactor::Phone | SkinFormFactor::WallPanel)
                && rule.min_target_px < 44
            {
                return Err(SkinPackError::SandboxViolation {
                    reason: format!(
                        "touch form factor {:?} requires min_target_px >= 44 (got {})",
                        ff, rule.min_target_px
                    ),
                });
            }
            if !(0.75..=2.5).contains(&rule.font_scale) || !rule.font_scale.is_finite() {
                return Err(SkinPackError::SandboxViolation {
                    reason: format!("form_factor {:?} font_scale must be 0.75..=2.5", ff),
                });
            }
        }

        let canonical_len = self.canonical_json()?.len();
        if canonical_len > MAX_SKIN_PACK_BYTES {
            return Err(SkinPackError::ManifestTooLarge {
                size: canonical_len,
                max: MAX_SKIN_PACK_BYTES,
            });
        }

        Ok(())
    }

    /// Serializes the manifest into deterministic canonical JSON bytes.
    pub fn canonical_json(&self) -> Result<Vec<u8>, SkinPackError> {
        serde_json::to_vec(self).map_err(|e| SkinPackError::Serialization(e.to_string()))
    }

    /// Computes the domain-separated SHA-256 digest signed by publisher keys:
    /// `SHA-256("brainwires.skin_pack.v1\0" || canonical_json)`.
    pub fn canonical_digest(&self) -> Result<[u8; 32], SkinPackError> {
        let json = self.canonical_json()?;
        let mut hasher = Sha256::new();
        hasher.update(SKIN_PACK_DIGEST_DOMAIN);
        hasher.update(&json);
        let digest = hasher.finalize();
        let mut out = [0u8; 32];
        out.copy_from_slice(&digest);
        Ok(out)
    }

    /// Emits a sanitized CSS custom-property map guaranteed free of injection vectors.
    pub fn to_safe_css_variables(&self) -> Result<BTreeMap<String, String>, SkinPackError> {
        self.validate_sandbox()?;
        let mut vars = BTreeMap::new();
        vars.insert("--bw-bg-primary".to_owned(), self.tokens.bg_primary.clone());
        vars.insert("--bw-bg-surface".to_owned(), self.tokens.bg_surface.clone());
        vars.insert("--bw-fg-primary".to_owned(), self.tokens.fg_primary.clone());
        vars.insert("--bw-fg-muted".to_owned(), self.tokens.fg_muted.clone());
        vars.insert("--bw-accent".to_owned(), self.tokens.accent_primary.clone());
        vars.insert("--bw-tone-ok".to_owned(), self.tokens.tone_ok.clone());
        vars.insert("--bw-tone-warn".to_owned(), self.tokens.tone_warn.clone());
        vars.insert(
            "--bw-tone-critical".to_owned(),
            self.tokens.tone_critical.clone(),
        );
        vars.insert(
            "--bw-font-family".to_owned(),
            self.tokens.font_family.clone(),
        );
        vars.insert(
            "--bw-radius".to_owned(),
            format!("{}px", self.tokens.radius_px),
        );
        vars.insert(
            "--bw-spacing".to_owned(),
            format!("{}px", self.tokens.spacing_unit_px),
        );
        vars.insert(
            "--bw-motion".to_owned(),
            format!("{}ms", self.tokens.motion_ms),
        );
        Ok(vars)
    }
}

/// Cryptographically signed Skin Pack bundle distributed to terminals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignedSkinPack {
    /// Declarative Skin Pack manifest.
    pub manifest: SkinPackManifest,
    /// Publisher key identifier used to sign `manifest`.
    pub publisher_key_id: String,
    /// Lowercase hex-encoded 64-byte fixed-size ECDSA P-256 signature over
    /// [`SkinPackManifest::canonical_digest`].
    pub signature_hex: String,
}

/// Signs a validated [`SkinPackManifest`] with an ECDSA P-256 publisher [`SigningKey`].
pub fn sign_skin_pack(
    manifest: SkinPackManifest,
    signing_key: &SigningKey,
    publisher_key_id: impl Into<String>,
) -> Result<SignedSkinPack, SkinPackError> {
    manifest.validate_sandbox()?;
    let digest = manifest.canonical_digest()?;
    let sig: Signature = signing_key.sign(&digest);
    Ok(SignedSkinPack {
        manifest,
        publisher_key_id: publisher_key_id.into(),
        signature_hex: hex::encode(sig.to_bytes()),
    })
}

/// Verified Skin Pack keyring & sandboxed theme registry for a mainframe.
#[derive(Debug, Clone, Default)]
pub struct SkinPackRegistry {
    trusted_publishers: BTreeMap<String, VerifyingKey>,
    installed_packs: BTreeMap<String, SkinPackManifest>,
}

impl SkinPackRegistry {
    /// Creates a registry pre-populated with the 3 IP-clean built-in skins
    /// (`futuristic`, `industrial`, `minimal`).
    #[must_use]
    pub fn with_builtins() -> Self {
        let mut reg = Self::default();
        for pack in [
            builtin_futuristic_skin(),
            builtin_industrial_skin(),
            builtin_minimal_skin(),
        ] {
            reg.installed_packs.insert(pack.id.clone(), pack);
        }
        reg
    }

    /// Registers a trusted community/publisher ECDSA P-256 verifying key.
    pub fn register_publisher(&mut self, key_id: impl Into<String>, verifying_key: VerifyingKey) {
        self.trusted_publishers.insert(key_id.into(), verifying_key);
    }

    /// Verifies sandbox invariants and ECDSA P-256 signature before installing a community pack.
    pub fn verify_and_install(
        &mut self,
        bundle: &SignedSkinPack,
    ) -> Result<&SkinPackManifest, SkinPackError> {
        bundle.manifest.validate_sandbox()?;
        let verifying_key = self
            .trusted_publishers
            .get(&bundle.publisher_key_id)
            .ok_or_else(|| SkinPackError::UntrustedPublisher(bundle.publisher_key_id.clone()))?;

        let sig_bytes =
            hex::decode(&bundle.signature_hex).map_err(|e| SkinPackError::MalformedSignature {
                reason: e.to_string(),
            })?;
        let signature =
            Signature::from_slice(&sig_bytes).map_err(|e| SkinPackError::MalformedSignature {
                reason: e.to_string(),
            })?;
        let digest = bundle.manifest.canonical_digest()?;
        verifying_key
            .verify(&digest, &signature)
            .map_err(|_| SkinPackError::InvalidSignature {
                pack_id: bundle.manifest.id.clone(),
                key_id: bundle.publisher_key_id.clone(),
            })?;

        let id = bundle.manifest.id.clone();
        self.installed_packs
            .insert(id.clone(), bundle.manifest.clone());
        Ok(self.installed_packs.get(&id).expect("just inserted"))
    }

    /// Looks up an installed skin pack by identifier.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&SkinPackManifest> {
        self.installed_packs.get(id)
    }

    /// Lists all installed skin pack identifiers in deterministic order.
    #[must_use]
    pub fn installed_ids(&self) -> Vec<String> {
        self.installed_packs.keys().cloned().collect()
    }
}

fn contains_forbidden_script_pattern(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    const FORBIDDEN: &[&str] = &[
        "<script",
        "</script",
        "javascript:",
        "vbscript:",
        "data:",
        "expression(",
        "url(",
        "@import",
        "<foreignobject",
        "onload=",
        "onclick=",
        "onerror=",
        "eval(",
        "function(",
    ];
    FORBIDDEN.iter().any(|pat| lower.contains(pat))
}

fn validate_slug(value: &str, field: &str) -> Result<(), SkinPackError> {
    if value.len() < 2 || value.len() > 48 {
        return Err(SkinPackError::SandboxViolation {
            reason: format!("{field} `{value}` must be 2..=48 characters"),
        });
    }
    if !value
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
    {
        return Err(SkinPackError::SandboxViolation {
            reason: format!("{field} `{value}` may only contain [a-z0-9-_]"),
        });
    }
    Ok(())
}

fn validate_plain_text(value: &str, field: &str, max_len: usize) -> Result<(), SkinPackError> {
    if value.is_empty() || value.len() > max_len {
        return Err(SkinPackError::SandboxViolation {
            reason: format!("{field} length must be 1..={max_len}"),
        });
    }
    if contains_forbidden_script_pattern(value)
        || value.contains('<')
        || value.contains('>')
        || value.chars().any(|c| c.is_control())
    {
        return Err(SkinPackError::SandboxViolation {
            reason: format!("{field} contains disallowed markup or control characters"),
        });
    }
    Ok(())
}

fn validate_color(value: &str, field: &str) -> Result<(), SkinPackError> {
    if contains_forbidden_script_pattern(value) || value.contains(';') || value.contains('{') {
        return Err(SkinPackError::SandboxViolation {
            reason: format!("{field} `{value}` contains forbidden CSS syntax"),
        });
    }
    if let Some(hex_part) = value.strip_prefix('#') {
        if (hex_part.len() == 6 || hex_part.len() == 8)
            && hex_part.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Ok(());
        }
    } else if (value.starts_with("rgb(") || value.starts_with("rgba("))
        && value.ends_with(')')
        && value.len() <= 40
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'(' | b')' | b',' | b'.' | b' '))
    {
        return Ok(());
    }
    Err(SkinPackError::SandboxViolation {
        reason: format!("{field} `{value}` must be #RRGGBB, #RRGGBBAA, rgb(...), or rgba(...)"),
    })
}

fn validate_tokens(tokens: &DesignTokens) -> Result<(), SkinPackError> {
    validate_color(&tokens.bg_primary, "tokens.bg_primary")?;
    validate_color(&tokens.bg_surface, "tokens.bg_surface")?;
    validate_color(&tokens.fg_primary, "tokens.fg_primary")?;
    validate_color(&tokens.fg_muted, "tokens.fg_muted")?;
    validate_color(&tokens.accent_primary, "tokens.accent_primary")?;
    validate_color(&tokens.tone_warn, "tokens.tone_warn")?;
    validate_color(&tokens.tone_critical, "tokens.tone_critical")?;
    validate_color(&tokens.tone_ok, "tokens.tone_ok")?;

    if tokens.font_family.is_empty()
        || tokens.font_family.len() > 120
        || contains_forbidden_script_pattern(&tokens.font_family)
        || !tokens
            .font_family
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b' ' | b',' | b'-' | b'\'' | b'"'))
    {
        return Err(SkinPackError::SandboxViolation {
            reason: "tokens.font_family contains disallowed characters".to_owned(),
        });
    }
    if tokens.radius_px > 48 {
        return Err(SkinPackError::SandboxViolation {
            reason: "tokens.radius_px must be <= 48".to_owned(),
        });
    }
    if !(2..=32).contains(&tokens.spacing_unit_px) {
        return Err(SkinPackError::SandboxViolation {
            reason: "tokens.spacing_unit_px must be within 2..=32".to_owned(),
        });
    }
    if tokens.motion_ms > 600 {
        return Err(SkinPackError::SandboxViolation {
            reason: "tokens.motion_ms must be <= 600".to_owned(),
        });
    }
    Ok(())
}

fn validate_svg_path_data(d: &str) -> Result<(), SkinPackError> {
    if d.is_empty() || d.len() > 2048 || contains_forbidden_script_pattern(d) {
        return Err(SkinPackError::SandboxViolation {
            reason: "vector path data exceeds bounds or contains forbidden pattern".to_owned(),
        });
    }
    let valid = d.bytes().all(|b| {
        b.is_ascii_digit()
            || matches!(
                b,
                b'M' | b'm'
                    | b'L'
                    | b'l'
                    | b'H'
                    | b'h'
                    | b'V'
                    | b'v'
                    | b'C'
                    | b'c'
                    | b'S'
                    | b's'
                    | b'Q'
                    | b'q'
                    | b'T'
                    | b't'
                    | b'A'
                    | b'a'
                    | b'Z'
                    | b'z'
                    | b' '
                    | b','
                    | b'.'
                    | b'-'
                    | b'+'
            )
    });
    if !valid {
        return Err(SkinPackError::SandboxViolation {
            reason: "vector path data contains non-SVG-path characters".to_owned(),
        });
    }
    Ok(())
}

fn validate_vector_template(
    slot: &str,
    tpl: &VectorComponentTemplate,
) -> Result<(), SkinPackError> {
    if !tpl.view_box.iter().all(|v| v.is_finite())
        || tpl.view_box[2] <= 0.0
        || tpl.view_box[3] <= 0.0
    {
        return Err(SkinPackError::SandboxViolation {
            reason: format!("component `{slot}` view_box must have finite positive width/height"),
        });
    }
    if tpl.primitives.len() > MAX_PRIMITIVES_PER_TEMPLATE {
        return Err(SkinPackError::SandboxViolation {
            reason: format!(
                "component `{slot}` exceeds {MAX_PRIMITIVES_PER_TEMPLATE} vector primitives"
            ),
        });
    }
    for prim in &tpl.primitives {
        match prim {
            VectorPrimitive::Path {
                d,
                stroke,
                fill,
                stroke_width,
            } => {
                validate_svg_path_data(d)?;
                if let Some(c) = stroke {
                    validate_color(c, "vector.stroke")?;
                }
                if let Some(c) = fill {
                    validate_color(c, "vector.fill")?;
                }
                if !(0.0..=16.0).contains(stroke_width) || !stroke_width.is_finite() {
                    return Err(SkinPackError::SandboxViolation {
                        reason: "vector stroke_width must be 0.0..=16.0".to_owned(),
                    });
                }
            }
            VectorPrimitive::Rect {
                x,
                y,
                width,
                height,
                rx,
                fill,
                stroke,
            } => {
                if !(*x).is_finite()
                    || !(*y).is_finite()
                    || !(*width).is_finite()
                    || !(*height).is_finite()
                    || !(*rx).is_finite()
                    || *width < 0.0
                    || *height < 0.0
                    || *rx < 0.0
                {
                    return Err(SkinPackError::SandboxViolation {
                        reason: format!("component `{slot}` rect has invalid geometry"),
                    });
                }
                if let Some(c) = fill {
                    validate_color(c, "vector.fill")?;
                }
                if let Some(c) = stroke {
                    validate_color(c, "vector.stroke")?;
                }
            }
            VectorPrimitive::Circle {
                cx,
                cy,
                r,
                fill,
                stroke,
            } => {
                if !(*cx).is_finite() || !(*cy).is_finite() || !(*r).is_finite() || *r <= 0.0 {
                    return Err(SkinPackError::SandboxViolation {
                        reason: format!("component `{slot}` circle has invalid geometry"),
                    });
                }
                if let Some(c) = fill {
                    validate_color(c, "vector.fill")?;
                }
                if let Some(c) = stroke {
                    validate_color(c, "vector.stroke")?;
                }
            }
            VectorPrimitive::Line {
                x1,
                y1,
                x2,
                y2,
                stroke,
                stroke_width,
            } => {
                if !(*x1).is_finite()
                    || !(*y1).is_finite()
                    || !(*x2).is_finite()
                    || !(*y2).is_finite()
                    || !(0.1..=16.0).contains(stroke_width)
                {
                    return Err(SkinPackError::SandboxViolation {
                        reason: format!("component `{slot}` line has invalid geometry"),
                    });
                }
                validate_color(stroke, "vector.stroke")?;
            }
        }
    }
    Ok(())
}

fn validate_earcon(event: EarconEvent, earcon: &ProceduralEarcon) -> Result<(), SkinPackError> {
    if !(80.0..=8000.0).contains(&earcon.frequency_hz) || !earcon.frequency_hz.is_finite() {
        return Err(SkinPackError::SandboxViolation {
            reason: format!("earcon {:?} frequency_hz must be 80..=8000", event),
        });
    }
    if let Some(sec) = earcon.secondary_frequency_hz
        && (!(80.0..=8000.0).contains(&sec) || !sec.is_finite())
    {
        return Err(SkinPackError::SandboxViolation {
            reason: format!(
                "earcon {:?} secondary_frequency_hz must be 80..=8000",
                event
            ),
        });
    }
    if !(10..=1500).contains(&earcon.duration_ms) {
        return Err(SkinPackError::SandboxViolation {
            reason: format!("earcon {:?} duration_ms must be 10..=1500", event),
        });
    }
    if !(0.0..=1.0).contains(&earcon.gain) || !earcon.gain.is_finite() {
        return Err(SkinPackError::SandboxViolation {
            reason: format!("earcon {:?} gain must be 0.0..=1.0", event),
        });
    }
    Ok(())
}

fn default_form_factor_rules() -> BTreeMap<SkinFormFactor, FormFactorLayoutRule> {
    let mut rules = BTreeMap::new();
    rules.insert(
        SkinFormFactor::Phone,
        FormFactorLayoutRule {
            columns: 1,
            min_target_px: 48,
            font_scale: 1.0,
            max_visible_cards: None,
        },
    );
    rules.insert(
        SkinFormFactor::WallPanel,
        FormFactorLayoutRule {
            columns: 2,
            min_target_px: 52,
            font_scale: 1.15,
            max_visible_cards: None,
        },
    );
    rules.insert(
        SkinFormFactor::Tv,
        FormFactorLayoutRule {
            columns: 3,
            min_target_px: 64,
            font_scale: 1.6,
            max_visible_cards: None,
        },
    );
    rules.insert(
        SkinFormFactor::Desktop,
        FormFactorLayoutRule {
            columns: 3,
            min_target_px: 36,
            font_scale: 1.0,
            max_visible_cards: None,
        },
    );
    rules.insert(
        SkinFormFactor::SpatialXr,
        FormFactorLayoutRule {
            columns: 2,
            min_target_px: 56,
            font_scale: 1.25,
            max_visible_cards: Some(6),
        },
    );
    rules.insert(
        SkinFormFactor::HudGlasses,
        FormFactorLayoutRule {
            columns: 1,
            min_target_px: 44,
            font_scale: 1.35,
            max_visible_cards: Some(3),
        },
    );
    rules
}

/// Returns the IP-clean built-in `Futuristic` Skin Pack (dark teal capsule/rail console).
#[must_use]
pub fn builtin_futuristic_skin() -> SkinPackManifest {
    let mut components = BTreeMap::new();
    components.insert(
        "rail-cap".to_owned(),
        VectorComponentTemplate {
            view_box: [0.0, 0.0, 48.0, 16.0],
            primitives: vec![VectorPrimitive::Rect {
                x: 0.0,
                y: 2.0,
                width: 48.0,
                height: 12.0,
                rx: 6.0,
                fill: Some("#50e3d2".to_owned()),
                stroke: None,
            }],
        },
    );
    let mut earcons = BTreeMap::new();
    earcons.insert(
        EarconEvent::WakeAck,
        ProceduralEarcon {
            waveform: EarconWaveform::Sine,
            frequency_hz: 660.0,
            secondary_frequency_hz: Some(880.0),
            duration_ms: 110,
            gain: 0.25,
        },
    );
    earcons.insert(
        EarconEvent::HandoffChime,
        ProceduralEarcon {
            waveform: EarconWaveform::Triangle,
            frequency_hz: 523.25,
            secondary_frequency_hz: Some(783.99),
            duration_ms: 140,
            gain: 0.22,
        },
    );
    SkinPackManifest {
        schema_version: SKIN_PACK_SCHEMA_VERSION,
        id: "futuristic".to_owned(),
        name: "Futuristic Teal Console".to_owned(),
        author: "Brainwires".to_owned(),
        version: "1.0.0".to_owned(),
        license: "Apache-2.0".to_owned(),
        description: "Original dark teal rail-and-capsule instrumentation skin".to_owned(),
        tokens: DesignTokens {
            bg_primary: "#07151c".to_owned(),
            bg_surface: "#0d2430".to_owned(),
            fg_primary: "#e6f7f5".to_owned(),
            fg_muted: "#7fa8a4".to_owned(),
            accent_primary: "#50e3d2".to_owned(),
            tone_warn: "#f5b841".to_owned(),
            tone_critical: "#ff5c6c".to_owned(),
            tone_ok: "#3be898".to_owned(),
            font_family: "'Space Grotesk', system-ui, sans-serif".to_owned(),
            radius_px: 14,
            spacing_unit_px: 8,
            motion_ms: 160,
        },
        components,
        earcons,
        voice_persona: Some(VoicePersonaSpec {
            voice_id: "kokoro_af_heart".to_owned(),
            speaking_rate: 1.05,
            pitch: 1.0,
            style: "crisp".to_owned(),
        }),
        form_factor_rules: default_form_factor_rules(),
        privileges: Vec::new(),
    }
}

/// Returns the IP-clean built-in `Industrial` Skin Pack (high-contrast amber/slate telemetry).
#[must_use]
pub fn builtin_industrial_skin() -> SkinPackManifest {
    let mut earcons = BTreeMap::new();
    earcons.insert(
        EarconEvent::ActionConfirm,
        ProceduralEarcon {
            waveform: EarconWaveform::Square,
            frequency_hz: 440.0,
            secondary_frequency_hz: None,
            duration_ms: 60,
            gain: 0.18,
        },
    );
    SkinPackManifest {
        schema_version: SKIN_PACK_SCHEMA_VERSION,
        id: "industrial".to_owned(),
        name: "Industrial Amber Grid".to_owned(),
        author: "Brainwires".to_owned(),
        version: "1.0.0".to_owned(),
        license: "Apache-2.0".to_owned(),
        description: "High-contrast amber and slate tactile instrumentation panel".to_owned(),
        tokens: DesignTokens {
            bg_primary: "#141619".to_owned(),
            bg_surface: "#1f2328".to_owned(),
            fg_primary: "#f2efe9".to_owned(),
            fg_muted: "#9aa1a8".to_owned(),
            accent_primary: "#f59e0b".to_owned(),
            tone_warn: "#fbbf24".to_owned(),
            tone_critical: "#ef4444".to_owned(),
            tone_ok: "#22c55e".to_owned(),
            font_family: "'IBM Plex Mono', ui-monospace, monospace".to_owned(),
            radius_px: 2,
            spacing_unit_px: 6,
            motion_ms: 80,
        },
        components: BTreeMap::new(),
        earcons,
        voice_persona: Some(VoicePersonaSpec {
            voice_id: "kokoro_am_adam".to_owned(),
            speaking_rate: 1.0,
            pitch: 0.95,
            style: "technical".to_owned(),
        }),
        form_factor_rules: default_form_factor_rules(),
        privileges: Vec::new(),
    }
}

/// Returns the IP-clean built-in `Minimal` Skin Pack (warm-neutral ambient display).
#[must_use]
pub fn builtin_minimal_skin() -> SkinPackManifest {
    let mut earcons = BTreeMap::new();
    earcons.insert(
        EarconEvent::WakeAck,
        ProceduralEarcon {
            waveform: EarconWaveform::Sine,
            frequency_hz: 528.0,
            secondary_frequency_hz: None,
            duration_ms: 90,
            gain: 0.15,
        },
    );
    SkinPackManifest {
        schema_version: SKIN_PACK_SCHEMA_VERSION,
        id: "minimal".to_owned(),
        name: "Minimal Warm Stone".to_owned(),
        author: "Brainwires".to_owned(),
        version: "1.0.0".to_owned(),
        license: "Apache-2.0".to_owned(),
        description: "Clean monochrome and warm-neutral typography for ambient rooms".to_owned(),
        tokens: DesignTokens {
            bg_primary: "#faf8f5".to_owned(),
            bg_surface: "#ffffff".to_owned(),
            fg_primary: "#1c1917".to_owned(),
            fg_muted: "#78716c".to_owned(),
            accent_primary: "#292524".to_owned(),
            tone_warn: "#d97706".to_owned(),
            tone_critical: "#dc2626".to_owned(),
            tone_ok: "#16a34a".to_owned(),
            font_family: "'Inter', system-ui, sans-serif".to_owned(),
            radius_px: 10,
            spacing_unit_px: 8,
            motion_ms: 180,
        },
        components: BTreeMap::new(),
        earcons,
        voice_persona: Some(VoicePersonaSpec {
            voice_id: "kokoro_af_bella".to_owned(),
            speaking_rate: 0.96,
            pitch: 1.0,
            style: "calm".to_owned(),
        }),
        form_factor_rules: default_form_factor_rules(),
        privileges: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use rand_core::OsRng;

    use super::*;

    #[test]
    fn builtins_pass_sandbox_and_emit_safe_css() {
        let reg = SkinPackRegistry::with_builtins();
        assert_eq!(
            reg.installed_ids(),
            vec!["futuristic", "industrial", "minimal"]
        );
        for id in reg.installed_ids() {
            let pack = reg.get(&id).expect("builtin");
            pack.validate_sandbox().expect("valid");
            let vars = pack.to_safe_css_variables().expect("css");
            assert!(vars.contains_key("--bw-accent"));
        }
    }

    #[test]
    fn signed_community_skin_pack_verifies_and_rejects_tampering() {
        let signing_key = SigningKey::random(&mut OsRng);
        let verifying_key = *signing_key.verifying_key();

        let mut custom = builtin_minimal_skin();
        custom.id = "nordic-fjord".to_owned();
        custom.name = "Nordic Fjord".to_owned();
        custom.author = "Community Designer".to_owned();
        custom.tokens.accent_primary = "#0ea5e9".to_owned();

        let signed = sign_skin_pack(custom, &signing_key, "pub-nordic-1").expect("sign");

        let mut reg = SkinPackRegistry::with_builtins();
        // Untrusted publisher is rejected before install.
        assert!(matches!(
            reg.verify_and_install(&signed),
            Err(SkinPackError::UntrustedPublisher(_))
        ));

        reg.register_publisher("pub-nordic-1", verifying_key);
        let installed = reg.verify_and_install(&signed).expect("verified install");
        assert_eq!(installed.id, "nordic-fjord");

        // Tampering with a single color token after signing invalidates the P-256 signature.
        let mut tampered = signed.clone();
        tampered.manifest.tokens.accent_primary = "#ff00ff".to_owned();
        assert!(matches!(
            reg.verify_and_install(&tampered),
            Err(SkinPackError::InvalidSignature { .. })
        ));
    }

    #[test]
    fn sandbox_rejects_privileges_script_injection_and_bad_touch_targets() {
        let mut bad_priv = builtin_futuristic_skin();
        bad_priv.privileges.push("network_fetch".to_owned());
        assert!(matches!(
            bad_priv.validate_sandbox(),
            Err(SkinPackError::SandboxViolation { .. })
        ));

        let mut bad_css = builtin_futuristic_skin();
        bad_css.tokens.bg_primary = "url(https://evil.example/track.png)".to_owned();
        assert!(matches!(
            bad_css.validate_sandbox(),
            Err(SkinPackError::SandboxViolation { .. })
        ));

        let mut bad_font = builtin_futuristic_skin();
        bad_font.tokens.font_family = "Inter; background: javascript:alert(1)".to_owned();
        assert!(matches!(
            bad_font.validate_sandbox(),
            Err(SkinPackError::SandboxViolation { .. })
        ));

        let mut bad_svg = builtin_futuristic_skin();
        bad_svg.components.insert(
            "evil".to_owned(),
            VectorComponentTemplate {
                view_box: [0.0, 0.0, 24.0, 24.0],
                primitives: vec![VectorPrimitive::Path {
                    d: "M0 0 <script>alert(1)</script>".to_owned(),
                    stroke: None,
                    fill: None,
                    stroke_width: 1.0,
                }],
            },
        );
        assert!(matches!(
            bad_svg.validate_sandbox(),
            Err(SkinPackError::SandboxViolation { .. })
        ));

        let mut bad_touch = builtin_futuristic_skin();
        bad_touch
            .form_factor_rules
            .get_mut(&SkinFormFactor::Phone)
            .unwrap()
            .min_target_px = 24;
        assert!(matches!(
            bad_touch.validate_sandbox(),
            Err(SkinPackError::SandboxViolation { .. })
        ));
    }
}
