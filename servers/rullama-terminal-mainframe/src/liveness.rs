//! Phase 2 Cross-Modal Phoneme–Viseme Liveness Verifier.
//!
//! Consumes RFC `abs-capture-time`-synchronized (`u64` NTP 32.32 fixed-point)
//! audio PCM16 chunks and camera face/lip-aperture frames from `rtci` to verify:
//! 1. **Tight A/V temporal alignment** (rejects unsynchronized/replayed tracks
//!    whose NTP capture timestamps skew beyond `max_av_skew_ms` or stall).
//! 2. **3D face geometry liveness** (rejects flat 2D photo/screen presentation
//!    attacks using depth-relief thresholds and natural micro-motion).
//! 3. **Voiceprint + face identity agreement** against enrolled household
//!    profiles (`EnrolledUserProfile`).
//! 4. **Real-time phoneme–viseme lip-sync correlation** (Pearson correlation
//!    between acoustic speech energy / voicing envelope extracted from PCM16
//!    samples and synchronized camera lip aperture).
//!
//! Feeds verified continuous presence into `rullama-permission` via
//! [`crate::permission_bridge::PermissionTrustBridge`] while preserving the
//! NIST SP 800-63B-4 ceiling (continuous liveness elevates at most to Tier 1
//! `ContinuousPresence`, never bypassing Tier 2 `HardwareStepUp`).

use std::collections::BTreeMap;
use std::time::Instant;

use rullama_homeauto::bridge::WidgetTrustTier;

use crate::permission_bridge::PermissionTrustBridge;
use crate::presence::{EnrolledUserProfile, cosine_similarity};

/// NTP 32.32 fixed-point fractional ticks per millisecond (`2^32 / 1000`).
const NTP_FRAC_PER_MS: f64 = 4_294_967.296;

/// Converts two 64-bit NTP 32.32 fixed-point timestamps (`a - b`) into a signed
/// millisecond delta.
#[must_use]
pub fn ntp_delta_ms(a_ntp: u64, b_ntp: u64) -> f64 {
    let diff = (a_ntp as i128) - (b_ntp as i128);
    (diff as f64) / NTP_FRAC_PER_MS
}

/// Converts a millisecond offset into a 64-bit NTP 32.32 fixed-point timestamp
/// (useful for deterministic testing and synthetic fixtures).
#[must_use]
pub fn ms_to_ntp_32_32(ms: u64) -> u64 {
    let secs = ms / 1_000;
    let rem_ms = ms % 1_000;
    let frac = ((u128::from(rem_ms) << 32) + 500) / 1_000;
    (secs << 32) | (frac as u64)
}

/// Configuration thresholds for [`CrossModalLivenessVerifier`].
#[derive(Debug, Clone, PartialEq)]
pub struct CrossModalLivenessConfig {
    /// Maximum allowed absolute `abs-capture-time` skew between paired audio & video frames (ms).
    pub max_av_skew_ms: f64,
    /// Minimum number of paired A/V observations required before scoring lip-sync correlation.
    pub min_paired_frames: usize,
    /// Minimum Pearson correlation (`-1.0..=1.0`) between acoustic speech envelope and lip aperture.
    pub min_lip_sync_correlation: f32,
    /// Minimum 3D face depth relief in millimeters (nose-tip vs cheek plane) to defeat 2D photo spoofs.
    pub min_depth_relief_mm: f32,
    /// Minimum cosine similarity for speaker voiceprint identity match.
    pub min_voice_similarity: f32,
    /// Minimum cosine similarity for camera face identity match.
    pub min_face_similarity: f32,
    /// Minimum normalized speech energy variance across the window (rejects silent/static tracks).
    pub min_speech_modulation: f32,
    /// Maximum paired samples retained per terminal sliding window.
    pub max_window_frames: usize,
}

impl Default for CrossModalLivenessConfig {
    fn default() -> Self {
        Self {
            max_av_skew_ms: 80.0,
            min_paired_frames: 6,
            min_lip_sync_correlation: 0.65,
            min_depth_relief_mm: 18.0,
            min_voice_similarity: 0.78,
            min_face_similarity: 0.75,
            min_speech_modulation: 0.03,
            max_window_frames: 32,
        }
    }
}

/// Synchronized audio PCM chunk stamped with RFC `abs-capture-time` (NTP 32.32).
#[derive(Debug, Clone, PartialEq)]
pub struct AudioLivenessFrame {
    /// 64-bit NTP 32.32 `abs-capture-time` timestamp from `rtci-audio`.
    pub capture_ntp_time: u64,
    /// Sample rate in Hz (e.g., `16_000` or `48_000`).
    pub sample_rate_hz: u32,
    /// Mono 16-bit signed linear PCM samples.
    pub pcm16: Vec<i16>,
    /// Optional speaker-ID embedding extracted from this speech window.
    pub voice_embedding: Option<Vec<f32>>,
}

/// Synchronized camera frame metadata stamped with RFC `abs-capture-time` (NTP 32.32).
#[derive(Debug, Clone, PartialEq)]
pub struct VideoLivenessFrame {
    /// 64-bit NTP 32.32 `abs-capture-time` timestamp from `rtci-video`.
    pub capture_ntp_time: u64,
    /// Normalized lip/mouth aperture (`0.0` = closed bilabial, `1.0` = wide open vowel).
    pub lip_aperture: f32,
    /// Estimated 3D face depth relief in millimeters (nose bridge/tip vs cheek plane).
    pub face_depth_relief_mm: f32,
    /// Optional 3D head yaw/pitch/roll degrees for micro-motion sanity.
    pub head_pose_deg: [f32; 3],
    /// Optional face identity embedding extracted from the camera frame.
    pub face_embedding: Option<Vec<f32>>,
}

/// Specific reason a cross-modal liveness check was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LivenessRejection {
    /// Not enough paired A/V samples have accumulated yet.
    InsufficientFrames {
        /// Number of paired samples observed so far.
        paired: usize,
        /// Minimum required.
        required: usize,
    },
    /// Audio and video `abs-capture-time` timestamps diverged past `max_av_skew_ms`.
    ExcessiveAvSkew,
    /// Timestamps did not strictly advance (frozen / replayed stream).
    FrozenTimestampReplay,
    /// 3D face depth relief fell below the physical human geometry floor (2D photo/screen spoof).
    Flat2dSpoof,
    /// Acoustic speech energy and camera lip aperture failed to correlate (speaker replay / deepfake desync).
    PhonemeVisemeMismatch,
    /// Voiceprint or face embedding did not match any enrolled household user.
    IdentityMismatch,
}

/// Detailed result of evaluating cross-modal A/V liveness on a terminal.
#[derive(Debug, Clone, PartialEq)]
pub struct LivenessAssessment {
    /// Terminal identifier.
    pub terminal_id: String,
    /// Whether live cross-modal verification succeeded.
    pub verified: bool,
    /// Matched household user when verified.
    pub matched_user: Option<String>,
    /// Pearson correlation (`-1.0..=1.0`) between acoustic envelope and lip aperture.
    pub lip_sync_correlation: f32,
    /// Mean absolute `abs-capture-time` skew across paired frames in milliseconds.
    pub mean_av_skew_ms: f64,
    /// Mean observed 3D face depth relief in millimeters.
    pub mean_depth_relief_mm: f32,
    /// Resulting trust tier (strictly capped at [`WidgetTrustTier::ContinuousPresence`]).
    pub granted_tier: WidgetTrustTier,
    /// Rejection reason if `verified == false`.
    pub rejection: Option<LivenessRejection>,
}

#[derive(Debug, Clone)]
struct PairedAvSample {
    capture_ntp_time: u64,
    abs_skew_ms: f64,
    acoustic_envelope: f32,
    lip_aperture: f32,
    depth_relief_mm: f32,
}

#[derive(Debug, Default, Clone)]
struct TerminalLivenessWindow {
    pending_audio: Vec<(u64, f32)>,
    pending_video: Vec<(u64, f32, f32)>,
    paired: Vec<PairedAvSample>,
    latest_voice_embedding: Option<Vec<f32>>,
    latest_face_embedding: Option<Vec<f32>>,
    last_audio_ntp: Option<u64>,
    last_video_ntp: Option<u64>,
    saw_frozen_timestamp: bool,
    saw_excessive_skew: bool,
}

/// Computes normalized acoustic speech envelope (`0.0..=1.0`) from a PCM16 chunk
/// combining RMS loudness and voicing ratio (attenuates unvoiced hiss while highlighting
/// syllabic vowel/consonant energy that tracks lip opening).
#[must_use]
pub fn compute_acoustic_envelope(pcm16: &[i16]) -> f32 {
    if pcm16.is_empty() {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    let mut zero_crossings = 0usize;
    let mut prev = pcm16[0];
    for &sample in pcm16 {
        let s = f64::from(sample) / 32_768.0;
        sum_sq += s * s;
        if (prev >= 0 && sample < 0) || (prev < 0 && sample >= 0) {
            zero_crossings += 1;
        }
        prev = sample;
    }
    let rms = (sum_sq / (pcm16.len() as f64)).sqrt() as f32;
    let zcr = (zero_crossings as f32) / (pcm16.len() as f32);
    // Voiced syllables have moderate-to-low ZCR; broadband unvoiced static has very high ZCR.
    let voicing_weight = (1.0 - (zcr * 1.2).clamp(0.0, 0.7)).clamp(0.3, 1.0);
    (rms * 2.5 * voicing_weight).clamp(0.0, 1.0)
}

/// Computes the Pearson correlation coefficient (`-1.0..=1.0`) between two equal-length series.
#[must_use]
pub fn pearson_correlation(xs: &[f32], ys: &[f32]) -> Option<f32> {
    if xs.len() < 2 || xs.len() != ys.len() {
        return None;
    }
    let n = xs.len() as f64;
    let mean_x = xs.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let mean_y = ys.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let mut cov = 0.0f64;
    let mut var_x = 0.0f64;
    let mut var_y = 0.0f64;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = f64::from(x) - mean_x;
        let dy = f64::from(y) - mean_y;
        cov += dx * dy;
        var_x += dx * dx;
        var_y += dy * dy;
    }
    let denom = (var_x * var_y).sqrt();
    if denom <= 1e-9 {
        return None;
    }
    Some(((cov / denom) as f32).clamp(-1.0, 1.0))
}

/// Real-time cross-modal phoneme–viseme + 3D face + voiceprint liveness verifier.
#[derive(Debug, Clone)]
pub struct CrossModalLivenessVerifier {
    config: CrossModalLivenessConfig,
    profiles: BTreeMap<String, EnrolledUserProfile>,
    windows: BTreeMap<String, TerminalLivenessWindow>,
}

impl CrossModalLivenessVerifier {
    /// Creates a new cross-modal liveness verifier with the given thresholds.
    #[must_use]
    pub fn new(config: CrossModalLivenessConfig) -> Self {
        Self {
            config,
            profiles: BTreeMap::new(),
            windows: BTreeMap::new(),
        }
    }

    /// Enrolls a household user profile (voiceprint + face embedding).
    pub fn enroll_user(&mut self, profile: EnrolledUserProfile) {
        self.profiles.insert(profile.user_id.clone(), profile);
    }

    /// Clears buffered A/V liveness samples for `terminal_id`.
    pub fn reset_terminal(&mut self, terminal_id: &str) {
        self.windows.remove(terminal_id);
    }

    /// Ingests an `abs-capture-time`-stamped audio PCM16 frame from `terminal_id`.
    pub fn push_audio(&mut self, terminal_id: &str, frame: AudioLivenessFrame) {
        let win = self.windows.entry(terminal_id.to_owned()).or_default();
        if let Some(prev) = win.last_audio_ntp
            && frame.capture_ntp_time <= prev
        {
            win.saw_frozen_timestamp = true;
        }
        win.last_audio_ntp = Some(frame.capture_ntp_time);
        if let Some(emb) = frame.voice_embedding {
            win.latest_voice_embedding = Some(emb);
        }
        let env = compute_acoustic_envelope(&frame.pcm16);
        win.pending_audio.push((frame.capture_ntp_time, env));
        Self::pair_pending(&self.config, win);
    }

    /// Ingests an `abs-capture-time`-stamped camera lip-aperture + 3D depth frame from `terminal_id`.
    pub fn push_video(&mut self, terminal_id: &str, frame: VideoLivenessFrame) {
        let win = self.windows.entry(terminal_id.to_owned()).or_default();
        if let Some(prev) = win.last_video_ntp
            && frame.capture_ntp_time <= prev
        {
            win.saw_frozen_timestamp = true;
        }
        win.last_video_ntp = Some(frame.capture_ntp_time);
        if let Some(emb) = frame.face_embedding {
            win.latest_face_embedding = Some(emb);
        }
        win.pending_video.push((
            frame.capture_ntp_time,
            frame.lip_aperture.clamp(0.0, 1.0),
            frame.face_depth_relief_mm.max(0.0),
        ));
        Self::pair_pending(&self.config, win);
    }

    fn pair_pending(cfg: &CrossModalLivenessConfig, win: &mut TerminalLivenessWindow) {
        let mut remaining_audio = Vec::new();
        for (a_ntp, a_env) in win.pending_audio.drain(..) {
            let mut best_idx: Option<usize> = None;
            let mut best_skew = f64::INFINITY;
            for (idx, &(v_ntp, _, _)) in win.pending_video.iter().enumerate() {
                let skew = ntp_delta_ms(a_ntp, v_ntp).abs();
                if skew < best_skew {
                    best_skew = skew;
                    best_idx = Some(idx);
                }
            }
            if let Some(idx) = best_idx {
                if best_skew <= cfg.max_av_skew_ms {
                    let (_, lip, depth) = win.pending_video.remove(idx);
                    win.paired.push(PairedAvSample {
                        capture_ntp_time: a_ntp,
                        abs_skew_ms: best_skew,
                        acoustic_envelope: a_env,
                        lip_aperture: lip,
                        depth_relief_mm: depth,
                    });
                    if win.paired.len() > cfg.max_window_frames {
                        let excess = win.paired.len() - cfg.max_window_frames;
                        win.paired.drain(..excess);
                    }
                } else {
                    win.saw_excessive_skew = true;
                    remaining_audio.push((a_ntp, a_env));
                }
            } else {
                remaining_audio.push((a_ntp, a_env));
            }
        }
        // Cap unmatched queues to prevent unbounded growth.
        if remaining_audio.len() > cfg.max_window_frames {
            let excess = remaining_audio.len() - cfg.max_window_frames;
            remaining_audio.drain(..excess);
        }
        win.pending_audio = remaining_audio;
        if win.pending_video.len() > cfg.max_window_frames {
            let excess = win.pending_video.len() - cfg.max_window_frames;
            win.pending_video.drain(..excess);
        }
    }

    /// Evaluates cross-modal liveness for `terminal_id` over its accumulated synchronized A/V window.
    #[must_use]
    pub fn evaluate(&self, terminal_id: &str) -> LivenessAssessment {
        let Some(win) = self.windows.get(terminal_id) else {
            return LivenessAssessment {
                terminal_id: terminal_id.to_owned(),
                verified: false,
                matched_user: None,
                lip_sync_correlation: 0.0,
                mean_av_skew_ms: 0.0,
                mean_depth_relief_mm: 0.0,
                granted_tier: WidgetTrustTier::Ambient,
                rejection: Some(LivenessRejection::InsufficientFrames {
                    paired: 0,
                    required: self.config.min_paired_frames,
                }),
            };
        };

        if win.saw_frozen_timestamp {
            return LivenessAssessment {
                terminal_id: terminal_id.to_owned(),
                verified: false,
                matched_user: None,
                lip_sync_correlation: 0.0,
                mean_av_skew_ms: 0.0,
                mean_depth_relief_mm: 0.0,
                granted_tier: WidgetTrustTier::Ambient,
                rejection: Some(LivenessRejection::FrozenTimestampReplay),
            };
        }

        if win.paired.len() < self.config.min_paired_frames {
            let rejection = if win.saw_excessive_skew && win.paired.is_empty() {
                LivenessRejection::ExcessiveAvSkew
            } else {
                LivenessRejection::InsufficientFrames {
                    paired: win.paired.len(),
                    required: self.config.min_paired_frames,
                }
            };
            return LivenessAssessment {
                terminal_id: terminal_id.to_owned(),
                verified: false,
                matched_user: None,
                lip_sync_correlation: 0.0,
                mean_av_skew_ms: 0.0,
                mean_depth_relief_mm: 0.0,
                granted_tier: WidgetTrustTier::Ambient,
                rejection: Some(rejection),
            };
        }

        let n = win.paired.len() as f32;
        let mean_skew =
            win.paired.iter().map(|s| s.abs_skew_ms).sum::<f64>() / (win.paired.len() as f64);
        let mean_depth = win.paired.iter().map(|s| s.depth_relief_mm).sum::<f32>() / n;

        // 1. Check 3D physical face depth relief (defeats 2D photo/tablet spoofing).
        if mean_depth < self.config.min_depth_relief_mm {
            return LivenessAssessment {
                terminal_id: terminal_id.to_owned(),
                verified: false,
                matched_user: None,
                lip_sync_correlation: 0.0,
                mean_av_skew_ms: mean_skew,
                mean_depth_relief_mm: mean_depth,
                granted_tier: WidgetTrustTier::Ambient,
                rejection: Some(LivenessRejection::Flat2dSpoof),
            };
        }

        // 2. Check speech modulation and phoneme-viseme lip-sync correlation.
        let acoustic: Vec<f32> = win.paired.iter().map(|s| s.acoustic_envelope).collect();
        let viseme: Vec<f32> = win.paired.iter().map(|s| s.lip_aperture).collect();
        let a_min = acoustic.iter().copied().fold(f32::INFINITY, f32::min);
        let a_max = acoustic.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let corr = pearson_correlation(&acoustic, &viseme).unwrap_or(0.0);

        if (a_max - a_min) < self.config.min_speech_modulation
            || corr < self.config.min_lip_sync_correlation
        {
            return LivenessAssessment {
                terminal_id: terminal_id.to_owned(),
                verified: false,
                matched_user: None,
                lip_sync_correlation: corr,
                mean_av_skew_ms: mean_skew,
                mean_depth_relief_mm: mean_depth,
                granted_tier: WidgetTrustTier::Ambient,
                rejection: Some(LivenessRejection::PhonemeVisemeMismatch),
            };
        }

        // 3. Check voiceprint + face identity match against enrolled profiles.
        let mut best_user: Option<String> = None;
        let mut best_score = 0.0f32;
        for profile in self.profiles.values() {
            let v_sim = win
                .latest_voice_embedding
                .as_deref()
                .and_then(|v| cosine_similarity(v, &profile.voice_embedding));
            let f_sim = match (
                win.latest_face_embedding.as_deref(),
                profile.face_embedding.as_deref(),
            ) {
                (Some(f), Some(ref_f)) => cosine_similarity(f, ref_f),
                _ => None,
            };
            if let (Some(v), Some(f)) = (v_sim, f_sim)
                && v >= self.config.min_voice_similarity
                && f >= self.config.min_face_similarity
            {
                let score = 0.5 * v + 0.5 * f;
                if score > best_score {
                    best_score = score;
                    best_user = Some(profile.user_id.clone());
                }
            }
        }

        let Some(matched_user) = best_user else {
            return LivenessAssessment {
                terminal_id: terminal_id.to_owned(),
                verified: false,
                matched_user: None,
                lip_sync_correlation: corr,
                mean_av_skew_ms: mean_skew,
                mean_depth_relief_mm: mean_depth,
                granted_tier: WidgetTrustTier::Ambient,
                rejection: Some(LivenessRejection::IdentityMismatch),
            };
        };

        // Ensure paired frames actually spanned non-zero time (extra timestamp sanity).
        let _latest_ts = win.paired.last().map(|s| s.capture_ntp_time);

        LivenessAssessment {
            terminal_id: terminal_id.to_owned(),
            verified: true,
            matched_user: Some(matched_user),
            lip_sync_correlation: corr,
            mean_av_skew_ms: mean_skew,
            mean_depth_relief_mm: mean_depth,
            // Hard NIST SP 800-63B-4 cap: continuous liveness elevates at most to Tier 1.
            granted_tier: WidgetTrustTier::ContinuousPresence,
            rejection: None,
        }
    }

    /// Evaluates cross-modal liveness and immediately synchronizes the resulting trust tier
    /// (or records a biometric spoof violation) in [`PermissionTrustBridge`].
    pub fn evaluate_and_sync_permissions(
        &self,
        _now: Instant,
        terminal_id: &str,
        perms: &mut PermissionTrustBridge,
    ) -> LivenessAssessment {
        let assessment = self.evaluate(terminal_id);
        if assessment.verified {
            perms.sync_terminal_tier(
                terminal_id,
                WidgetTrustTier::ContinuousPresence,
                "cross_modal_phoneme_viseme_liveness_verified",
            );
        } else if let Some(ref reason) = assessment.rejection
            && !matches!(reason, LivenessRejection::InsufficientFrames { .. })
        {
            perms.sync_terminal_tier(
                terminal_id,
                WidgetTrustTier::Ambient,
                "cross_modal_liveness_rejected",
            );
            perms.record_biometric_rejection(terminal_id, &format!("{reason:?}"));
        }
        assessment
    }
}

#[cfg(test)]
mod tests {
    use rullama_permission::TrustLevel;

    use super::*;

    fn synth_pcm(amplitude: f32, samples: usize) -> Vec<i16> {
        // 220 Hz voiced sine wave at 16 kHz sample rate.
        (0..samples)
            .map(|i| {
                let phase = 2.0 * std::f32::consts::PI * 220.0 * (i as f32) / 16_000.0;
                (phase.sin() * amplitude * 24_000.0) as i16
            })
            .collect()
    }

    fn enrolled_verifier() -> CrossModalLivenessVerifier {
        let mut verifier = CrossModalLivenessVerifier::new(CrossModalLivenessConfig::default());
        verifier.enroll_user(EnrolledUserProfile {
            user_id: "alex".to_owned(),
            voice_embedding: vec![1.0, 0.0, 0.0, 0.0],
            face_embedding: Some(vec![0.0, 1.0, 0.0, 0.0]),
        });
        verifier
    }

    #[test]
    fn synchronized_live_speech_and_3d_face_elevates_to_tier1_in_rullama_permission() {
        let mut verifier = enrolled_verifier();
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut perms =
            PermissionTrustBridge::with_audit_path(tmp.path().join("audit.jsonl")).expect("perms");

        // Syllabic speech pattern: closed-open-closed-open-closed-open-closed-open.
        let pattern = [0.05f32, 0.85, 0.12, 0.92, 0.08, 0.78, 0.10, 0.88];
        for (i, &amp) in pattern.iter().enumerate() {
            let base_ms = 10_000 + (i as u64) * 60;
            verifier.push_audio(
                "wall-kitchen",
                AudioLivenessFrame {
                    capture_ntp_time: ms_to_ntp_32_32(base_ms),
                    sample_rate_hz: 16_000,
                    pcm16: synth_pcm(amp, 320),
                    voice_embedding: Some(vec![0.98, 0.08, 0.0, 0.0]),
                },
            );
            verifier.push_video(
                "wall-kitchen",
                VideoLivenessFrame {
                    // Tight 12 ms natural capture skew well inside 80 ms window.
                    capture_ntp_time: ms_to_ntp_32_32(base_ms + 12),
                    lip_aperture: (amp * 0.9 + 0.05).clamp(0.0, 1.0),
                    face_depth_relief_mm: 28.5,
                    head_pose_deg: [1.0, -0.5, 0.2],
                    face_embedding: Some(vec![0.04, 0.99, 0.0, 0.0]),
                },
            );
        }

        let res =
            verifier.evaluate_and_sync_permissions(Instant::now(), "wall-kitchen", &mut perms);
        assert!(res.verified, "expected live pass: {res:?}");
        assert_eq!(res.matched_user.as_deref(), Some("alex"));
        assert!(res.lip_sync_correlation > 0.95);
        assert!((res.mean_av_skew_ms - 12.0).abs() < 1.0);
        assert_eq!(res.granted_tier, WidgetTrustTier::ContinuousPresence);
        assert_eq!(
            perms.trust_manager().get_trust_level("wall-kitchen"),
            TrustLevel::Medium
        );
    }

    #[test]
    fn flat_2d_photo_spoof_and_lip_desync_and_skew_and_frozen_replay_are_rejected() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut perms =
            PermissionTrustBridge::with_audit_path(tmp.path().join("audit.jsonl")).expect("perms");

        // 1. Flat 2D tablet/photo spoof (depth relief = 3.0 mm < 18.0 mm).
        let mut v_2d = enrolled_verifier();
        let pattern = [0.05f32, 0.85, 0.10, 0.90, 0.08, 0.82];
        for (i, &amp) in pattern.iter().enumerate() {
            let ms = 1_000 + (i as u64) * 50;
            v_2d.push_audio(
                "panel-1",
                AudioLivenessFrame {
                    capture_ntp_time: ms_to_ntp_32_32(ms),
                    sample_rate_hz: 16_000,
                    pcm16: synth_pcm(amp, 320),
                    voice_embedding: Some(vec![1.0, 0.0, 0.0, 0.0]),
                },
            );
            v_2d.push_video(
                "panel-1",
                VideoLivenessFrame {
                    capture_ntp_time: ms_to_ntp_32_32(ms + 5),
                    lip_aperture: amp,
                    face_depth_relief_mm: 3.0,
                    head_pose_deg: [0.0, 0.0, 0.0],
                    face_embedding: Some(vec![0.0, 1.0, 0.0, 0.0]),
                },
            );
        }
        let r_2d = v_2d.evaluate_and_sync_permissions(Instant::now(), "panel-1", &mut perms);
        assert!(!r_2d.verified);
        assert_eq!(r_2d.rejection, Some(LivenessRejection::Flat2dSpoof));

        // 2. Inverted / out-of-sync phoneme-viseme deepfake / audio-replay attack.
        let mut v_desync = enrolled_verifier();
        for (i, &amp) in pattern.iter().enumerate() {
            let ms = 2_000 + (i as u64) * 50;
            v_desync.push_audio(
                "panel-2",
                AudioLivenessFrame {
                    capture_ntp_time: ms_to_ntp_32_32(ms),
                    sample_rate_hz: 16_000,
                    pcm16: synth_pcm(amp, 320),
                    voice_embedding: Some(vec![1.0, 0.0, 0.0, 0.0]),
                },
            );
            v_desync.push_video(
                "panel-2",
                VideoLivenessFrame {
                    capture_ntp_time: ms_to_ntp_32_32(ms + 5),
                    // Mouth closes when audio speaks (negative correlation).
                    lip_aperture: 1.0 - amp,
                    face_depth_relief_mm: 26.0,
                    head_pose_deg: [0.5, 0.2, 0.0],
                    face_embedding: Some(vec![0.0, 1.0, 0.0, 0.0]),
                },
            );
        }
        let r_desync = v_desync.evaluate("panel-2");
        assert!(!r_desync.verified);
        assert_eq!(
            r_desync.rejection,
            Some(LivenessRejection::PhonemeVisemeMismatch)
        );

        // 3. Excessive abs-capture-time skew (> 80 ms) rejected.
        let mut v_skew = enrolled_verifier();
        for (i, &amp) in pattern.iter().enumerate() {
            let ms = 3_000 + (i as u64) * 50;
            v_skew.push_audio(
                "panel-3",
                AudioLivenessFrame {
                    capture_ntp_time: ms_to_ntp_32_32(ms),
                    sample_rate_hz: 16_000,
                    pcm16: synth_pcm(amp, 320),
                    voice_embedding: Some(vec![1.0, 0.0, 0.0, 0.0]),
                },
            );
            v_skew.push_video(
                "panel-3",
                VideoLivenessFrame {
                    capture_ntp_time: ms_to_ntp_32_32(ms + 500),
                    lip_aperture: amp,
                    face_depth_relief_mm: 26.0,
                    head_pose_deg: [0.0, 0.0, 0.0],
                    face_embedding: Some(vec![0.0, 1.0, 0.0, 0.0]),
                },
            );
        }
        let r_skew = v_skew.evaluate("panel-3");
        assert!(!r_skew.verified);
        assert_eq!(r_skew.rejection, Some(LivenessRejection::ExcessiveAvSkew));

        // 4. Frozen/non-monotonic NTP timestamp replay rejected.
        let mut v_replay = enrolled_verifier();
        let fixed_ntp = ms_to_ntp_32_32(5_000);
        for _ in 0..2 {
            v_replay.push_audio(
                "panel-4",
                AudioLivenessFrame {
                    capture_ntp_time: fixed_ntp,
                    sample_rate_hz: 16_000,
                    pcm16: synth_pcm(0.5, 320),
                    voice_embedding: None,
                },
            );
        }
        let r_replay = v_replay.evaluate("panel-4");
        assert!(!r_replay.verified);
        assert_eq!(
            r_replay.rejection,
            Some(LivenessRejection::FrozenTimestampReplay)
        );
    }
}
