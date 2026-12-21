//! Phase 1 continuous presence trust engine (speaker-ID embedding + optional
//! camera face-presence fusion with deterministic idle/departure decay).
//!
//! Enforces NIST SP 800-63B-4 separation: continuous biometric presence can
//! elevate a terminal from [`rullama_homeauto::bridge::WidgetTrustTier::Ambient`] (Tier 0) to
//! [`rullama_homeauto::bridge::WidgetTrustTier::ContinuousPresence`] (Tier 1), and can **never** bypass
//! [`rullama_homeauto::bridge::WidgetTrustTier::HardwareStepUp`] (Tier 2).

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use rullama_homeauto::bridge::WidgetTrustTier;

/// Configuration for [`PresenceAuthenticator`].
#[derive(Debug, Clone, PartialEq)]
pub struct PresenceConfig {
    /// Minimum cosine similarity (`-1.0..=1.0`) for speaker voiceprint match.
    pub voice_similarity_threshold: f32,
    /// Minimum cosine similarity (`-1.0..=1.0`) for optional camera face-presence match.
    pub face_similarity_threshold: f32,
    /// Minimum fused presence confidence (`0.0..=1.0`) required to elevate to Tier 1.
    pub min_fused_confidence: f32,
    /// Inactivity window after which Tier 1 decays back to Tier 0 (`Ambient`).
    pub idle_decay_timeout: Duration,
}

impl Default for PresenceConfig {
    fn default() -> Self {
        Self {
            voice_similarity_threshold: 0.78,
            face_similarity_threshold: 0.75,
            min_fused_confidence: 0.75,
            idle_decay_timeout: Duration::from_secs(120),
        }
    }
}

/// Enrolled reference embeddings for a household user.
#[derive(Debug, Clone, PartialEq)]
pub struct EnrolledUserProfile {
    /// Stable user identifier (e.g., `"alex"`).
    pub user_id: String,
    /// Reference speaker-ID embedding (e.g., ECAPA-TDNN / x-vector).
    pub voice_embedding: Vec<f32>,
    /// Optional reference face-presence embedding.
    pub face_embedding: Option<Vec<f32>>,
}

/// Live presence signal observed from a connected terminal.
#[derive(Debug, Clone, PartialEq)]
pub struct PresenceObservation {
    /// Terminal identifier reporting the observation.
    pub terminal_id: String,
    /// Optional speaker-ID embedding extracted from the latest utterance.
    pub voice_embedding: Option<Vec<f32>>,
    /// Optional face embedding extracted from the terminal's camera.
    pub face_embedding: Option<Vec<f32>>,
    /// Whether the terminal is an unlocked personal device (e.g., phone with active Face ID session).
    pub device_unlocked_locally: bool,
}

/// Outcome of evaluating a [`PresenceObservation`].
#[derive(Debug, Clone, PartialEq)]
pub struct PresenceEvaluation {
    /// Terminal identifier.
    pub terminal_id: String,
    /// Matched user identifier, if confidence met policy threshold.
    pub matched_user: Option<String>,
    /// Fused presence confidence (`0.0..=1.0`).
    pub confidence: f32,
    /// Resulting effective trust tier (capped at [`WidgetTrustTier::ContinuousPresence`]).
    pub effective_tier: WidgetTrustTier,
    /// `true` if a voice/face observation failed to match any enrolled profile (potential spoof/guest).
    pub rejected_biometric: bool,
}

/// Transition emitted when a terminal decays back to Tier 0 on idle or departure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PresenceDecay {
    /// Terminal that decayed.
    pub terminal_id: String,
    /// Reason (`"idle_decay"` or `"room_departure"`).
    pub reason: String,
}

#[derive(Debug, Clone)]
struct TerminalPresenceState {
    tier: WidgetTrustTier,
    matched_user: Option<String>,
    last_verified_at: Instant,
    last_confidence: f32,
}

/// Continuous presence trust evaluator for connected thin terminals.
#[derive(Debug, Clone)]
pub struct PresenceAuthenticator {
    config: PresenceConfig,
    profiles: BTreeMap<String, EnrolledUserProfile>,
    terminals: BTreeMap<String, TerminalPresenceState>,
}

impl PresenceAuthenticator {
    /// Creates a new authenticator with the supplied thresholds and decay window.
    #[must_use]
    pub fn new(config: PresenceConfig) -> Self {
        Self {
            config,
            profiles: BTreeMap::new(),
            terminals: BTreeMap::new(),
        }
    }

    /// Enrolls or replaces a user's reference voiceprint and optional face embedding.
    pub fn enroll_user(&mut self, profile: EnrolledUserProfile) {
        self.profiles.insert(profile.user_id.clone(), profile);
    }

    /// Registers a terminal starting at [`WidgetTrustTier::Ambient`].
    pub fn register_terminal(&mut self, now: Instant, terminal_id: impl Into<String>) {
        self.terminals.insert(
            terminal_id.into(),
            TerminalPresenceState {
                tier: WidgetTrustTier::Ambient,
                matched_user: None,
                last_verified_at: now,
                last_confidence: 0.0,
            },
        );
    }

    /// Explicitly marks that the user left the room, immediately decaying the terminal to Tier 0.
    pub fn mark_departure(&mut self, terminal_id: &str) -> Option<PresenceDecay> {
        let st = self.terminals.get_mut(terminal_id)?;
        if st.tier > WidgetTrustTier::Ambient {
            st.tier = WidgetTrustTier::Ambient;
            st.matched_user = None;
            st.last_confidence = 0.0;
            Some(PresenceDecay {
                terminal_id: terminal_id.to_owned(),
                reason: "room_departure".to_owned(),
            })
        } else {
            None
        }
    }

    /// Evaluates a live voice/face/unlock signal at `now` and updates the terminal's trust tier.
    ///
    /// Never elevates beyond [`WidgetTrustTier::ContinuousPresence`].
    pub fn observe(&mut self, now: Instant, obs: &PresenceObservation) -> PresenceEvaluation {
        let mut best_user: Option<String> = None;
        let mut best_score = 0.0f32;
        let had_biometric = obs.voice_embedding.is_some() || obs.face_embedding.is_some();

        for profile in self.profiles.values() {
            let voice_sim = obs
                .voice_embedding
                .as_deref()
                .and_then(|v| cosine_similarity(v, &profile.voice_embedding));
            let face_sim = match (
                obs.face_embedding.as_deref(),
                profile.face_embedding.as_deref(),
            ) {
                (Some(f), Some(ref_f)) => cosine_similarity(f, ref_f),
                _ => None,
            };

            let score = match (voice_sim, face_sim) {
                (Some(v), Some(f))
                    if v >= self.config.voice_similarity_threshold
                        && f >= self.config.face_similarity_threshold =>
                {
                    0.55 * v + 0.45 * f
                }
                (Some(v), None) if v >= self.config.voice_similarity_threshold => v,
                (None, Some(f)) if f >= self.config.face_similarity_threshold => f,
                _ => 0.0,
            };

            if score > best_score {
                best_score = score;
                best_user = Some(profile.user_id.clone());
            }
        }

        // Unlocked personal phone counts as Tier 1 baseline when no biometric conflict occurred.
        if best_user.is_none() && !had_biometric && obs.device_unlocked_locally {
            best_score = self.config.min_fused_confidence;
            best_user = Some("local_device_owner".to_owned());
        }

        let elevated = best_score >= self.config.min_fused_confidence && best_user.is_some();
        let rejected_biometric = had_biometric && !elevated;

        let entry = self
            .terminals
            .entry(obs.terminal_id.clone())
            .or_insert_with(|| TerminalPresenceState {
                tier: WidgetTrustTier::Ambient,
                matched_user: None,
                last_verified_at: now,
                last_confidence: 0.0,
            });

        if elevated {
            // Hard NIST SP 800-63B-4 ceiling: continuous presence NEVER grants Tier 2.
            entry.tier = WidgetTrustTier::ContinuousPresence;
            entry.matched_user = best_user.clone();
            entry.last_verified_at = now;
            entry.last_confidence = best_score.min(1.0);
        } else if rejected_biometric {
            // Explicit biometric mismatch drops session back to Ambient immediately.
            entry.tier = WidgetTrustTier::Ambient;
            entry.matched_user = None;
            entry.last_confidence = 0.0;
        }

        let matched_user_snapshot = entry.matched_user.clone();
        let effective_tier = self.effective_tier(now, &obs.terminal_id);
        PresenceEvaluation {
            terminal_id: obs.terminal_id.clone(),
            matched_user: if effective_tier >= WidgetTrustTier::ContinuousPresence {
                matched_user_snapshot
            } else {
                None
            },
            confidence: best_score.clamp(0.0, 1.0),
            effective_tier,
            rejected_biometric,
        }
    }

    /// Returns the effective trust tier for `terminal_id` at `now` (accounting for idle decay).
    #[must_use]
    pub fn effective_tier(&self, now: Instant, terminal_id: &str) -> WidgetTrustTier {
        let Some(st) = self.terminals.get(terminal_id) else {
            return WidgetTrustTier::Ambient;
        };
        if st.tier == WidgetTrustTier::ContinuousPresence
            && now.saturating_duration_since(st.last_verified_at) >= self.config.idle_decay_timeout
        {
            WidgetTrustTier::Ambient
        } else {
            st.tier
        }
    }

    /// Reaps idle terminals that exceeded `idle_decay_timeout` and returns their decay events.
    pub fn reap_idle(&mut self, now: Instant) -> Vec<PresenceDecay> {
        let mut decayed = Vec::new();
        for (tid, st) in &mut self.terminals {
            if st.tier == WidgetTrustTier::ContinuousPresence
                && now.saturating_duration_since(st.last_verified_at)
                    >= self.config.idle_decay_timeout
            {
                st.tier = WidgetTrustTier::Ambient;
                st.matched_user = None;
                st.last_confidence = 0.0;
                decayed.push(PresenceDecay {
                    terminal_id: tid.clone(),
                    reason: "idle_decay".to_owned(),
                });
            }
        }
        decayed
    }
}

/// Computes cosine similarity between two equal-length non-zero embedding vectors.
#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Option<f32> {
    if a.is_empty() || a.len() != b.len() {
        return None;
    }
    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom <= f32::EPSILON {
        return None;
    }
    Some((dot / denom).clamp(-1.0, 1.0))
}
