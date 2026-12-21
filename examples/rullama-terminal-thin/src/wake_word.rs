//! Lightweight local wake-word & push-to-talk audio gate for Raspberry Pi and TV terminals.
//!
//! Keeps the LAN WebRTC uplink silent until local speech energy + voiceband zero-crossing
//! density exceeds the wake threshold (or a remote push-to-talk key is pressed), then holds
//! the gate open for a bounded capture window with trailing silence close.

use std::time::{Duration, Instant};

/// Tuning parameters for [`LocalWakeWordGate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WakeGateConfig {
    /// Minimum RMS amplitude (`0.0..=1.0`) required to count a frame as voiced energy.
    pub energy_threshold: f32,
    /// Minimum zero-crossing rate (`0.0..=0.5`, voiced speech typically `0.02..=0.25`).
    pub min_zcr: f32,
    /// Maximum zero-crossing rate (rejects high-frequency hiss/clicks).
    pub max_zcr: f32,
    /// Consecutive voiced 20 ms frames needed to open the wake gate locally.
    pub onset_frames: u32,
    /// Trailing silence duration after which the gate closes back to standby.
    pub silence_close_after: Duration,
    /// Maximum continuous open window before forcing gate close.
    pub max_open_duration: Duration,
}

impl Default for WakeGateConfig {
    fn default() -> Self {
        Self {
            energy_threshold: 0.04,
            min_zcr: 0.01,
            max_zcr: 0.30,
            onset_frames: 3,
            silence_close_after: Duration::from_millis(1200),
            max_open_duration: Duration::from_secs(12),
        }
    }
}

/// Current operating state of [`LocalWakeWordGate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateState {
    /// Listening locally only; no uplink RTP transmitted.
    Standby,
    /// Streaming active utterance audio to the mainframe.
    Open,
}

/// Transition emitted by [`LocalWakeWordGate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WakeGateEvent {
    /// Local wake onset or push-to-talk opened uplink audio streaming.
    Opened,
    /// Silence hangover or max-duration timeout returned gate to standby.
    Closed,
}

/// Deterministic sans-I/O local wake-word / voice-activity gate for thin terminals.
#[derive(Debug, Clone)]
pub struct LocalWakeWordGate {
    config: WakeGateConfig,
    state: GateState,
    consecutive_voiced: u32,
    opened_at: Option<Instant>,
    last_voiced_at: Option<Instant>,
}

impl LocalWakeWordGate {
    /// Creates a new wake gate in [`GateState::Standby`].
    #[must_use]
    pub fn new(config: WakeGateConfig) -> Self {
        Self {
            config,
            state: GateState::Standby,
            consecutive_voiced: 0,
            opened_at: None,
            last_voiced_at: None,
        }
    }

    /// Returns the current [`GateState`].
    #[must_use]
    pub fn state(&self) -> GateState {
        self.state
    }

    /// Immediately opens the gate in response to a hardware push-to-talk remote key.
    pub fn trigger_push_to_talk(&mut self, now: Instant) -> Option<WakeGateEvent> {
        self.opened_at = Some(now);
        self.last_voiced_at = Some(now);
        self.consecutive_voiced = 0;
        if self.state == GateState::Standby {
            self.state = GateState::Open;
            Some(WakeGateEvent::Opened)
        } else {
            None
        }
    }

    /// Processes one mono PCM16 audio frame at `now` and returns any state transition.
    pub fn process_pcm16(&mut self, now: Instant, pcm: &[i16]) -> Option<WakeGateEvent> {
        let voiced = self.is_voiced_speech(pcm);

        match self.state {
            GateState::Standby => {
                if voiced {
                    self.consecutive_voiced += 1;
                    if self.consecutive_voiced >= self.config.onset_frames {
                        self.state = GateState::Open;
                        self.opened_at = Some(now);
                        self.last_voiced_at = Some(now);
                        self.consecutive_voiced = 0;
                        return Some(WakeGateEvent::Opened);
                    }
                } else {
                    self.consecutive_voiced = 0;
                }
                None
            }
            GateState::Open => {
                if voiced {
                    self.last_voiced_at = Some(now);
                }
                let exceeded_max = self.opened_at.is_some_and(|opened| {
                    now.saturating_duration_since(opened) >= self.config.max_open_duration
                });
                let exceeded_silence = self.last_voiced_at.is_some_and(|last| {
                    now.saturating_duration_since(last) >= self.config.silence_close_after
                });
                if exceeded_max || exceeded_silence {
                    self.state = GateState::Standby;
                    self.opened_at = None;
                    self.last_voiced_at = None;
                    self.consecutive_voiced = 0;
                    return Some(WakeGateEvent::Closed);
                }
                None
            }
        }
    }

    fn is_voiced_speech(&self, pcm: &[i16]) -> bool {
        if pcm.len() < 2 {
            return false;
        }
        let mut sum_sq = 0.0_f64;
        let mut crossings = 0usize;
        let mut prev = pcm[0];
        for &sample in pcm {
            let norm = f64::from(sample) / f64::from(i16::MAX);
            sum_sq += norm * norm;
            if (prev >= 0 && sample < 0) || (prev < 0 && sample >= 0) {
                crossings += 1;
            }
            prev = sample;
        }
        let rms = (sum_sq / (pcm.len() as f64)).sqrt() as f32;
        let zcr = (crossings as f32) / ((pcm.len() - 1) as f32);
        rms >= self.config.energy_threshold
            && zcr >= self.config.min_zcr
            && zcr <= self.config.max_zcr
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn voiced_frame_16khz(freq_hz: f32, amp: f32) -> Vec<i16> {
        (0..320)
            .map(|i| {
                let t = (i as f32) / 16_000.0;
                ((2.0 * std::f32::consts::PI * freq_hz * t).sin() * amp * f32::from(i16::MAX))
                    as i16
            })
            .collect()
    }

    #[test]
    fn wake_gate_opens_on_sustained_speech_and_closes_after_silence() {
        let mut gate = LocalWakeWordGate::new(WakeGateConfig::default());
        let t0 = Instant::now();
        let speech = voiced_frame_16khz(320.0, 0.35);
        let silence = vec![0i16; 320];

        assert_eq!(gate.process_pcm16(t0, &silence), None);
        assert_eq!(gate.state(), GateState::Standby);

        // 3 consecutive voiced frames open the gate.
        assert_eq!(
            gate.process_pcm16(t0 + Duration::from_millis(20), &speech),
            None
        );
        assert_eq!(
            gate.process_pcm16(t0 + Duration::from_millis(40), &speech),
            None
        );
        assert_eq!(
            gate.process_pcm16(t0 + Duration::from_millis(60), &speech),
            Some(WakeGateEvent::Opened)
        );
        assert_eq!(gate.state(), GateState::Open);

        // Silence past hangover closes the gate.
        assert_eq!(
            gate.process_pcm16(t0 + Duration::from_millis(1400), &silence),
            Some(WakeGateEvent::Closed)
        );
        assert_eq!(gate.state(), GateState::Standby);
    }
}
