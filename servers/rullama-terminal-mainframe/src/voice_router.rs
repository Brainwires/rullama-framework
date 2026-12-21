//! Voice turn orchestrator connecting STT (Whisper / Deepgram), `rullama-core`
//! rolling conversation memory + `rullama-homeauto` tool specs, `rullama-permission`
//! policy gating, and TTS (Kokoro / Cartesia / ElevenLabs) with atomic barge-in.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Result;
use async_trait::async_trait;
use rullama_core::{Message, MessageContent, Role};
use rullama_homeauto::bridge::{HomeAutoToolSpec, WidgetTrustTier};
use serde_json::Value;

use crate::home_bridge::HomeAutoBridge;
use crate::permission_bridge::{AuthorizationOutcome, PermissionTrustBridge};

/// Pluggable Speech-to-Text backend (e.g., local Whisper via `rullama-audio-ffi` /
/// `rullama-hardware` or cloud Deepgram via `rullama-provider-speech`).
#[async_trait]
pub trait SttBackend: Send + Sync {
    /// Transcribes mono PCM16 audio at `sample_rate_hz` (typically 16 kHz) into text.
    async fn transcribe(&self, sample_rate_hz: u32, pcm16: &[i16]) -> Result<String>;
}

/// Pluggable Text-to-Speech backend (e.g., local Kokoro TTS via `rullama-audio-ffi`
/// or Cartesia / ElevenLabs via `rullama-provider-speech`).
#[async_trait]
pub trait TtsBackend: Send + Sync {
    /// Synthesizes `text` into mono PCM16 audio at `output_sample_rate_hz` (typically 24 kHz).
    async fn synthesize(&self, text: &str) -> Result<(u32, Vec<i16>)>;
}

/// Tool call requested by the AI agent for execution against `rullama-homeauto` or skills.
#[derive(Debug, Clone, PartialEq)]
pub struct RequestedToolCall {
    /// Tool name (e.g., `"homeauto_front_door_lock"` or `"homeauto_lock_unlock"`).
    pub tool_name: String,
    /// Target device or resource identifier.
    pub target: String,
    /// JSON arguments.
    pub arguments: Value,
    /// Minimum trust tier required by the tool descriptor.
    pub min_trust: WidgetTrustTier,
}

/// Output produced by an [`AgentBackend`] turn.
#[derive(Debug, Clone, PartialEq)]
pub struct AgentTurnPlan {
    /// Spoken and transcript reply text.
    pub reply_text: String,
    /// Ordered tool calls to gate through `rullama-permission` before execution.
    pub tool_calls: Vec<RequestedToolCall>,
}

/// Pluggable AI intelligence backend (e.g., `rullama-agent` + `rullama-memory`).
#[async_trait]
pub trait AgentBackend: Send + Sync {
    /// Evaluates `utterance` using recent conversation history and available `rullama-homeauto` tools.
    async fn plan_turn(
        &self,
        utterance: &str,
        history: &[Message],
        tools: &[HomeAutoToolSpec],
    ) -> Result<AgentTurnPlan>;
}

/// Complete result of a voice/text turn executed by [`MainframeVoiceRouter`].
#[derive(Debug, Clone)]
pub struct VoiceTurnResult {
    /// Transcribed user utterance.
    pub transcript: String,
    /// Assistant reply text.
    pub reply_text: String,
    /// Authorization outcome for each requested tool call.
    pub tool_decisions: Vec<(RequestedToolCall, AuthorizationOutcome)>,
    /// Synthesized TTS PCM16 audio `(sample_rate_hz, samples)`, or `None` if interrupted by barge-in.
    pub tts_audio: Option<(u32, Vec<i16>)>,
}

/// Built-in deterministic home-automation agent used for offline tests and fast local commands.
#[derive(Debug, Default, Clone, Copy)]
pub struct LocalHomeIntentAgent;

#[async_trait]
impl AgentBackend for LocalHomeIntentAgent {
    async fn plan_turn(
        &self,
        utterance: &str,
        _history: &[Message],
        tools: &[HomeAutoToolSpec],
    ) -> Result<AgentTurnPlan> {
        let lower = utterance.to_lowercase();
        if lower.contains("unlock") && lower.contains("door") {
            let target = tools
                .iter()
                .find(|t| t.name.contains("lock"))
                .map(|t| t.device_id.clone())
                .unwrap_or_else(|| "front-door".to_owned());
            return Ok(AgentTurnPlan {
                reply_text: "Front door unlock requires Passkey verification.".to_owned(),
                tool_calls: vec![RequestedToolCall {
                    tool_name: "homeauto_lock_unlock".to_owned(),
                    target,
                    arguments: serde_json::json!({ "locked": false }),
                    min_trust: WidgetTrustTier::HardwareStepUp,
                }],
            });
        }
        if lower.contains("thermostat") || lower.contains("living room") {
            let target = tools
                .iter()
                .find(|t| t.name.contains("thermostat"))
                .map(|t| t.device_id.clone())
                .unwrap_or_else(|| "living-room-thermostat".to_owned());
            return Ok(AgentTurnPlan {
                reply_text: "Updating Living Room thermostat.".to_owned(),
                tool_calls: vec![RequestedToolCall {
                    tool_name: "homeauto_living_room_thermostat".to_owned(),
                    target,
                    arguments: serde_json::json!({ "setpoint_f": 74 }),
                    min_trust: WidgetTrustTier::ContinuousPresence,
                }],
            });
        }
        Ok(AgentTurnPlan {
            reply_text: format!("Understood: {utterance}"),
            tool_calls: Vec::new(),
        })
    }
}

/// Orchestrates STT → Rolling `rullama-core` Conversation Context → `AgentBackend` →
/// `PermissionTrustBridge` → TTS with atomic barge-in interruption.
pub struct MainframeVoiceRouter {
    stt: Arc<dyn SttBackend>,
    tts: Arc<dyn TtsBackend>,
    agent: Arc<dyn AgentBackend>,
    history: VecDeque<Message>,
    max_history: usize,
    barge_in_flag: Arc<AtomicBool>,
}

impl MainframeVoiceRouter {
    /// Creates a new voice router with bounded conversation history.
    pub fn new(
        stt: Arc<dyn SttBackend>,
        tts: Arc<dyn TtsBackend>,
        agent: Arc<dyn AgentBackend>,
        max_history: usize,
    ) -> Self {
        Self {
            stt,
            tts,
            agent,
            history: VecDeque::new(),
            max_history: max_history.max(4),
            barge_in_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Signals an atomic barge-in interruption, discarding in-flight TTS audio immediately.
    pub fn trigger_barge_in(&self) {
        self.barge_in_flag.store(true, Ordering::SeqCst);
    }

    /// Returns a clone of the atomic barge-in handle so `VoiceAgentPipeline::BargeIn` can
    /// interrupt turns from another task.
    #[must_use]
    pub fn barge_in_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.barge_in_flag)
    }

    /// Returns the retained conversation history (`rullama_core::Message`).
    #[must_use]
    pub fn history(&self) -> &VecDeque<Message> {
        &self.history
    }

    /// Processes a completed utterance audio buffer (`sample_rate_hz`, `pcm16`) from `terminal_id`.
    #[allow(clippy::too_many_arguments)]
    pub async fn process_audio_turn(
        &mut self,
        terminal_id: &str,
        current_tier: WidgetTrustTier,
        channel_binding_hex: Option<&str>,
        sample_rate_hz: u32,
        pcm16: &[i16],
        home: &HomeAutoBridge,
        permissions: &mut PermissionTrustBridge,
    ) -> Result<VoiceTurnResult> {
        self.barge_in_flag.store(false, Ordering::SeqCst);
        let transcript = self.stt.transcribe(sample_rate_hz, pcm16).await?;
        self.process_text_turn(
            terminal_id,
            current_tier,
            channel_binding_hex,
            &transcript,
            home,
            permissions,
        )
        .await
    }

    /// Processes a text or pre-transcribed utterance through agent planning, permission gating,
    /// and TTS synthesis.
    pub async fn process_text_turn(
        &mut self,
        terminal_id: &str,
        current_tier: WidgetTrustTier,
        channel_binding_hex: Option<&str>,
        utterance: &str,
        home: &HomeAutoBridge,
        permissions: &mut PermissionTrustBridge,
    ) -> Result<VoiceTurnResult> {
        let tools = home.all_tool_specs();
        let history_slice: Vec<Message> = self.history.iter().cloned().collect();
        let plan = self
            .agent
            .plan_turn(utterance, &history_slice, &tools)
            .await?;

        let mut tool_decisions = Vec::with_capacity(plan.tool_calls.len());
        for call in plan.tool_calls {
            let outcome = permissions.evaluate_action(
                terminal_id,
                &call.tool_name,
                &call.target,
                current_tier,
                call.min_trust,
                channel_binding_hex,
            );
            tool_decisions.push((call, outcome));
        }

        self.push_message(Role::User, utterance);
        self.push_message(Role::Assistant, &plan.reply_text);

        let tts_audio = if self.barge_in_flag.load(Ordering::SeqCst) {
            None
        } else {
            let audio = self.tts.synthesize(&plan.reply_text).await?;
            if self.barge_in_flag.load(Ordering::SeqCst) {
                None
            } else {
                Some(audio)
            }
        };

        Ok(VoiceTurnResult {
            transcript: utterance.to_owned(),
            reply_text: plan.reply_text,
            tool_decisions,
            tts_audio,
        })
    }

    fn push_message(&mut self, role: Role, text: &str) {
        if self.history.len() >= self.max_history {
            self.history.pop_front();
        }
        self.history.push_back(Message {
            role,
            content: MessageContent::Text(text.to_owned()),
            name: None,
            metadata: None,
        });
    }
}
