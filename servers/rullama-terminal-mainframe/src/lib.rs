#![deny(missing_docs)]

//! Phase 1 Brainwires Terminal Fabric mainframe orchestrator.
//!
//! Connects the `rullama-framework` intelligence, permission, speech, and
//! `rullama-homeauto` stacks to `rtci-terminal` thin terminals:
//! - [`presence::PresenceAuthenticator`]: Phase 1 continuous presence trust
//!   (speaker-ID voiceprint + optional camera face-presence cosine fusion with
//!   idle/departure decay back to Tier 0).
//! - [`permission_bridge::PermissionTrustBridge`]: maps terminal trust tiers
//!   onto `rullama-permission` (`TrustManager`, `PolicyEngine`, `ApprovalRequest`,
//!   and DTLS channel-bound `AuditLogger`).
//! - [`home_bridge::HomeAutoBridge`]: ingests live `rullama-homeauto` events
//!   and auto-projects devices into LLM tool schemas and Semantic UI widgets.
//! - [`voice_router::MainframeVoiceRouter`]: routes remote terminal audio
//!   through pluggable Whisper/Deepgram STT → `rullama-core` memory & agent →
//!   `rullama-permission` → Kokoro/cloud TTS with atomic barge-in.

/// Live `rullama-homeauto` device registry and Semantic UI / tool bridge.
pub mod home_bridge;
/// Phase 2 AR smart glasses (`HudGlasses`) glanceable projection & gesture bridge.
pub mod hud_glasses;
/// Phase 3 cross-modal `abs-capture-time` phoneme-viseme & 3D face liveness verifier.
pub mod liveness;
/// `rullama-permission` policy, trust manager, and channel-bound audit bridge.
pub mod permission_bridge;
/// Phase 1 continuous voice/face presence authenticator with idle decay.
pub mod presence;
/// Phase 3 sandboxed signed community Skin Pack format & registry.
pub mod skin_pack;
/// Phase 2 Spatial XR (`SpatialXr`) floating panels, `rtci-access` virtual monitors & handoff.
pub mod spatial_xr;
/// Voice turn pipeline (STT -> Agent -> Permission -> TTS with barge-in).
pub mod voice_router;

pub use home_bridge::{HomeAutoBridge, ManagedHomeDevice};
pub use hud_glasses::{
    GlassesDeviceClass, GlassesGestureEvent, HudBridgeAction, HudBudget, HudCard, HudFrame,
    HudGlassesBridge, HudSeverity, project_widgets_to_hud,
};
pub use liveness::{
    AudioLivenessFrame, CrossModalLivenessConfig, CrossModalLivenessVerifier, LivenessAssessment,
    LivenessRejection, VideoLivenessFrame, compute_acoustic_envelope, ms_to_ntp_32_32,
    ntp_delta_ms, pearson_correlation,
};
pub use permission_bridge::{
    AuthorizationOutcome, PermissionTrustBridge, terminal_tier_to_trust_level,
};
pub use presence::{
    EnrolledUserProfile, PresenceAuthenticator, PresenceConfig, PresenceDecay, PresenceEvaluation,
    PresenceObservation, cosine_similarity,
};
pub use skin_pack::{
    DesignTokens, EarconEvent, EarconWaveform, FormFactorLayoutRule, MAX_PRIMITIVES_PER_TEMPLATE,
    MAX_SKIN_PACK_BYTES, MAX_VECTOR_TEMPLATES, ProceduralEarcon, SKIN_PACK_DIGEST_DOMAIN,
    SKIN_PACK_SCHEMA_VERSION, SignedSkinPack, SkinFormFactor, SkinPackError, SkinPackManifest,
    SkinPackRegistry, VectorComponentTemplate, VectorPrimitive, VoicePersonaSpec,
    builtin_futuristic_skin, builtin_industrial_skin, builtin_minimal_skin, sign_skin_pack,
};
pub use spatial_xr::{
    DesktopHostOs, HandGazeEvent, SpatialPanel, SpatialPanelContent, SpatialPose,
    SpatialVoiceIntent, SpatialWorkspace, SpatialWorkspaceAction, VirtualMonitorBinding,
    XrHeadsetProfile, parse_spatial_voice_handoff,
};
pub use voice_router::{
    AgentBackend, AgentTurnPlan, LocalHomeIntentAgent, MainframeVoiceRouter, RequestedToolCall,
    SttBackend, TtsBackend, VoiceTurnResult,
};

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use async_trait::async_trait;
    use rullama_homeauto::bridge::WidgetTrustTier;
    use rullama_homeauto::{AttributeValue, Capability, HomeAutoEvent, HomeDevice, Protocol};
    use rullama_permission::{AuditQuery, TrustLevel};

    use super::*;

    struct MockWhisperStt(String);

    #[async_trait]
    impl SttBackend for MockWhisperStt {
        async fn transcribe(&self, _sample_rate_hz: u32, _pcm16: &[i16]) -> anyhow::Result<String> {
            Ok(self.0.clone())
        }
    }

    struct MockKokoroTts;

    #[async_trait]
    impl TtsBackend for MockKokoroTts {
        async fn synthesize(&self, text: &str) -> anyhow::Result<(u32, Vec<i16>)> {
            Ok((24_000, vec![1024; text.len().max(1) * 16]))
        }
    }

    #[tokio::test]
    async fn phase1_end_to_end_presence_permission_homeauto_and_voice_pipeline() {
        let t0 = Instant::now();
        let tmp = tempfile::tempdir().expect("tempdir");

        // 1. Register real rullama-homeauto devices (Matter Thermostat + Matter Front Door Lock).
        let mut home = HomeAutoBridge::new();
        let mut thermo = HomeDevice::new("living-room-thermostat", Protocol::Matter);
        thermo.name = Some("Living Room Thermostat".to_owned());
        thermo.capabilities = vec![Capability::Thermostat, Capability::Temperature];
        home.upsert_device(thermo);

        let mut lock = HomeDevice::new("front-door", Protocol::Matter);
        lock.name = Some("Front Door".to_owned());
        lock.capabilities = vec![Capability::Lock, Capability::Contact];
        home.upsert_device(lock);

        assert!(home.apply_event(HomeAutoEvent::AttributeChanged {
            device_id: "living-room-thermostat".to_owned(),
            protocol: Protocol::Matter,
            cluster: "0x0201".to_owned(),
            attribute: "0x0000".to_owned(),
            value: AttributeValue::I16(2200),
        }));
        assert_eq!(home.all_widget_specs().len(), 4);
        assert_eq!(home.all_tool_specs().len(), 2);

        // 2. Enroll voiceprint + face embedding in PresenceAuthenticator.
        let mut presence = PresenceAuthenticator::new(PresenceConfig {
            idle_decay_timeout: Duration::from_secs(30),
            ..PresenceConfig::default()
        });
        presence.enroll_user(EnrolledUserProfile {
            user_id: "alex".to_owned(),
            voice_embedding: vec![1.0, 0.0, 0.0, 0.0],
            face_embedding: Some(vec![0.0, 1.0, 0.0, 0.0]),
        });
        presence.register_terminal(t0, "phone-1");

        let mut perms =
            PermissionTrustBridge::with_audit_path(tmp.path().join("audit.jsonl")).expect("perms");
        let dtls_binding = "a37b7f8e907a3fc8d01a01e970c621e0e5b13b1a3f21857cc17d935b6a6402e9";

        // 3. Ambient session (Tier 0) is denied thermostat adjustment.
        let mut router = MainframeVoiceRouter::new(
            Arc::new(MockWhisperStt(
                "Set living room thermostat to 74".to_owned(),
            )),
            Arc::new(MockKokoroTts),
            Arc::new(LocalHomeIntentAgent),
            16,
        );
        let turn_ambient = router
            .process_audio_turn(
                "phone-1",
                presence.effective_tier(t0, "phone-1"),
                Some(dtls_binding),
                16_000,
                &[0i16; 320],
                &home,
                &mut perms,
            )
            .await
            .expect("turn");
        assert!(matches!(
            turn_ambient.tool_decisions[0].1,
            AuthorizationOutcome::Denied { .. }
        ));

        // 4. Matching speaker + face elevates to ContinuousPresence (Tier 1) -> thermostat allowed!
        let eval = presence.observe(
            t0 + Duration::from_secs(1),
            &PresenceObservation {
                terminal_id: "phone-1".to_owned(),
                voice_embedding: Some(vec![0.99, 0.1, 0.0, 0.0]),
                face_embedding: Some(vec![0.05, 0.99, 0.0, 0.0]),
                device_unlocked_locally: false,
            },
        );
        assert_eq!(eval.effective_tier, WidgetTrustTier::ContinuousPresence);
        assert_eq!(eval.matched_user.as_deref(), Some("alex"));
        perms.sync_terminal_tier("phone-1", eval.effective_tier, "voice_face_verified");
        assert_eq!(
            perms.trust_manager().get_trust_level("phone-1"),
            TrustLevel::Medium
        );

        let turn_tier1 = router
            .process_text_turn(
                "phone-1",
                eval.effective_tier,
                Some(dtls_binding),
                "Set living room thermostat to 74",
                &home,
                &mut perms,
            )
            .await
            .expect("tier1 turn");
        assert_eq!(
            turn_tier1.tool_decisions[0].1,
            AuthorizationOutcome::Allowed
        );
        assert!(turn_tier1.tts_audio.is_some());

        // 5. Even with 1.0 voice+face confidence, Unlock Front Door MUST require HardwareStepUp (Tier 2)!
        let turn_lock = router
            .process_text_turn(
                "phone-1",
                eval.effective_tier,
                Some(dtls_binding),
                "Unlock the front door",
                &home,
                &mut perms,
            )
            .await
            .expect("lock turn");
        assert!(matches!(
            turn_lock.tool_decisions[0].1,
            AuthorizationOutcome::RequireHardwareStepUp { .. }
        ));

        // Record verified DTLS channel-bound Passkey approval in AuditLogger.
        perms.record_step_up_outcome(
            "phone-1",
            "homeauto_lock_unlock",
            "front-door",
            true,
            dtls_binding,
            "Touch ID ES256 verified",
        );

        // 6. Atomic barge-in suppresses TTS audio output cleanly.
        router.trigger_barge_in();
        let interrupted = router
            .process_text_turn(
                "phone-1",
                eval.effective_tier,
                Some(dtls_binding),
                "Hello mainframe",
                &home,
                &mut perms,
            )
            .await
            .expect("barge-in");
        assert!(interrupted.tts_audio.is_none());

        // 7. Idle decay drops ContinuousPresence back to Ambient after 30s.
        let decayed = presence.reap_idle(t0 + Duration::from_secs(35));
        assert_eq!(decayed.len(), 1);
        assert_eq!(decayed[0].terminal_id, "phone-1");
        assert_eq!(
            presence.effective_tier(t0 + Duration::from_secs(35), "phone-1"),
            WidgetTrustTier::Ambient
        );

        // 8. Verify security audit trail captured DTLS channel binding & approval.
        let events = perms
            .query_audit(&AuditQuery::new().for_agent("phone-1"))
            .expect("audit query");
        assert!(events.len() >= 4);
    }
}
