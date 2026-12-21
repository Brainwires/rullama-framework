//! Bridge mapping `rtci-terminal` / `rullama-homeauto` trust tiers onto
//! `rullama-permission` (`TrustManager`, `PolicyEngine`, `ApprovalRequest`,
//! and `AuditLogger`).

use std::path::PathBuf;

use anyhow::Result;
use rullama_homeauto::bridge::WidgetTrustTier;
use rullama_permission::{
    ActionOutcome, ApprovalAction, ApprovalDetails, ApprovalRequest, ApprovalResponse, AuditEvent,
    AuditEventType, AuditLogger, AuditQuery, EnforcementMode, Policy, PolicyAction,
    PolicyCondition, PolicyEngine, PolicyRequest, TrustLevel, TrustManager, ViolationSeverity,
};

/// Result of evaluating a terminal action against `rullama-permission`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthorizationOutcome {
    /// Action passed policy and trust evaluation; execute immediately.
    Allowed,
    /// Action requires a DTLS channel-bound WebAuthn Passkey step-up confirmation.
    RequireHardwareStepUp {
        /// Structured `rullama-permission` approval request for audit correlation.
        approval_id: String,
        /// Human-readable reason shown to the user.
        reason: String,
    },
    /// Action denied because current trust tier or policy forbids it.
    Denied {
        /// Human-readable denial reason.
        reason: String,
    },
}

/// Converts a terminal [`WidgetTrustTier`] to `rullama_permission::TrustLevel`.
#[must_use]
pub fn terminal_tier_to_trust_level(tier: WidgetTrustTier) -> TrustLevel {
    match tier {
        WidgetTrustTier::Ambient => TrustLevel::Low,
        WidgetTrustTier::ContinuousPresence => TrustLevel::Medium,
        WidgetTrustTier::HardwareStepUp => TrustLevel::High,
    }
}

/// Enforces `rullama-permission` policies, dynamic trust scoring, and security
/// audit logging (tagged with RFC 9266 DTLS channel-binding fingerprints) for
/// every action invoked from a connected terminal.
pub struct PermissionTrustBridge {
    policy_engine: PolicyEngine,
    trust_manager: TrustManager,
    audit_logger: AuditLogger,
}

impl PermissionTrustBridge {
    /// Creates a new bridge with default Terminal Fabric policies and an audit log file at `audit_path`.
    pub fn with_audit_path(audit_path: PathBuf) -> Result<Self> {
        let mut policy_engine = PolicyEngine::with_defaults();

        // High-privilege physical lock unlocks and shell execution ALWAYS require hardware step-up.
        policy_engine.add_policy(
            Policy::new("terminal_fabric_lock_unlock_step_up")
                .with_name("Require Hardware Step-Up for Physical Lock Unlock")
                .with_condition(PolicyCondition::Tool("homeauto_lock_unlock".to_owned()))
                .with_action(PolicyAction::RequireApproval)
                .with_priority(200)
                .with_enforcement(EnforcementMode::Coercive),
        );
        policy_engine.add_policy(
            Policy::new("terminal_fabric_shell_step_up")
                .with_name("Require Hardware Step-Up for Remote Shell Execution")
                .with_condition(PolicyCondition::Tool("execute_command".to_owned()))
                .with_action(PolicyAction::RequireApproval)
                .with_priority(200)
                .with_enforcement(EnforcementMode::Coercive),
        );

        let trust_manager = TrustManager::in_memory();
        let audit_logger = AuditLogger::with_path(audit_path)?;

        Ok(Self {
            policy_engine,
            trust_manager,
            audit_logger,
        })
    }

    /// Synchronizes a terminal's continuous presence trust tier into `TrustManager` and logs any transition.
    pub fn sync_terminal_tier(&mut self, terminal_id: &str, tier: WidgetTrustTier, reason: &str) {
        let level = terminal_tier_to_trust_level(tier);
        let prev = self.trust_manager.get_trust_level(terminal_id);
        if prev != level {
            self.trust_manager.set_trust_level(terminal_id, level);
            let _ = self.audit_logger.log(
                AuditEvent::new(AuditEventType::TrustChange)
                    .with_agent(terminal_id)
                    .with_action("presence_sync")
                    .with_target(reason)
                    .with_trust_level(level.as_u8())
                    .with_outcome(ActionOutcome::Success),
            );
        }
    }

    /// Records a biometric spoof/mismatch violation against `terminal_id`.
    pub fn record_biometric_rejection(&mut self, terminal_id: &str, detail: &str) {
        self.trust_manager
            .record_violation(terminal_id, ViolationSeverity::Major);
        let level = self.trust_manager.get_trust_level(terminal_id);
        let _ = self.audit_logger.log(
            AuditEvent::new(AuditEventType::PolicyViolation)
                .with_agent(terminal_id)
                .with_action("biometric_presence_mismatch")
                .with_target(detail)
                .with_trust_level(level.as_u8())
                .with_outcome(ActionOutcome::Denied),
        );
    }

    /// Evaluates whether `terminal_id` (holding `current_tier` over optional RFC 9266 DTLS
    /// `channel_binding_hex`) may execute `tool_name` requiring `required_tier`.
    pub fn evaluate_action(
        &mut self,
        terminal_id: &str,
        tool_name: &str,
        target: &str,
        current_tier: WidgetTrustTier,
        required_tier: WidgetTrustTier,
        channel_binding_hex: Option<&str>,
    ) -> AuthorizationOutcome {
        let effective_level = terminal_tier_to_trust_level(current_tier);
        let request = PolicyRequest::for_tool(tool_name)
            .with_agent_id(terminal_id)
            .with_trust_level(effective_level.as_u8());

        let decision = self.policy_engine.evaluate(&request);

        // Tier 2 actions or coercive RequireApproval policies ALWAYS escalate to HardwareStepUp.
        if required_tier == WidgetTrustTier::HardwareStepUp || decision.requires_approval() {
            let summary =
                format!("DTLS channel-bound Passkey required for `{tool_name}` on `{target}`");
            let (response_tx, _response_rx) = tokio::sync::oneshot::channel::<ApprovalResponse>();
            let approval = ApprovalRequest {
                id: uuid::Uuid::new_v4().to_string(),
                tool_name: tool_name.to_owned(),
                action: ApprovalAction::Other {
                    description: summary.clone(),
                },
                details: ApprovalDetails {
                    tool_description: summary.clone(),
                    parameters: serde_json::json!({
                        "target": target,
                        "dtls_channel_binding": channel_binding_hex,
                        "required_tier": "hardware_step_up",
                    }),
                },
                response_tx,
            };

            let mut ev = AuditEvent::new(AuditEventType::ToolExecution)
                .with_agent(terminal_id)
                .with_action(tool_name)
                .with_target(target)
                .with_decision(&decision)
                .with_trust_level(effective_level.as_u8())
                .with_outcome(ActionOutcome::PendingApproval);
            if let Some(cb) = channel_binding_hex {
                ev = ev.with_metadata("dtls_channel_binding", cb);
            }
            let _ = self.audit_logger.log(ev);

            return AuthorizationOutcome::RequireHardwareStepUp {
                approval_id: approval.id,
                reason: approval.details.tool_description,
            };
        }

        if !decision.is_allowed() {
            self.trust_manager
                .record_violation(terminal_id, ViolationSeverity::Minor);
            let reason = decision
                .reason
                .clone()
                .unwrap_or_else(|| "denied by rullama-permission PolicyEngine".to_owned());
            let _ = self.audit_logger.log(
                AuditEvent::new(AuditEventType::PolicyViolation)
                    .with_agent(terminal_id)
                    .with_action(tool_name)
                    .with_target(target)
                    .with_decision(&decision)
                    .with_trust_level(effective_level.as_u8())
                    .with_outcome(ActionOutcome::Denied)
                    .with_error(&reason),
            );
            return AuthorizationOutcome::Denied { reason };
        }

        if current_tier < required_tier {
            let reason = format!(
                "action `{tool_name}` requires {required_tier:?}, terminal holds {current_tier:?}"
            );
            let _ = self.audit_logger.log(
                AuditEvent::new(AuditEventType::ToolExecution)
                    .with_agent(terminal_id)
                    .with_action(tool_name)
                    .with_target(target)
                    .with_trust_level(effective_level.as_u8())
                    .with_outcome(ActionOutcome::Denied)
                    .with_error(&reason),
            );
            return AuthorizationOutcome::Denied { reason };
        }

        self.trust_manager.record_success(terminal_id);
        let mut ev = AuditEvent::new(AuditEventType::ToolExecution)
            .with_agent(terminal_id)
            .with_action(tool_name)
            .with_target(target)
            .with_decision(&decision)
            .with_trust_level(effective_level.as_u8())
            .with_outcome(ActionOutcome::Success);
        if let Some(cb) = channel_binding_hex {
            ev = ev.with_metadata("dtls_channel_binding", cb);
        }
        let _ = self.audit_logger.log(ev);

        AuthorizationOutcome::Allowed
    }

    /// Records the cryptographic outcome of a DTLS channel-bound hardware Passkey step-up.
    pub fn record_step_up_outcome(
        &mut self,
        terminal_id: &str,
        tool_name: &str,
        target: &str,
        approved: bool,
        channel_binding_hex: &str,
        detail: &str,
    ) {
        if approved {
            self.trust_manager.record_success(terminal_id);
        } else {
            self.trust_manager
                .record_violation(terminal_id, ViolationSeverity::Major);
        }
        let _ = self.audit_logger.log(
            AuditEvent::new(AuditEventType::HumanIntervention)
                .with_agent(terminal_id)
                .with_action(tool_name)
                .with_target(target)
                .with_trust_level(TrustLevel::High.as_u8())
                .with_metadata("dtls_channel_binding", channel_binding_hex)
                .with_metadata("step_up_detail", detail)
                .with_outcome(if approved {
                    ActionOutcome::Approved
                } else {
                    ActionOutcome::Rejected
                }),
        );
    }

    /// Returns a read-only reference to the underlying `TrustManager`.
    #[must_use]
    pub fn trust_manager(&self) -> &TrustManager {
        &self.trust_manager
    }

    /// Queries recorded audit events for tests and mainframe diagnostics.
    pub fn query_audit(&self, query: &AuditQuery) -> Result<Vec<AuditEvent>> {
        self.audit_logger.query(query)
    }
}
