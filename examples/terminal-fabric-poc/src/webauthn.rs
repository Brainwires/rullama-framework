//! Real WebAuthn / Passkey ECDSA P-256 [`StepUpVerifier`] cryptographically bound to
//! `rtci`'s RFC 9266 DTLS `tls-exporter` channel binding.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use p256::ecdsa::signature::Verifier as _;
use p256::ecdsa::{Signature, VerifyingKey};
use p256::pkcs8::DecodePublicKey as _;
use rtci_terminal::{StepUpAssertionPayload, StepUpTranscript, StepUpVerifier, TerminalId};
use serde::Deserialize;
use sha2::{Digest, Sha256};

/// Thread-safe registry of enrolled WebAuthn Passkey public keys (SPKI DER P-256).
#[derive(Debug, Default, Clone)]
pub struct PasskeyRegistry {
    /// Maps `credential_id` -> P-256 ECDSA verifying key.
    keys: Arc<RwLock<HashMap<String, VerifyingKey>>>,
}

impl PasskeyRegistry {
    /// Registers a P-256 public key exported by `AuthenticatorAttestationResponse.getPublicKey()`
    /// (SubjectPublicKeyInfo DER bytes).
    pub fn register_spki_der(&self, credential_id: String, spki_der: &[u8]) -> Result<(), String> {
        let vk = VerifyingKey::from_public_key_der(spki_der)
            .map_err(|e| format!("invalid P-256 SPKI public key: {e}"))?;
        let mut guard = self
            .keys
            .write()
            .map_err(|_| "passkey registry lock poisoned".to_owned())?;
        guard.insert(credential_id, vk);
        Ok(())
    }

    /// Registers a `VerifyingKey` directly (used by unit tests).
    #[cfg(test)]
    pub fn register_key(&self, credential_id: String, vk: VerifyingKey) {
        self.keys.write().expect("lock").insert(credential_id, vk);
    }

    /// Returns the number of enrolled passkeys.
    pub fn count(&self) -> usize {
        self.keys.read().map(|g| g.len()).unwrap_or(0)
    }

    fn get(&self, credential_id: &str) -> Option<VerifyingKey> {
        self.keys.read().ok()?.get(credential_id).cloned()
    }
}

#[derive(Debug, Deserialize)]
struct ClientDataJson {
    #[serde(rename = "type")]
    kind: String,
    challenge: String,
    #[allow(dead_code)]
    origin: String,
}

/// Cryptographic WebAuthn verifier implementing [`rtci_terminal::StepUpVerifier`].
///
/// Verifies:
/// 1. Enrolled P-256 Passkey exists for `assertion.credential_id`.
/// 2. `clientDataJSON.type == "webauthn.get"`.
/// 3. `clientDataJSON.challenge == base64url_nopad(SHA-256(transcript.as_bytes()))` where
///    `transcript = nonce (32B) || rtci_dtls_channel_binding (32B) || action_digest (32B)`.
/// 4. `authenticatorData` has length >= 37 and both `UP` (`0x01`) and `UV` (`0x04`) flags set.
/// 5. ECDSA P-256 signature (DER or fixed 64-byte raw) validates over
///    `authenticatorData || SHA-256(clientDataJSON)`.
#[derive(Debug, Clone)]
pub struct WebAuthnStepUpVerifier {
    registry: PasskeyRegistry,
}

impl WebAuthnStepUpVerifier {
    /// Creates a verifier backed by `registry`.
    pub fn new(registry: PasskeyRegistry) -> Self {
        Self { registry }
    }

    /// Computes the exact 32-byte WebAuthn challenge bytes expected in `clientDataJSON.challenge`.
    pub fn challenge_hash(transcript: &StepUpTranscript) -> [u8; 32] {
        Sha256::digest(transcript.as_bytes()).into()
    }
}

impl StepUpVerifier for WebAuthnStepUpVerifier {
    fn verify(
        &self,
        _terminal_id: &TerminalId,
        transcript: &StepUpTranscript,
        assertion: &StepUpAssertionPayload,
    ) -> Result<(), String> {
        let verifying_key = self.registry.get(&assertion.credential_id).ok_or_else(|| {
            format!(
                "unknown passkey credential `{}` — register a Passkey first",
                assertion.credential_id
            )
        })?;

        if assertion.authenticator_data.len() < 37 {
            return Err("authenticatorData shorter than 37 bytes".to_owned());
        }
        let flags = assertion.authenticator_data[32];
        let up = (flags & 0x01) != 0;
        let uv = (flags & 0x04) != 0;
        if !up || !uv {
            return Err(format!(
                "authenticator flags missing UP/UV (flags=0x{flags:02x})"
            ));
        }

        let client_data: ClientDataJson = serde_json::from_slice(&assertion.client_data_json)
            .map_err(|e| format!("invalid clientDataJSON: {e}"))?;
        if client_data.kind != "webauthn.get" {
            return Err(format!(
                "unexpected clientDataJSON.type `{}`",
                client_data.kind
            ));
        }

        let expected_challenge = URL_SAFE_NO_PAD.encode(Self::challenge_hash(transcript));
        if client_data.challenge != expected_challenge {
            return Err(
                "clientDataJSON.challenge did not match SHA-256(nonce || dtls_channel_binding || action_digest)"
                    .to_owned(),
            );
        }

        // WebAuthn signed payload = authenticatorData || SHA-256(clientDataJSON)
        let client_hash = Sha256::digest(&assertion.client_data_json);
        let mut signed_data = Vec::with_capacity(assertion.authenticator_data.len() + 32);
        signed_data.extend_from_slice(&assertion.authenticator_data);
        signed_data.extend_from_slice(&client_hash);

        let signature = Signature::from_der(&assertion.signature)
            .or_else(|_| Signature::from_slice(&assertion.signature))
            .map_err(|e| format!("invalid ECDSA P-256 signature encoding: {e}"))?;

        verifying_key
            .verify(&signed_data, &signature)
            .map_err(|_| "ECDSA P-256 signature verification failed".to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use p256::ecdsa::SigningKey;
    use p256::ecdsa::signature::Signer as _;

    #[test]
    fn webauthn_verifier_validates_real_p256_dtls_channel_bound_assertion() {
        let signing_key = SigningKey::from_slice(&[7u8; 32]).expect("key");
        let verifying_key = *signing_key.verifying_key();
        let registry = PasskeyRegistry::default();
        registry.register_key("cred-mac-touchid".to_owned(), verifying_key);

        let verifier = WebAuthnStepUpVerifier::new(registry);
        let nonce = [0x11; 32];
        let binding = [0x22; 32];
        let digest = [0x33; 32];
        let transcript = StepUpTranscript::new(nonce, binding, digest);
        let challenge_b64 =
            URL_SAFE_NO_PAD.encode(WebAuthnStepUpVerifier::challenge_hash(&transcript));

        let client_data_json = serde_json::json!({
            "type": "webauthn.get",
            "challenge": challenge_b64,
            "origin": "https://localhost:8443"
        })
        .to_string()
        .into_bytes();

        let mut auth_data = vec![0u8; 37];
        auth_data[32] = 0x05; // UP | UV

        let mut signed = auth_data.clone();
        signed.extend_from_slice(&Sha256::digest(&client_data_json));
        let sig: Signature = signing_key.sign(&signed);

        let assertion = StepUpAssertionPayload {
            challenge_id: rtci_terminal::ChallengeId::new("ch-1"),
            credential_id: "cred-mac-touchid".to_owned(),
            authenticator_data: auth_data,
            client_data_json,
            signature: sig.to_der().as_bytes().to_vec(),
            user_verified: true,
        };

        // Exact DTLS channel binding passes.
        verifier
            .verify(&TerminalId::new("phone-1"), &transcript, &assertion)
            .expect("valid assertion");

        // Different DTLS channel binding MUST fail (proving relay / MITM protection).
        let tampered = StepUpTranscript::new(nonce, [0x99; 32], digest);
        assert!(
            verifier
                .verify(&TerminalId::new("phone-1"), &tampered, &assertion)
                .is_err()
        );
    }
}
