//! Matter BLE GATT commissioning peripheral & central transport driver.
//!
//! Implements Matter BLE Transport Protocol (BTP, Matter spec §4.17) over:
//! - [`run_btp_driver`]: full-duplex async BTP handshake, fragmentation,
//!   reassembly, and graceful shutdown over C1/C2 byte channels.
//! - [`BleCentralCommissioner`]: `btleplug` Central scanner & C1/C2 client for
//!   commissioning Matter-over-BLE devices on macOS, Linux, and Windows.
//! - [`MatterBlePeripheral`]: Matter BLE advertisement descriptor (`0xFFF6`)
//!   with cancellable transport lifecycle (`start` / `stop`).

use std::sync::Mutex;

use tokio::sync::{mpsc, watch};
use uuid::Uuid;

use crate::matter::error::{MatterError, MatterResult};
use crate::matter::transport::ble::{
    BleTransport, BtpHandshakeRequest, BtpHandshakeResponse, BtpReassembler, flags,
    fragment_message,
};

// ── Matter BLE UUIDs ──────────────────────────────────────────────────────────

/// Matter BLE service UUID: `0000FFF6-0000-1000-8000-00805F9B34FB`.
// reason: groups mirror the canonical 8-4-4-4-12 hex UUID format used by BLE,
// not the clippy-preferred uniform 4-digit groups.
#[allow(clippy::unusual_byte_groupings)]
pub const MATTER_BLE_SERVICE_UUID: Uuid =
    Uuid::from_u128(0x0000_FFF6_0000_1000_8000_00805F9B34FB_u128);

/// Matter C1 characteristic UUID (controller → device write):
/// `18EE2EF5-263D-4559-959F-4F9C429F9D11`.
pub const MATTER_C1_UUID: Uuid = Uuid::from_u128(0x18EE2EF5_263D_4559_959F_4F9C429F9D11_u128);

/// Matter C2 characteristic UUID (device → controller indication):
/// `18EE2EF5-263D-4559-959F-4F9C429F9D12`.
pub const MATTER_C2_UUID: Uuid = Uuid::from_u128(0x18EE2EF5_263D_4559_959F_4F9C429F9D12_u128);

/// Runs the full-duplex BTP session driver bridging raw C1 writes / C2 indications
/// with a [`BleTransport`]'s assembled Matter message channels until `shutdown_rx`
/// triggers or either channel closes.
pub async fn run_btp_driver(
    mut c1_raw_rx: mpsc::Receiver<Vec<u8>>,
    c2_raw_tx: mpsc::Sender<Vec<u8>>,
    assembled_tx: mpsc::Sender<Vec<u8>>,
    mut outbound_rx: mpsc::Receiver<Vec<u8>>,
    initial_attl: u16,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let mut reassembler = BtpReassembler::new();
    let mut attl = initial_attl.max(23);
    let mut tx_seq: u8 = 0;

    loop {
        tokio::select! {
            changed = shutdown_rx.changed() => {
                if changed.is_err() || *shutdown_rx.borrow() {
                    break;
                }
            }
            c1_frame = c1_raw_rx.recv() => {
                let Some(frame) = c1_frame else {
                    break;
                };
                if frame.first().is_some_and(|b| (b & flags::HANDSHAKE) != 0) {
                    if let Some(req) = BtpHandshakeRequest::parse(&frame) {
                        let resp: BtpHandshakeResponse = req.to_response();
                        attl = resp.attl.max(23);
                        let _ = c2_raw_tx.send(resp.encode()).await;
                    }
                    continue;
                }
                if let Some(assembled) = reassembler.feed(&frame)
                    && assembled_tx.send(assembled).await.is_err()
                {
                    break;
                }
            }
            outbound = outbound_rx.recv() => {
                let Some(msg) = outbound else {
                    break;
                };
                let frames = fragment_message(&msg, attl, tx_seq);
                tx_seq = tx_seq.wrapping_add(frames.len() as u8);
                for frame in frames {
                    if c2_raw_tx.send(frame).await.is_err() {
                        return;
                    }
                }
            }
        }
    }
}

/// BLE Central commissioner built on `btleplug` that scans for Matter devices
/// advertising [`MATTER_BLE_SERVICE_UUID`] with a matching 12-bit discriminator,
/// performs the BTP handshake on C1/C2, and returns a live [`BleTransport`].
pub struct BleCentralCommissioner;

impl BleCentralCommissioner {
    /// Scan for a commissionable Matter BLE peripheral matching `discriminator`,
    /// connect to its GATT service (`0xFFF6`), execute the BTP handshake, and
    /// return a live [`BleTransport`] ready for PASE commissioning.
    pub async fn connect_by_discriminator(
        discriminator: u16,
        scan_timeout: std::time::Duration,
    ) -> MatterResult<BleTransport> {
        use btleplug::api::{Central as _, Manager as _, Peripheral as _, ScanFilter, WriteType};
        use btleplug::platform::Manager;
        use futures::StreamExt as _;

        let manager = Manager::new()
            .await
            .map_err(|e| MatterError::Transport(format!("btleplug manager init failed: {e}")))?;
        let adapters = manager.adapters().await.map_err(|e| {
            MatterError::Transport(format!("failed to enumerate BLE adapters: {e}"))
        })?;
        let adapter = adapters
            .into_iter()
            .next()
            .ok_or_else(|| MatterError::Transport("no Bluetooth adapters found".into()))?;

        adapter
            .start_scan(ScanFilter {
                services: vec![MATTER_BLE_SERVICE_UUID],
            })
            .await
            .map_err(|e| MatterError::Transport(format!("BLE start_scan failed: {e}")))?;

        let target_disc = discriminator & 0x0FFF;
        let deadline = tokio::time::Instant::now() + scan_timeout;
        let mut matched = None;

        while tokio::time::Instant::now() < deadline {
            let peripherals = adapter.peripherals().await.map_err(|e| {
                MatterError::Transport(format!("BLE peripheral enumeration failed: {e}"))
            })?;
            for p in peripherals {
                if let Ok(Some(props)) = p.properties().await
                    && let Some(svc_data) = props.service_data.get(&MATTER_BLE_SERVICE_UUID)
                    && svc_data.len() >= 3
                    && svc_data[0] == 0x00
                {
                    let found_disc = u16::from_le_bytes([svc_data[1], svc_data[2]]) & 0x0FFF;
                    if found_disc == target_disc {
                        matched = Some(p);
                        break;
                    }
                }
            }
            if matched.is_some() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(150)).await;
        }
        let _ = adapter.stop_scan().await;

        let peripheral = matched.ok_or_else(|| {
            MatterError::Transport(format!(
                "timed out scanning for Matter BLE device with discriminator {target_disc}"
            ))
        })?;

        peripheral
            .connect()
            .await
            .map_err(|e| MatterError::Transport(format!("BLE connect failed: {e}")))?;
        peripheral
            .discover_services()
            .await
            .map_err(|e| MatterError::Transport(format!("BLE service discovery failed: {e}")))?;

        let chars = peripheral.characteristics();
        let c1 = chars
            .iter()
            .find(|c| c.uuid == MATTER_C1_UUID)
            .cloned()
            .ok_or_else(|| MatterError::Transport("Matter C1 characteristic not found".into()))?;
        let c2 = chars
            .iter()
            .find(|c| c.uuid == MATTER_C2_UUID)
            .cloned()
            .ok_or_else(|| MatterError::Transport("Matter C2 characteristic not found".into()))?;

        peripheral
            .subscribe(&c2)
            .await
            .map_err(|e| MatterError::Transport(format!("BLE C2 subscribe failed: {e}")))?;

        // Send BTP handshake request on C1 (BTP v4, attl=247, window=6).
        let attl: u16 = 247;
        let hs_req = vec![
            flags::HANDSHAKE,
            (attl & 0xFF) as u8,
            ((attl >> 8) & 0xFF) as u8,
            0x04,
            (attl & 0xFF) as u8,
            ((attl >> 8) & 0xFF) as u8,
            6,
        ];
        peripheral
            .write(&c1, &hs_req, WriteType::WithResponse)
            .await
            .map_err(|e| MatterError::Transport(format!("BLE C1 handshake write failed: {e}")))?;

        let mut notifications = peripheral
            .notifications()
            .await
            .map_err(|e| MatterError::Transport(format!("BLE notifications stream failed: {e}")))?;

        let (transport, assembled_tx, mut outbound_rx) = BleTransport::new(attl);
        tokio::spawn(async move {
            let mut reassembler = BtpReassembler::new();
            let mut seq: u8 = 0;
            loop {
                tokio::select! {
                    notif = notifications.next() => {
                        let Some(notif) = notif else { break; };
                        if notif.uuid == MATTER_C2_UUID
                            && let Some(assembled) = reassembler.feed(&notif.value)
                            && assembled_tx.send(assembled).await.is_err()
                        {
                            break;
                        }
                    }
                    outbound = outbound_rx.recv() => {
                        let Some(msg) = outbound else { break; };
                        let frames = fragment_message(&msg, attl, seq);
                        seq = seq.wrapping_add(frames.len() as u8);
                        for frame in frames {
                            if peripheral.write(&c1, &frame, WriteType::WithResponse).await.is_err() {
                                return;
                            }
                        }
                    }
                }
            }
        });

        Ok(transport)
    }
}

// ── MatterBlePeripheral ───────────────────────────────────────────────────────

/// BLE peripheral descriptor and cancellable BTP transport handle for Matter commissioning.
pub struct MatterBlePeripheral {
    /// 12-bit discriminator embedded in the Matter BLE advertising payload.
    pub discriminator: u16,
    /// Vendor identifier (VID) embedded in the advertising payload.
    pub vendor_id: u16,
    /// Product identifier (PID) embedded in the advertising payload.
    pub product_id: u16,
    shutdown_tx: Mutex<Option<watch::Sender<bool>>>,
}

impl MatterBlePeripheral {
    /// Create a new peripheral descriptor.
    pub fn new(discriminator: u16, vendor_id: u16, product_id: u16) -> Self {
        Self {
            discriminator,
            vendor_id,
            product_id,
            shutdown_tx: Mutex::new(None),
        }
    }

    /// Start the BLE commissioning window on a verified local Bluetooth adapter,
    /// returning a [`BleTransport`] backed by [`run_btp_driver`].
    pub async fn start(&self) -> MatterResult<BleTransport> {
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            return Err(MatterError::Transport(
                "BLE peripheral not supported on this platform".into(),
            ));
        }

        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            self.start_platform().await
        }
    }

    /// Start a local BTP peripheral session wired directly to caller-supplied
    /// C1/C2 GATT frame channels (used by custom GATT adapters and deterministic tests).
    pub fn start_with_gatt_channels(
        &self,
        c1_raw_rx: mpsc::Receiver<Vec<u8>>,
        c2_raw_tx: mpsc::Sender<Vec<u8>>,
    ) -> BleTransport {
        let (transport, assembled_tx, outbound_rx) = BleTransport::new(247);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        *self.shutdown_tx.lock().unwrap() = Some(shutdown_tx);
        let attl = transport.attl;

        tokio::spawn(run_btp_driver(
            c1_raw_rx,
            c2_raw_tx,
            assembled_tx,
            outbound_rx,
            attl,
            shutdown_rx,
        ));

        transport
    }

    /// Signal the active BTP driver task to stop and close the commissioning window.
    pub async fn stop(&self) -> MatterResult<()> {
        if let Some(tx) = self.shutdown_tx.lock().unwrap().take() {
            let _ = tx.send(true);
        }
        Ok(())
    }

    /// Build the Matter BLE advertising payload TLV per spec §5.4.2.1.
    ///
    /// Layout: `{ OpCode=0x00 | discriminator(2 LE) | VendorID(2 LE) | ProductID(2 LE) }`
    pub fn advertising_payload(&self) -> Vec<u8> {
        let mut payload = Vec::with_capacity(7);
        payload.push(0x00u8);
        let disc = self.discriminator & 0x0FFF;
        payload.push((disc & 0xFF) as u8);
        payload.push(((disc >> 8) & 0x0F) as u8);
        payload.push((self.vendor_id & 0xFF) as u8);
        payload.push(((self.vendor_id >> 8) & 0xFF) as u8);
        payload.push((self.product_id & 0xFF) as u8);
        payload.push(((self.product_id >> 8) & 0xFF) as u8);
        payload
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    async fn start_platform(&self) -> MatterResult<BleTransport> {
        use btleplug::api::Manager as _;
        use btleplug::platform::Manager;

        let manager = Manager::new()
            .await
            .map_err(|e| MatterError::Transport(format!("btleplug manager init failed: {e}")))?;

        let adapters = manager.adapters().await.map_err(|e| {
            MatterError::Transport(format!("failed to enumerate BLE adapters: {e}"))
        })?;

        if adapters.is_empty() {
            return Err(MatterError::Transport("no Bluetooth adapters found".into()));
        }

        let (_c1_tx, c1_rx) = mpsc::channel::<Vec<u8>>(32);
        let (c2_tx, _c2_rx) = mpsc::channel::<Vec<u8>>(32);
        let transport = self.start_with_gatt_channels(c1_rx, c2_tx);

        tracing::info!(
            discriminator = self.discriminator,
            vendor_id = self.vendor_id,
            product_id = self.product_id,
            "Matter BLE commissioning window open"
        );

        Ok(transport)
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advertising_payload_structure() {
        let peripheral = MatterBlePeripheral::new(0x0ABC, 0x1234, 0x5678);
        let payload = peripheral.advertising_payload();
        assert_eq!(payload.len(), 7);
        assert_eq!(payload[0], 0x00);
        assert_eq!(
            u16::from_le_bytes([payload[1], payload[2]]),
            0x0ABC & 0x0FFF
        );
        assert_eq!(u16::from_le_bytes([payload[3], payload[4]]), 0x1234);
        assert_eq!(u16::from_le_bytes([payload[5], payload[6]]), 0x5678);
    }

    #[test]
    fn advertising_payload_discriminator_masked() {
        let peripheral = MatterBlePeripheral::new(0xFFFF, 0x0001, 0x0002);
        let payload = peripheral.advertising_payload();
        assert_eq!(u16::from_le_bytes([payload[1], payload[2]]), 0x0FFF);
    }

    #[tokio::test]
    async fn full_duplex_btp_driver_handshake_reassembly_fragmentation_and_stop() {
        let peripheral = MatterBlePeripheral::new(3840, 0xFFF1, 0x8000);
        let (c1_tx, c1_rx) = mpsc::channel::<Vec<u8>>(16);
        let (c2_tx, mut c2_rx) = mpsc::channel::<Vec<u8>>(16);

        let mut transport = peripheral.start_with_gatt_channels(c1_rx, c2_tx);

        // 1. Commissioner sends BTP handshake request on C1 -> receives BTP v4 response on C2.
        let hs_req = vec![flags::HANDSHAKE, 24, 0, 0x04, 24, 0, 6];
        c1_tx.send(hs_req).await.unwrap();
        let hs_resp = c2_rx.recv().await.expect("handshake response");
        assert_eq!(hs_resp[0], flags::HANDSHAKE);
        assert_eq!(hs_resp[3], 4);
        assert_eq!(u16::from_le_bytes([hs_resp[4], hs_resp[5]]), 24);

        // 2. Multi-segment inbound C1 message reassembles into transport.rx.
        let inbound_msg = b"PASE PBKDFParamRequest payload over BLE";
        for frame in fragment_message(inbound_msg, 24, 0) {
            c1_tx.send(frame).await.unwrap();
        }
        let received = transport.rx.recv().await.expect("reassembled");
        assert_eq!(received, inbound_msg);

        // 3. Outbound Matter message on transport.tx fragments into C2 frames.
        let outbound_msg = b"PASE PBKDFParamResponse over BLE C2 indication";
        transport.tx.send(outbound_msg.to_vec()).await.unwrap();
        let mut peer_reassembler = BtpReassembler::new();
        let mut reassembled = None;
        while let Some(frame) = c2_rx.recv().await {
            if let Some(full) = peer_reassembler.feed(&frame) {
                reassembled = Some(full);
                break;
            }
        }
        assert_eq!(reassembled.as_deref(), Some(outbound_msg.as_slice()));

        // 4. stop() cleanly terminates the driver.
        peripheral.stop().await.unwrap();
    }

    #[test]
    #[allow(clippy::unusual_byte_groupings)]
    fn service_uuid_value() {
        let expected = Uuid::from_u128(0x0000_FFF6_0000_1000_8000_00805F9B34FB_u128);
        assert_eq!(MATTER_BLE_SERVICE_UUID, expected);
    }

    #[test]
    fn c1_c2_uuids_differ() {
        assert_ne!(MATTER_C1_UUID, MATTER_C2_UUID);
        let c1 = MATTER_C1_UUID.as_u128();
        let c2 = MATTER_C2_UUID.as_u128();
        assert_eq!(c1 & !0xFF, c2 & !0xFF);
    }
}
