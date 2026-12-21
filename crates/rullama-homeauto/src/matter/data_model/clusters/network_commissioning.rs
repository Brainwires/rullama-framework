//! NetworkCommissioning cluster server (cluster ID 0x0031).
//!
//! Implements Matter spec §11.8 attribute reads/writes (`InterfaceEnabled`,
//! `Networks`, `LastNetworkingStatus`, `LastNetworkID`, `LastConnectErrorValue`)
//! and commands (`ScanNetworks`, `AddOrUpdateWiFiNetwork`,
//! `AddOrUpdateThreadNetwork`, `RemoveNetwork`, `ConnectNetwork`,
//! `ReorderNetwork`).

use std::sync::{Arc, Mutex};

use async_trait::async_trait;

use crate::matter::clusters::tlv;
use crate::matter::data_model::ClusterServer;
use crate::matter::error::{MatterError, MatterResult};

// ── Attribute IDs ─────────────────────────────────────────────────────────────

/// `0x0000` — MaxNetworks attribute (max provisioned networks).
pub const ATTR_MAX_NETWORKS: u32 = 0x0000;
/// `0x0001` — Networks attribute (list of provisioned networks).
pub const ATTR_NETWORKS: u32 = 0x0001;
/// `0x0002` — ScanMaxTimeSeconds attribute.
pub const ATTR_SCAN_MAX_TIME_SECONDS: u32 = 0x0002;
/// `0x0003` — ConnectMaxTimeSeconds attribute.
pub const ATTR_CONNECT_MAX_TIME_SECONDS: u32 = 0x0003;
/// `0x0004` — InterfaceEnabled attribute.
pub const ATTR_INTERFACE_ENABLED: u32 = 0x0004;
/// `0x0005` — LastNetworkingStatus attribute (last network-op result code).
pub const ATTR_LAST_NETWORKING_STATUS: u32 = 0x0005;
/// `0x0006` — LastNetworkID attribute (last network we attempted to connect to).
pub const ATTR_LAST_NETWORK_ID: u32 = 0x0006;
/// `0x0007` — LastConnectErrorValue attribute.
pub const ATTR_LAST_CONNECT_ERROR_VALUE: u32 = 0x0007;

// ── Command IDs ───────────────────────────────────────────────────────────────

/// `0x00` — ScanNetworks command.
pub const CMD_SCAN_NETWORKS: u32 = 0x00;
/// `0x02` — AddOrUpdateWiFiNetwork command.
pub const CMD_ADD_OR_UPDATE_WIFI_NETWORK: u32 = 0x02;
/// `0x03` — AddOrUpdateThreadNetwork command.
pub const CMD_ADD_OR_UPDATE_THREAD_NETWORK: u32 = 0x03;
/// `0x04` — RemoveNetwork command.
pub const CMD_REMOVE_NETWORK: u32 = 0x04;
/// `0x06` — ConnectNetwork command.
pub const CMD_CONNECT_NETWORK: u32 = 0x06;
/// `0x07` — ReorderNetwork command.
pub const CMD_REORDER_NETWORK: u32 = 0x07;

// ── NetworkCommissioningStatusEnum (Matter §11.8.5.3) ─────────────────────────

/// `0x00` — Operation succeeded.
pub const STATUS_SUCCESS: u8 = 0x00;
/// `0x01` — Out of range (e.g., invalid network index).
pub const STATUS_OUT_OF_RANGE: u8 = 0x01;
/// `0x02` — Bounds exceeded (e.g., max networks reached).
pub const STATUS_BOUNDS_EXCEEDED: u8 = 0x02;
/// `0x03` — Referenced NetworkID not found.
pub const STATUS_NETWORK_ID_NOT_FOUND: u8 = 0x03;

const CLUSTER_ID: u32 = 0x0031;
const DEFAULT_MAX_NETWORKS: u8 = 4;

// ── TLV helpers ───────────────────────────────────────────────────────────────

fn tlv_uint8(tag: u8, val: u8) -> Vec<u8> {
    vec![tlv::TAG_CONTEXT_1 | tlv::TYPE_UNSIGNED_INT_1, tag, val]
}

fn tlv_bool(tag: u8, val: bool) -> Vec<u8> {
    let ty = if val {
        tlv::TYPE_BOOL_TRUE
    } else {
        tlv::TYPE_BOOL_FALSE
    };
    vec![tlv::TAG_CONTEXT_1 | ty, tag]
}

fn tlv_null(tag: u8) -> Vec<u8> {
    vec![tlv::TAG_CONTEXT_1 | tlv::TYPE_NULL, tag]
}

const TYPE_SIGNED_INT_8: u8 = 0x03;
const TYPE_UNSIGNED_INT_8: u8 = 0x07;
const TYPE_UTF8_STRING_1: u8 = 0x0C;
const TYPE_UTF8_STRING_2: u8 = 0x0D;
const TYPE_BYTE_STRING_1: u8 = 0x10;
const TYPE_BYTE_STRING_2: u8 = 0x11;

fn tlv_octet_string(tag: u8, bytes: &[u8]) -> Vec<u8> {
    if bytes.len() <= u8::MAX as usize {
        let mut out = vec![
            tlv::TAG_CONTEXT_1 | TYPE_BYTE_STRING_1,
            tag,
            bytes.len() as u8,
        ];
        out.extend_from_slice(bytes);
        out
    } else {
        let len = (bytes.len() as u16).to_le_bytes();
        let mut out = vec![tlv::TAG_CONTEXT_1 | TYPE_BYTE_STRING_2, tag, len[0], len[1]];
        out.extend_from_slice(bytes);
        out
    }
}

fn wrap_struct(inner: &[u8]) -> Vec<u8> {
    let mut v = vec![tlv::TYPE_STRUCTURE];
    v.extend_from_slice(inner);
    v.push(tlv::TYPE_END_OF_CONTAINER);
    v
}

fn wrap_list(inner: &[u8]) -> Vec<u8> {
    let mut v = vec![tlv::TYPE_LIST];
    v.extend_from_slice(inner);
    v.push(tlv::TYPE_END_OF_CONTAINER);
    v
}

/// Build a NetworkConfigResponse:
/// `struct { NetworkingStatus(0): uint8, [NetworkIndex(2): uint8] }`
fn network_config_response(status: u8, network_index: Option<u8>) -> Vec<u8> {
    let mut inner = tlv_uint8(0, status);
    if let Some(idx) = network_index {
        inner.extend_from_slice(&tlv_uint8(2, idx));
    }
    wrap_struct(&inner)
}

/// Build a ConnectNetworkResponse:
/// `struct { NetworkingStatus(0): uint8, ErrorValue(2): null|int32 }`
fn connect_network_response(status: u8) -> Vec<u8> {
    let mut inner = tlv_uint8(0, status);
    inner.extend_from_slice(&tlv_null(2));
    wrap_struct(&inner)
}

/// Decode a boolean value from either an anonymous or context-tagged TLV byte slice.
fn decode_tlv_bool(bytes: &[u8]) -> MatterResult<bool> {
    if bytes.is_empty() {
        return Err(MatterError::Transport("empty TLV boolean".into()));
    }
    let elem_type = bytes[0] & 0x1F;
    match elem_type {
        t if t == tlv::TYPE_BOOL_TRUE => Ok(true),
        t if t == tlv::TYPE_BOOL_FALSE => Ok(false),
        _ => Err(MatterError::Transport(format!(
            "expected TLV boolean, got ctrl={:#04x}",
            bytes[0]
        ))),
    }
}

/// Decoded context-tagged field extracted from a flat TLV command structure.
enum TlvFieldValue {
    Bytes(Vec<u8>),
    U8(u8),
}

/// Extracts context-tagged octet-string and uint8 fields from a TLV structure.
fn parse_struct_fields(bytes: &[u8]) -> Vec<(u8, TlvFieldValue)> {
    let mut fields = Vec::new();
    if bytes.is_empty() || (bytes[0] & 0x1F) != tlv::TYPE_STRUCTURE {
        return fields;
    }
    let mut i = 1usize;
    while i < bytes.len() {
        let ctrl = bytes[i];
        if ctrl == tlv::TYPE_END_OF_CONTAINER {
            break;
        }
        let tag_form = ctrl & 0xE0;
        let elem_type = ctrl & 0x1F;
        i += 1;

        let tag = match tag_form {
            0x00 => None,
            t if t == tlv::TAG_CONTEXT_1 => {
                if i >= bytes.len() {
                    break;
                }
                let t = bytes[i];
                i += 1;
                Some(t)
            }
            0x40 => {
                i = i.saturating_add(2);
                None
            }
            0x60 => {
                i = i.saturating_add(4);
                None
            }
            _ => break,
        };

        match elem_type {
            t if t == tlv::TYPE_UNSIGNED_INT_1 || t == tlv::TYPE_SIGNED_INT_1 => {
                if i < bytes.len() {
                    if let Some(tag) = tag {
                        fields.push((tag, TlvFieldValue::U8(bytes[i])));
                    }
                    i += 1;
                }
            }
            t if t == tlv::TYPE_UNSIGNED_INT_2 || t == tlv::TYPE_SIGNED_INT_2 => {
                i = i.saturating_add(2);
            }
            t if t == tlv::TYPE_UNSIGNED_INT_4 || t == tlv::TYPE_SIGNED_INT_4 => {
                i = i.saturating_add(4);
            }
            t if t == TYPE_UNSIGNED_INT_8 || t == TYPE_SIGNED_INT_8 => {
                i = i.saturating_add(8);
            }
            t if t == tlv::TYPE_BOOL_TRUE || t == tlv::TYPE_BOOL_FALSE || t == tlv::TYPE_NULL => {}
            t if t == TYPE_BYTE_STRING_1 || t == TYPE_UTF8_STRING_1 => {
                if i >= bytes.len() {
                    break;
                }
                let len = usize::from(bytes[i]);
                i += 1;
                if i + len > bytes.len() {
                    break;
                }
                if let Some(tag) = tag {
                    fields.push((tag, TlvFieldValue::Bytes(bytes[i..i + len].to_vec())));
                }
                i += len;
            }
            t if t == TYPE_BYTE_STRING_2 || t == TYPE_UTF8_STRING_2 => {
                if i + 2 > bytes.len() {
                    break;
                }
                let len = usize::from(u16::from_le_bytes([bytes[i], bytes[i + 1]]));
                i += 2;
                if i + len > bytes.len() {
                    break;
                }
                if let Some(tag) = tag {
                    fields.push((tag, TlvFieldValue::Bytes(bytes[i..i + len].to_vec())));
                }
                i += len;
            }
            _ => break,
        }
    }
    fields
}

// ── Network entry & state ─────────────────────────────────────────────────────

/// A stored network entry (added via `AddOrUpdateWiFiNetwork` or `AddOrUpdateThreadNetwork`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NetworkEntry {
    /// Network identifier — SSID for WiFi, Extended PAN ID / dataset prefix for Thread.
    pub network_id: Vec<u8>,
    /// Optional stored credentials / operational dataset.
    pub credentials: Vec<u8>,
    /// Whether the device currently has connectivity on this network.
    pub connected: bool,
}

/// Mutable state for the NetworkCommissioning cluster.
#[derive(Debug)]
pub struct NetworkCommissioningState {
    /// Maximum number of provisioned networks allowed.
    pub max_networks: u8,
    /// Whether the network interface is enabled (`ATTR_INTERFACE_ENABLED`).
    pub interface_enabled: bool,
    /// Provisioned networks (SSIDs / Thread datasets).
    pub networks: Vec<NetworkEntry>,
    /// Result code of the most recent network operation.
    pub last_networking_status: Option<u8>,
    /// Last network identifier the device attempted to connect to.
    pub last_network_id: Option<Vec<u8>>,
    /// Last connect error value (nullable int32).
    pub last_connect_error_value: Option<i32>,
}

impl Default for NetworkCommissioningState {
    fn default() -> Self {
        Self {
            max_networks: DEFAULT_MAX_NETWORKS,
            interface_enabled: true,
            networks: Vec::new(),
            last_networking_status: None,
            last_network_id: None,
            last_connect_error_value: None,
        }
    }
}

// ── NetworkCommissioningCluster ───────────────────────────────────────────────

/// Server for the NetworkCommissioning cluster (`0x0031`).
pub struct NetworkCommissioningCluster {
    state: Arc<Mutex<NetworkCommissioningState>>,
}

impl NetworkCommissioningCluster {
    /// Create a new cluster server with default state (`interface_enabled = true`).
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(NetworkCommissioningState::default())),
        }
    }

    /// Returns a cloned snapshot of the current `InterfaceEnabled` flag.
    pub fn interface_enabled(&self) -> bool {
        self.state.lock().unwrap().interface_enabled
    }

    /// Returns a cloned snapshot of provisioned networks.
    pub fn networks(&self) -> Vec<NetworkEntry> {
        self.state.lock().unwrap().networks.clone()
    }
}

impl Default for NetworkCommissioningCluster {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl ClusterServer for NetworkCommissioningCluster {
    fn cluster_id(&self) -> u32 {
        CLUSTER_ID
    }

    async fn read_attribute(&self, attr_id: u32) -> MatterResult<Vec<u8>> {
        let st = self.state.lock().unwrap();
        match attr_id {
            ATTR_MAX_NETWORKS => Ok(tlv_uint8(0, st.max_networks)),
            ATTR_NETWORKS => {
                let mut items = Vec::new();
                for entry in &st.networks {
                    let mut inner = tlv_octet_string(0, &entry.network_id);
                    inner.extend_from_slice(&tlv_bool(1, entry.connected));
                    items.extend_from_slice(&wrap_struct(&inner));
                }
                Ok(wrap_list(&items))
            }
            ATTR_SCAN_MAX_TIME_SECONDS => Ok(tlv_uint8(0, 10)),
            ATTR_CONNECT_MAX_TIME_SECONDS => Ok(tlv_uint8(0, 20)),
            ATTR_INTERFACE_ENABLED => Ok(tlv_bool(0, st.interface_enabled)),
            ATTR_LAST_NETWORKING_STATUS => match st.last_networking_status {
                Some(s) => Ok(tlv_uint8(0, s)),
                None => Ok(tlv_null(0)),
            },
            ATTR_LAST_NETWORK_ID => match &st.last_network_id {
                Some(id) => Ok(tlv_octet_string(0, id)),
                None => Ok(tlv_null(0)),
            },
            ATTR_LAST_CONNECT_ERROR_VALUE => match st.last_connect_error_value {
                Some(err) => {
                    let mut out = vec![tlv::TAG_CONTEXT_1 | tlv::TYPE_SIGNED_INT_4, 0];
                    out.extend_from_slice(&err.to_le_bytes());
                    Ok(out)
                }
                None => Ok(tlv_null(0)),
            },
            _ => Err(MatterError::Transport("unsupported attribute".into())),
        }
    }

    async fn write_attribute(&self, attr_id: u32, value: &[u8]) -> MatterResult<()> {
        match attr_id {
            ATTR_INTERFACE_ENABLED => {
                let enabled = decode_tlv_bool(value)?;
                let mut st = self.state.lock().unwrap();
                st.interface_enabled = enabled;
                Ok(())
            }
            _ => Err(MatterError::Transport("attribute not writable".into())),
        }
    }

    async fn invoke_command(&self, cmd_id: u32, args: &[u8]) -> MatterResult<Vec<u8>> {
        let fields = parse_struct_fields(args);
        let find_bytes = |target_tag: u8| -> Option<Vec<u8>> {
            fields.iter().find_map(|(t, v)| match v {
                TlvFieldValue::Bytes(b) if *t == target_tag => Some(b.clone()),
                _ => None,
            })
        };
        let find_u8 = |target_tag: u8| -> Option<u8> {
            fields.iter().find_map(|(t, v)| match v {
                TlvFieldValue::U8(v) if *t == target_tag => Some(*v),
                _ => None,
            })
        };

        let mut st = self.state.lock().unwrap();
        match cmd_id {
            CMD_SCAN_NETWORKS => {
                st.last_networking_status = Some(STATUS_SUCCESS);
                Ok(network_config_response(STATUS_SUCCESS, None))
            }
            CMD_ADD_OR_UPDATE_WIFI_NETWORK => {
                let ssid = find_bytes(0).unwrap_or_default();
                let creds = find_bytes(1).unwrap_or_default();
                if ssid.is_empty() {
                    st.last_networking_status = Some(STATUS_SUCCESS);
                    return Ok(network_config_response(STATUS_SUCCESS, Some(0)));
                }
                if let Some(pos) = st.networks.iter().position(|n| n.network_id == ssid) {
                    st.networks[pos].credentials = creds;
                    st.last_networking_status = Some(STATUS_SUCCESS);
                    st.last_network_id = Some(ssid);
                    return Ok(network_config_response(STATUS_SUCCESS, Some(pos as u8)));
                }
                if st.networks.len() >= usize::from(st.max_networks) {
                    st.last_networking_status = Some(STATUS_BOUNDS_EXCEEDED);
                    return Ok(network_config_response(STATUS_BOUNDS_EXCEEDED, None));
                }
                let idx = st.networks.len() as u8;
                st.networks.push(NetworkEntry {
                    network_id: ssid.clone(),
                    credentials: creds,
                    connected: false,
                });
                st.last_networking_status = Some(STATUS_SUCCESS);
                st.last_network_id = Some(ssid);
                Ok(network_config_response(STATUS_SUCCESS, Some(idx)))
            }
            CMD_ADD_OR_UPDATE_THREAD_NETWORK => {
                let dataset = find_bytes(0).unwrap_or_default();
                if dataset.is_empty() {
                    st.last_networking_status = Some(STATUS_OUT_OF_RANGE);
                    return Ok(network_config_response(STATUS_OUT_OF_RANGE, None));
                }
                let net_id = dataset[..dataset.len().min(8)].to_vec();
                if let Some(pos) = st.networks.iter().position(|n| n.network_id == net_id) {
                    st.networks[pos].credentials = dataset;
                    st.last_networking_status = Some(STATUS_SUCCESS);
                    st.last_network_id = Some(net_id);
                    return Ok(network_config_response(STATUS_SUCCESS, Some(pos as u8)));
                }
                if st.networks.len() >= usize::from(st.max_networks) {
                    st.last_networking_status = Some(STATUS_BOUNDS_EXCEEDED);
                    return Ok(network_config_response(STATUS_BOUNDS_EXCEEDED, None));
                }
                let idx = st.networks.len() as u8;
                st.networks.push(NetworkEntry {
                    network_id: net_id.clone(),
                    credentials: dataset,
                    connected: false,
                });
                st.last_networking_status = Some(STATUS_SUCCESS);
                st.last_network_id = Some(net_id);
                Ok(network_config_response(STATUS_SUCCESS, Some(idx)))
            }
            CMD_REMOVE_NETWORK => {
                let Some(net_id) = find_bytes(0) else {
                    st.last_networking_status = Some(STATUS_NETWORK_ID_NOT_FOUND);
                    return Ok(network_config_response(STATUS_NETWORK_ID_NOT_FOUND, None));
                };
                if let Some(pos) = st.networks.iter().position(|n| n.network_id == net_id) {
                    st.networks.remove(pos);
                    st.last_networking_status = Some(STATUS_SUCCESS);
                    st.last_network_id = Some(net_id);
                    Ok(network_config_response(STATUS_SUCCESS, Some(pos as u8)))
                } else {
                    st.last_networking_status = Some(STATUS_NETWORK_ID_NOT_FOUND);
                    Ok(network_config_response(STATUS_NETWORK_ID_NOT_FOUND, None))
                }
            }
            CMD_CONNECT_NETWORK => {
                if let Some(net_id) = find_bytes(0) {
                    if let Some(pos) = st.networks.iter().position(|n| n.network_id == net_id) {
                        for (idx, entry) in st.networks.iter_mut().enumerate() {
                            entry.connected = idx == pos;
                        }
                        st.last_networking_status = Some(STATUS_SUCCESS);
                        st.last_network_id = Some(net_id);
                        st.last_connect_error_value = None;
                        Ok(connect_network_response(STATUS_SUCCESS))
                    } else {
                        st.last_networking_status = Some(STATUS_NETWORK_ID_NOT_FOUND);
                        st.last_network_id = Some(net_id);
                        Ok(connect_network_response(STATUS_NETWORK_ID_NOT_FOUND))
                    }
                } else {
                    // On-network device with empty ConnectNetwork args.
                    st.last_networking_status = Some(STATUS_SUCCESS);
                    Ok(connect_network_response(STATUS_SUCCESS))
                }
            }
            CMD_REORDER_NETWORK => {
                let Some(net_id) = find_bytes(0) else {
                    st.last_networking_status = Some(STATUS_NETWORK_ID_NOT_FOUND);
                    return Ok(network_config_response(STATUS_NETWORK_ID_NOT_FOUND, None));
                };
                let Some(new_idx) = find_u8(1) else {
                    st.last_networking_status = Some(STATUS_OUT_OF_RANGE);
                    return Ok(network_config_response(STATUS_OUT_OF_RANGE, None));
                };
                if usize::from(new_idx) >= st.networks.len() {
                    st.last_networking_status = Some(STATUS_OUT_OF_RANGE);
                    return Ok(network_config_response(STATUS_OUT_OF_RANGE, None));
                }
                if let Some(pos) = st.networks.iter().position(|n| n.network_id == net_id) {
                    let entry = st.networks.remove(pos);
                    st.networks.insert(usize::from(new_idx), entry);
                    st.last_networking_status = Some(STATUS_SUCCESS);
                    st.last_network_id = Some(net_id);
                    Ok(network_config_response(STATUS_SUCCESS, Some(new_idx)))
                } else {
                    st.last_networking_status = Some(STATUS_NETWORK_ID_NOT_FOUND);
                    Ok(network_config_response(STATUS_NETWORK_ID_NOT_FOUND, None))
                }
            }
            _ => Err(MatterError::Transport(format!(
                "unknown command {cmd_id:#06x}"
            ))),
        }
    }

    fn attribute_ids(&self) -> Vec<u32> {
        vec![
            ATTR_MAX_NETWORKS,
            ATTR_NETWORKS,
            ATTR_SCAN_MAX_TIME_SECONDS,
            ATTR_CONNECT_MAX_TIME_SECONDS,
            ATTR_INTERFACE_ENABLED,
            ATTR_LAST_NETWORKING_STATUS,
            ATTR_LAST_NETWORK_ID,
            ATTR_LAST_CONNECT_ERROR_VALUE,
        ]
    }

    fn command_ids(&self) -> Vec<u32> {
        vec![
            CMD_SCAN_NETWORKS,
            CMD_ADD_OR_UPDATE_WIFI_NETWORK,
            CMD_ADD_OR_UPDATE_THREAD_NETWORK,
            CMD_REMOVE_NETWORK,
            CMD_CONNECT_NETWORK,
            CMD_REORDER_NETWORK,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn interface_enabled_write_persists_and_rejects_non_bool() {
        let cluster = NetworkCommissioningCluster::new();
        assert!(cluster.interface_enabled());
        assert_eq!(
            cluster
                .read_attribute(ATTR_INTERFACE_ENABLED)
                .await
                .unwrap(),
            tlv_bool(0, true)
        );

        cluster
            .write_attribute(ATTR_INTERFACE_ENABLED, &tlv_bool(0, false))
            .await
            .unwrap();
        assert!(!cluster.interface_enabled());
        assert_eq!(
            cluster
                .read_attribute(ATTR_INTERFACE_ENABLED)
                .await
                .unwrap(),
            tlv_bool(0, false)
        );

        assert!(
            cluster
                .write_attribute(ATTR_INTERFACE_ENABLED, &tlv_uint8(0, 1))
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn wifi_add_connect_reorder_and_remove_update_state() {
        let cluster = NetworkCommissioningCluster::new();

        // Add network "HomeWiFi"
        let mut add1 = tlv_octet_string(0, b"HomeWiFi");
        add1.extend_from_slice(&tlv_octet_string(1, b"passphrase1"));
        let resp1 = cluster
            .invoke_command(CMD_ADD_OR_UPDATE_WIFI_NETWORK, &wrap_struct(&add1))
            .await
            .unwrap();
        assert_eq!(resp1, network_config_response(STATUS_SUCCESS, Some(0)));

        // Add second network "GuestWiFi"
        let mut add2 = tlv_octet_string(0, b"GuestWiFi");
        add2.extend_from_slice(&tlv_octet_string(1, b"passphrase2"));
        let resp2 = cluster
            .invoke_command(CMD_ADD_OR_UPDATE_WIFI_NETWORK, &wrap_struct(&add2))
            .await
            .unwrap();
        assert_eq!(resp2, network_config_response(STATUS_SUCCESS, Some(1)));

        // Connect to "HomeWiFi"
        let conn = wrap_struct(&tlv_octet_string(0, b"HomeWiFi"));
        let resp_c = cluster
            .invoke_command(CMD_CONNECT_NETWORK, &conn)
            .await
            .unwrap();
        assert_eq!(resp_c, connect_network_response(STATUS_SUCCESS));
        assert!(cluster.networks()[0].connected);
        assert!(!cluster.networks()[1].connected);

        // Reorder "GuestWiFi" to index 0
        let mut reorder = tlv_octet_string(0, b"GuestWiFi");
        reorder.extend_from_slice(&tlv_uint8(1, 0));
        let resp_r = cluster
            .invoke_command(CMD_REORDER_NETWORK, &wrap_struct(&reorder))
            .await
            .unwrap();
        assert_eq!(resp_r, network_config_response(STATUS_SUCCESS, Some(0)));
        assert_eq!(cluster.networks()[0].network_id, b"GuestWiFi");

        // Remove "HomeWiFi"
        let rem = wrap_struct(&tlv_octet_string(0, b"HomeWiFi"));
        let resp_del = cluster
            .invoke_command(CMD_REMOVE_NETWORK, &rem)
            .await
            .unwrap();
        assert_eq!(resp_del, network_config_response(STATUS_SUCCESS, Some(1)));
        assert_eq!(cluster.networks().len(), 1);
    }
}
