//! High-level helpers for the most common Zigbee clusters.
//!
//! Each function returns the `(cluster_id, command_id, payload)` tuple ready
//! to pass to `ZigbeeCoordinator::invoke_command`, or `(cluster_id, attr_id)`
//! for attribute reads/writes. Constants match the ZCL Library Specification.

use super::super::error::{HomeAutoError, HomeAutoResult};
use super::super::types::AttributeValue;
use super::types::cluster_id;

// ── ZCL Data Type IDs (Zigbee Cluster Library Spec Table 2-10) ───────────────

/// ZCL `0x00` — No data / Null.
pub const ZCL_TYPE_NO_DATA: u8 = 0x00;
/// ZCL `0x10` — Boolean (1 byte).
pub const ZCL_TYPE_BOOL: u8 = 0x10;
/// ZCL `0x20` — Unsigned 8-bit integer.
pub const ZCL_TYPE_UINT8: u8 = 0x20;
/// ZCL `0x21` — Unsigned 16-bit integer (LE).
pub const ZCL_TYPE_UINT16: u8 = 0x21;
/// ZCL `0x23` — Unsigned 32-bit integer (LE).
pub const ZCL_TYPE_UINT32: u8 = 0x23;
/// ZCL `0x27` — Unsigned 64-bit integer (LE).
pub const ZCL_TYPE_UINT64: u8 = 0x27;
/// ZCL `0x28` — Signed 8-bit integer.
pub const ZCL_TYPE_INT8: u8 = 0x28;
/// ZCL `0x29` — Signed 16-bit integer (LE).
pub const ZCL_TYPE_INT16: u8 = 0x29;
/// ZCL `0x2B` — Signed 32-bit integer (LE).
pub const ZCL_TYPE_INT32: u8 = 0x2B;
/// ZCL `0x30` — 8-bit enumeration.
pub const ZCL_TYPE_ENUM8: u8 = 0x30;
/// ZCL `0x31` — 16-bit enumeration (LE).
pub const ZCL_TYPE_ENUM16: u8 = 0x31;
/// ZCL `0x39` — Single-precision IEEE 754 float (4 bytes LE).
pub const ZCL_TYPE_SINGLE: u8 = 0x39;
/// ZCL `0x3A` — Double-precision IEEE 754 float (8 bytes LE).
pub const ZCL_TYPE_DOUBLE: u8 = 0x3A;
/// ZCL `0x41` — Octet string (1-byte length prefix, max 254 bytes).
pub const ZCL_TYPE_OCTET_STRING: u8 = 0x41;
/// ZCL `0x42` — Character string (1-byte length prefix, max 254 bytes).
pub const ZCL_TYPE_CHAR_STRING: u8 = 0x42;
/// ZCL `0x43` — Long octet string (2-byte LE length prefix, max 65534 bytes).
pub const ZCL_TYPE_LONG_OCTET_STRING: u8 = 0x43;
/// ZCL `0x44` — Long character string (2-byte LE length prefix, max 65534 bytes).
pub const ZCL_TYPE_LONG_CHAR_STRING: u8 = 0x44;

/// Encode any [`AttributeValue`] into its ZCL `(data_type_id, little_endian_bytes)` pair per
/// ZCL Specification Table 2-10.
///
/// Strings and byte buffers up to 254 bytes use `0x42`/`0x41` (1-byte length prefix); larger
/// payloads up to 65,534 bytes automatically upgrade to `0x44`/`0x43` (2-byte LE length prefix).
pub fn encode_zcl_value(value: &AttributeValue) -> HomeAutoResult<(u8, Vec<u8>)> {
    Ok(match value {
        AttributeValue::Null => (ZCL_TYPE_NO_DATA, Vec::new()),
        AttributeValue::Bool(v) => (ZCL_TYPE_BOOL, vec![u8::from(*v)]),
        AttributeValue::U8(v) => (ZCL_TYPE_UINT8, vec![*v]),
        AttributeValue::U16(v) => (ZCL_TYPE_UINT16, v.to_le_bytes().to_vec()),
        AttributeValue::U32(v) => (ZCL_TYPE_UINT32, v.to_le_bytes().to_vec()),
        AttributeValue::U64(v) => (ZCL_TYPE_UINT64, v.to_le_bytes().to_vec()),
        AttributeValue::I8(v) => (ZCL_TYPE_INT8, vec![*v as u8]),
        AttributeValue::I16(v) => (ZCL_TYPE_INT16, v.to_le_bytes().to_vec()),
        AttributeValue::I32(v) => (ZCL_TYPE_INT32, v.to_le_bytes().to_vec()),
        AttributeValue::F32(v) => (ZCL_TYPE_SINGLE, v.to_le_bytes().to_vec()),
        AttributeValue::F64(v) => (ZCL_TYPE_DOUBLE, v.to_le_bytes().to_vec()),
        AttributeValue::String(s) => {
            let bytes = s.as_bytes();
            if bytes.len() <= 0xFE {
                let mut out = Vec::with_capacity(1 + bytes.len());
                out.push(bytes.len() as u8);
                out.extend_from_slice(bytes);
                (ZCL_TYPE_CHAR_STRING, out)
            } else if bytes.len() <= 0xFFFE {
                let mut out = Vec::with_capacity(2 + bytes.len());
                out.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
                out.extend_from_slice(bytes);
                (ZCL_TYPE_LONG_CHAR_STRING, out)
            } else {
                return Err(HomeAutoError::FrameError(format!(
                    "ZCL string length {} exceeds 65534 bytes",
                    bytes.len()
                )));
            }
        }
        AttributeValue::Bytes(b) => {
            if b.len() <= 0xFE {
                let mut out = Vec::with_capacity(1 + b.len());
                out.push(b.len() as u8);
                out.extend_from_slice(b);
                (ZCL_TYPE_OCTET_STRING, out)
            } else if b.len() <= 0xFFFE {
                let mut out = Vec::with_capacity(2 + b.len());
                out.extend_from_slice(&(b.len() as u16).to_le_bytes());
                out.extend_from_slice(b);
                (ZCL_TYPE_LONG_OCTET_STRING, out)
            } else {
                return Err(HomeAutoError::FrameError(format!(
                    "ZCL octet string length {} exceeds 65534 bytes",
                    b.len()
                )));
            }
        }
    })
}

/// Decode a ZCL attribute value from `(data_type_id, bytes)` returning `(value, bytes_consumed)`.
pub fn decode_zcl_value(data_type: u8, bytes: &[u8]) -> HomeAutoResult<(AttributeValue, usize)> {
    let need = |n: usize| -> HomeAutoResult<&[u8]> {
        bytes.get(..n).ok_or_else(|| {
            HomeAutoError::FrameError(format!(
                "ZCL type {data_type:#04x} requires {n} bytes, got {}",
                bytes.len()
            ))
        })
    };

    match data_type {
        ZCL_TYPE_NO_DATA => Ok((AttributeValue::Null, 0)),
        ZCL_TYPE_BOOL => {
            let b = need(1)?[0];
            if b == 0xFF {
                Ok((AttributeValue::Null, 1))
            } else {
                Ok((AttributeValue::Bool(b != 0), 1))
            }
        }
        ZCL_TYPE_UINT8 | ZCL_TYPE_ENUM8 | 0x18 => Ok((AttributeValue::U8(need(1)?[0]), 1)),
        ZCL_TYPE_UINT16 | ZCL_TYPE_ENUM16 | 0x19 => {
            let s = need(2)?;
            Ok((AttributeValue::U16(u16::from_le_bytes([s[0], s[1]])), 2))
        }
        ZCL_TYPE_UINT32 | 0x1B => {
            let s = need(4)?;
            Ok((
                AttributeValue::U32(u32::from_le_bytes([s[0], s[1], s[2], s[3]])),
                4,
            ))
        }
        ZCL_TYPE_UINT64 | 0x1F => {
            let s = need(8)?;
            let arr: [u8; 8] = s.try_into().unwrap();
            Ok((AttributeValue::U64(u64::from_le_bytes(arr)), 8))
        }
        ZCL_TYPE_INT8 => Ok((AttributeValue::I8(need(1)?[0] as i8), 1)),
        ZCL_TYPE_INT16 => {
            let s = need(2)?;
            Ok((AttributeValue::I16(i16::from_le_bytes([s[0], s[1]])), 2))
        }
        ZCL_TYPE_INT32 => {
            let s = need(4)?;
            Ok((
                AttributeValue::I32(i32::from_le_bytes([s[0], s[1], s[2], s[3]])),
                4,
            ))
        }
        ZCL_TYPE_SINGLE => {
            let s = need(4)?;
            Ok((
                AttributeValue::F32(f32::from_le_bytes([s[0], s[1], s[2], s[3]])),
                4,
            ))
        }
        ZCL_TYPE_DOUBLE => {
            let s = need(8)?;
            let arr: [u8; 8] = s.try_into().unwrap();
            Ok((AttributeValue::F64(f64::from_le_bytes(arr)), 8))
        }
        ZCL_TYPE_OCTET_STRING => {
            let len = need(1)?[0];
            if len == 0xFF {
                return Ok((AttributeValue::Null, 1));
            }
            let total = 1 + usize::from(len);
            let s = need(total)?;
            Ok((AttributeValue::Bytes(s[1..total].to_vec()), total))
        }
        ZCL_TYPE_CHAR_STRING => {
            let len = need(1)?[0];
            if len == 0xFF {
                return Ok((AttributeValue::Null, 1));
            }
            let total = 1 + usize::from(len);
            let s = need(total)?;
            let text = String::from_utf8_lossy(&s[1..total]).into_owned();
            Ok((AttributeValue::String(text), total))
        }
        ZCL_TYPE_LONG_OCTET_STRING => {
            let hdr = need(2)?;
            let len = u16::from_le_bytes([hdr[0], hdr[1]]);
            if len == 0xFFFF {
                return Ok((AttributeValue::Null, 2));
            }
            let total = 2 + usize::from(len);
            let s = need(total)?;
            Ok((AttributeValue::Bytes(s[2..total].to_vec()), total))
        }
        ZCL_TYPE_LONG_CHAR_STRING => {
            let hdr = need(2)?;
            let len = u16::from_le_bytes([hdr[0], hdr[1]]);
            if len == 0xFFFF {
                return Ok((AttributeValue::Null, 2));
            }
            let total = 2 + usize::from(len);
            let s = need(total)?;
            let text = String::from_utf8_lossy(&s[2..total]).into_owned();
            Ok((AttributeValue::String(text), total))
        }
        other => Err(HomeAutoError::Unsupported(format!(
            "unsupported ZCL data type {other:#04x}"
        ))),
    }
}

// ── On/Off cluster (0x0006) ──────────────────────────────────────────────────

/// `0x00` — OnOff cluster OFF command.
pub const CMD_ON_OFF_OFF: u8 = 0x00;
/// `0x01` — OnOff cluster ON command.
pub const CMD_ON_OFF_ON: u8 = 0x01;
/// `0x02` — OnOff cluster TOGGLE command.
pub const CMD_ON_OFF_TOGGLE: u8 = 0x02;

/// `0x0000` — OnOff attribute, current binary state.
pub const ATTR_ON_OFF_ON_OFF: u16 = 0x0000;

/// Returns (cluster, cmd, payload) to turn a device on or off.
pub fn on_off_command(on: bool) -> (u16, u8, Vec<u8>) {
    let cmd = if on { CMD_ON_OFF_ON } else { CMD_ON_OFF_OFF };
    (cluster_id::ON_OFF, cmd, vec![])
}

/// Returns (cluster, cmd, payload) to toggle a device.
pub fn toggle_command() -> (u16, u8, Vec<u8>) {
    (cluster_id::ON_OFF, CMD_ON_OFF_TOGGLE, vec![])
}

// ── Level Control cluster (0x0008) ───────────────────────────────────────────

/// `0x00` — Level Control Move-to-Level command.
pub const CMD_LEVEL_MOVE_TO_LEVEL: u8 = 0x00;
/// `0x04` — Level Control Move-to-Level (with OnOff) — turns fixture on if off.
pub const CMD_LEVEL_MOVE_TO_LEVEL_ON_OFF: u8 = 0x04;

/// `0x0000` — Current Level attribute (0..=254).
pub const ATTR_LEVEL_CURRENT_LEVEL: u16 = 0x0000;

/// Returns (cluster, cmd, payload) to move to a level (0–254) with a transition time
/// in tenths of a second. Pass `with_on_off = true` to also turn on if off.
pub fn move_to_level(level: u8, transition_time_ds: u16, with_on_off: bool) -> (u16, u8, Vec<u8>) {
    let cmd = if with_on_off {
        CMD_LEVEL_MOVE_TO_LEVEL_ON_OFF
    } else {
        CMD_LEVEL_MOVE_TO_LEVEL
    };
    let mut payload = vec![level];
    payload.extend_from_slice(&transition_time_ds.to_le_bytes());
    (cluster_id::LEVEL_CONTROL, cmd, payload)
}

// ── Color Control cluster (0x0300) ───────────────────────────────────────────

/// `0x06` — Color Control Move-to-Hue-and-Saturation command.
pub const CMD_COLOR_MOVE_TO_HUE_SAT: u8 = 0x06;
/// `0x0A` — Color Control Move-to-Color-Temperature command.
pub const CMD_COLOR_MOVE_TO_COLOR_TEMP: u8 = 0x0A;

/// `0x0000` — Current Hue attribute.
pub const ATTR_COLOR_CURRENT_HUE: u16 = 0x0000;
/// `0x0001` — Current Saturation attribute.
pub const ATTR_COLOR_CURRENT_SAT: u16 = 0x0001;
/// `0x0007` — Color Temperature (mireds) attribute.
pub const ATTR_COLOR_COLOR_TEMP: u16 = 0x0007;
/// `0x0008` — Color Mode attribute (HSV vs CIE vs color-temp).
pub const ATTR_COLOR_COLOR_MODE: u16 = 0x0008;

/// Returns (cluster, cmd, payload) to move to hue + saturation.
pub fn move_to_hue_sat(hue: u8, sat: u8, transition_time_ds: u16) -> (u16, u8, Vec<u8>) {
    let mut payload = vec![hue, sat];
    payload.extend_from_slice(&transition_time_ds.to_le_bytes());
    (
        cluster_id::COLOR_CONTROL,
        CMD_COLOR_MOVE_TO_HUE_SAT,
        payload,
    )
}

/// Returns (cluster, cmd, payload) to move to a color temperature in mireds (153–500 typical).
pub fn move_to_color_temp(mireds: u16, transition_time_ds: u16) -> (u16, u8, Vec<u8>) {
    let mut payload = Vec::new();
    payload.extend_from_slice(&mireds.to_le_bytes());
    payload.extend_from_slice(&transition_time_ds.to_le_bytes());
    (
        cluster_id::COLOR_CONTROL,
        CMD_COLOR_MOVE_TO_COLOR_TEMP,
        payload,
    )
}

// ── Temperature Measurement cluster (0x0402) ─────────────────────────────────

/// `0x0000` — Measured Temperature attribute (signed, 0.01°C units).
pub const ATTR_TEMP_MEASURED_VALUE: u16 = 0x0000;
/// `0x0001` — Minimum measurable temperature (0.01°C units).
pub const ATTR_TEMP_MIN_MEASURED: u16 = 0x0001;
/// `0x0002` — Maximum measurable temperature (0.01°C units).
pub const ATTR_TEMP_MAX_MEASURED: u16 = 0x0002;
/// `0x0003` — Sensor tolerance (0.01°C units).
pub const ATTR_TEMP_TOLERANCE: u16 = 0x0003;

/// Decode a raw ZCL temperature attribute value (0.01 °C units, signed) to f32 °C.
pub fn decode_temperature(raw: &AttributeValue) -> Option<f32> {
    match raw {
        AttributeValue::I16(v) => {
            if *v == i16::MIN {
                None // 0x8000 = invalid
            } else {
                Some(*v as f32 / 100.0)
            }
        }
        AttributeValue::U16(v) => Some(*v as i16 as f32 / 100.0),
        _ => None,
    }
}

// ── Humidity Measurement cluster (0x0405) ─────────────────────────────────────

/// `0x0000` — Measured Relative Humidity attribute (unsigned, 0.01% units).
pub const ATTR_HUMIDITY_MEASURED_VALUE: u16 = 0x0000;

/// Decode a raw ZCL humidity value (0.01 % units, unsigned) to f32 %.
pub fn decode_humidity(raw: &AttributeValue) -> Option<f32> {
    match raw {
        AttributeValue::U16(v) => {
            if *v > 10_000 {
                None // invalid
            } else {
                Some(*v as f32 / 100.0)
            }
        }
        _ => None,
    }
}

// ── Occupancy Sensing cluster (0x0406) ───────────────────────────────────────

/// `0x0000` — Occupancy bitmap (bit 0 = occupied).
pub const ATTR_OCCUPANCY_OCCUPANCY: u16 = 0x0000;

// ── Door Lock cluster (0x0101) ───────────────────────────────────────────────

/// `0x00` — Door Lock LOCK command.
pub const CMD_DOOR_LOCK_LOCK: u8 = 0x00;
/// `0x01` — Door Lock UNLOCK command.
pub const CMD_DOOR_LOCK_UNLOCK: u8 = 0x01;
/// `0x0000` — LockState attribute (0=not-fully-locked, 1=locked, 2=unlocked).
pub const ATTR_DOOR_LOCK_STATE: u16 = 0x0000;

/// Returns (cluster, cmd, payload) to lock or unlock a door lock.
/// Pass an optional PIN code (as ASCII bytes). May be empty if PIN not required.
pub fn door_lock_command(lock: bool, pin: &[u8]) -> (u16, u8, Vec<u8>) {
    let cmd = if lock {
        CMD_DOOR_LOCK_LOCK
    } else {
        CMD_DOOR_LOCK_UNLOCK
    };
    // ZCL door lock command payload: PIN code string (length-prefixed octet string)
    let mut payload = vec![pin.len() as u8];
    payload.extend_from_slice(pin);
    (cluster_id::DOOR_LOCK, cmd, payload)
}

// ── IAS Zone cluster (0x0500) ────────────────────────────────────────────────

/// `0x0002` — ZoneStatus bitmap (alarm / tamper / battery / etc.).
pub const ATTR_IAS_ZONE_STATUS: u16 = 0x0002;
/// `0x0001` — ZoneType attribute (see `IAS_ZONE_TYPE_*`).
pub const ATTR_IAS_ZONE_TYPE: u16 = 0x0001;

/// IAS zone type: door / window contact (`0x0015`).
pub const IAS_ZONE_TYPE_CONTACT: u16 = 0x0015;
/// IAS zone type: motion / PIR (`0x000D`).
pub const IAS_ZONE_TYPE_MOTION: u16 = 0x000D;
/// IAS zone type: smoke detector (`0x0028`).
pub const IAS_ZONE_TYPE_SMOKE: u16 = 0x0028;
/// IAS zone type: carbon-monoxide sensor (`0x002B`).
pub const IAS_ZONE_TYPE_CO: u16 = 0x002B;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn on_off_command_on() {
        let (cl, cmd, payload) = on_off_command(true);
        assert_eq!(cl, cluster_id::ON_OFF);
        assert_eq!(cmd, CMD_ON_OFF_ON);
        assert!(payload.is_empty());
    }

    #[test]
    fn on_off_command_off() {
        let (cl, cmd, payload) = on_off_command(false);
        assert_eq!(cl, cluster_id::ON_OFF);
        assert_eq!(cmd, CMD_ON_OFF_OFF);
        assert!(payload.is_empty());
    }

    #[test]
    fn toggle_command_correct() {
        let (cl, cmd, _) = toggle_command();
        assert_eq!(cl, cluster_id::ON_OFF);
        assert_eq!(cmd, CMD_ON_OFF_TOGGLE);
    }

    #[test]
    fn move_to_level_payload() {
        let (cl, cmd, payload) = move_to_level(127, 10, false);
        assert_eq!(cl, cluster_id::LEVEL_CONTROL);
        assert_eq!(cmd, CMD_LEVEL_MOVE_TO_LEVEL);
        assert_eq!(payload, vec![127, 10, 0]);
    }

    #[test]
    fn move_to_level_with_on_off() {
        let (_, cmd, _) = move_to_level(200, 5, true);
        assert_eq!(cmd, CMD_LEVEL_MOVE_TO_LEVEL_ON_OFF);
    }

    #[test]
    fn decode_temperature_valid() {
        // 2350 = 23.50°C
        assert_eq!(decode_temperature(&AttributeValue::I16(2350)), Some(23.5));
    }

    #[test]
    fn decode_temperature_invalid() {
        assert_eq!(decode_temperature(&AttributeValue::I16(i16::MIN)), None);
    }

    #[test]
    fn decode_humidity_valid() {
        // 4500 = 45.00%
        assert_eq!(decode_humidity(&AttributeValue::U16(4500)), Some(45.0));
    }

    #[test]
    fn decode_humidity_out_of_range() {
        assert_eq!(decode_humidity(&AttributeValue::U16(10_001)), None);
    }

    #[test]
    fn door_lock_lock_no_pin() {
        let (cl, cmd, payload) = door_lock_command(true, &[]);
        assert_eq!(cl, cluster_id::DOOR_LOCK);
        assert_eq!(cmd, CMD_DOOR_LOCK_LOCK);
        assert_eq!(payload, vec![0x00]); // length = 0
    }

    #[test]
    fn move_to_color_temp_payload() {
        let (cl, cmd, payload) = move_to_color_temp(300, 20);
        assert_eq!(cl, cluster_id::COLOR_CONTROL);
        assert_eq!(cmd, CMD_COLOR_MOVE_TO_COLOR_TEMP);
        // mireds 300 LE + transition 20 LE
        assert_eq!(payload, vec![0x2C, 0x01, 0x14, 0x00]);
    }

    #[test]
    fn zcl_value_round_trips_every_attribute_variant_and_long_strings() {
        let cases = vec![
            AttributeValue::Null,
            AttributeValue::Bool(true),
            AttributeValue::Bool(false),
            AttributeValue::U8(42),
            AttributeValue::U16(51234),
            AttributeValue::U32(0xDEAD_BEEF),
            AttributeValue::U64(0x0123_4567_89AB_CDEF),
            AttributeValue::I8(-12),
            AttributeValue::I16(-2350),
            AttributeValue::I32(-999_111),
            AttributeValue::F32(72.5),
            AttributeValue::F64(std::f64::consts::PI),
            AttributeValue::String("Living Room".to_owned()),
            AttributeValue::String("x".repeat(300)),
            AttributeValue::Bytes(vec![1, 2, 3, 4]),
            AttributeValue::Bytes(vec![0xAB; 300]),
        ];

        for expected in cases {
            let (ty, encoded) = encode_zcl_value(&expected).expect("encode");
            let (decoded, consumed) = decode_zcl_value(ty, &encoded).expect("decode");
            assert_eq!(consumed, encoded.len());
            assert_eq!(decoded, expected);
        }
    }
}
