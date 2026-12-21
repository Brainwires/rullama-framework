# rullama-homeauto

Protocol-agnostic home automation stack for the `rullama-framework` and Brainwires Terminal Fabric:

- **Matter 1.3 (`matter`, `matter-ble`)**: PASE/CASE secure channels, Interaction Model (`Read`, `Write`, `Invoke`, live `Subscribe` event/attribute push), `NetworkCommissioning` cluster writes & commands, and Matter BLE Transport Protocol (BTP) commissioning (`btleplug` Central + full-duplex BTP framing).
- **Zigbee 3.0 (`zigbee`)**: Silicon Labs EZSP and TI Z-Stack ZNP coordinators with full ZCL value-type encoding/decoding across all `AttributeValue` variants.
- **Z-Wave (`zwave`)**: Serial API (ZAPI) controller.
- **Thread (`thread`)**: OpenThread Border Router (OTBR) REST client.
- **Semantic UI & Agent Tool Bridge (`bridge`)**: Auto-maps `HomeDevice` / `Capability` onto tool JSON schemas and theme-independent Semantic UI widget descriptors with `HardwareStepUp` enforcement on `Capability::Lock`.
