//! Pure-Rust animated 320×180 I420 AI "Face" & Telemetry HUD frame generator for WebRTC VP8.

use rtci_terminal::AssistantState;
use rtci_video::picture::{I420, I420Buffer};

/// Width of the generated WebRTC HUD stream.
pub const HUD_WIDTH: u32 = 320;
/// Height of the generated WebRTC HUD stream.
pub const HUD_HEIGHT: u32 = 180;
/// Frame rate of the generated WebRTC HUD stream.
pub const HUD_FPS: u32 = 15;

/// Renders a crisp, low-bitrate-friendly animated AI "Face" orbital waveform & status ring
/// directly into an [`I420Buffer`] for pure-Rust VP8 encoding via `rtci-video`.
pub struct HudFrameGenerator {
    frame_index: u64,
}

impl Default for HudFrameGenerator {
    fn default() -> Self {
        Self::new()
    }
}

impl HudFrameGenerator {
    /// Creates a new HUD frame generator.
    pub fn new() -> Self {
        Self { frame_index: 0 }
    }

    /// Produces the next 320×180 I420 frame reflecting `agent_state` and `door_locked`.
    pub fn next_frame(&mut self, agent_state: AssistantState, door_locked: bool) -> I420Buffer {
        self.frame_index = self.frame_index.wrapping_add(1);
        let t = (self.frame_index as f32) / (HUD_FPS as f32);

        let w = HUD_WIDTH as usize;
        let h = HUD_HEIGHT as usize;
        let mut y_plane = vec![16u8; w * h];
        let mut u_plane = vec![142u8; (w / 2) * (h / 2)];
        let mut v_plane = vec![118u8; (w / 2) * (h / 2)];

        // Choose accent chroma (U, V) from assistant turn state / security alert.
        let (accent_u, accent_v, pulse_speed, wave_amp) = if !door_locked {
            (96u8, 224u8, 6.0f32, 16.0f32) // Crimson alert when front door is unlocked
        } else {
            match agent_state {
                AssistantState::Idle => (165, 92, 1.8, 7.0), // Calm cyan-teal
                AssistantState::Listening => (185, 86, 4.5, 22.0), // Active electric cyan
                AssistantState::Thinking => (150, 175, 5.5, 14.0), // Violet thinking ring
                AssistantState::Speaking => (118, 88, 6.5, 26.0), // Bright emerald waveform
                AssistantState::AwaitingStepUp => (78, 198, 7.0, 12.0), // Amber step-up pulse
            }
        };

        let cx = (w as f32) * 0.5;
        let cy = (h as f32) * 0.5;
        let base_r = 46.0 + (t * pulse_speed).sin() * 4.5;
        let inner_r = 28.0 + (t * pulse_speed * 1.4).cos() * 3.0;

        for py in 0..h {
            let dy = (py as f32) - cy;
            let row = py * w;
            for px in 0..w {
                let dx = (px as f32) - cx;
                let dist = (dx * dx + dy * dy).sqrt();
                let angle = dy.atan2(dx);

                // Subtle telemetry scanline grid.
                let grid = if py % 24 == 0 || px % 32 == 0 {
                    26u8
                } else {
                    18u8
                };

                // Outer orbital ring with rotating bright arc.
                let ring_d = (dist - base_r).abs();
                let inner_d = (dist - inner_r).abs();
                let sweep = ((angle - t * 2.2).cos() * 0.5 + 0.5).powf(2.0);

                // Horizontal voice waveform across the center.
                let wave_y = cy
                    + (dx * 0.065 + t * 5.2).sin()
                        * (dx * 0.021 - t * 2.4).cos()
                        * wave_amp
                        * (1.0 - (dx.abs() / (w as f32 * 0.48)).min(1.0));
                let wave_d = ((py as f32) - wave_y).abs();

                let mut luma = grid;
                let mut is_accent = false;

                if ring_d < 3.0 {
                    let boost = ((1.0 - ring_d / 3.0) * (120.0 + 100.0 * sweep)) as u8;
                    luma = luma.saturating_add(boost);
                    is_accent = true;
                }
                if inner_d < 2.2 {
                    let boost = ((1.0 - inner_d / 2.2) * 155.0) as u8;
                    luma = luma.saturating_add(boost);
                    is_accent = true;
                }
                if wave_d < 2.4 && dx.abs() < 128.0 {
                    let boost = ((1.0 - wave_d / 2.4) * 210.0) as u8;
                    luma = luma.saturating_add(boost);
                    is_accent = true;
                }

                // Corner reticle ticks.
                if (px == 12 || px == w - 13) && (py < 24 || py > h - 25)
                    || (py == 12 || py == h - 13) && (px < 24 || px > w - 25)
                {
                    luma = 195;
                    is_accent = true;
                }

                y_plane[row + px] = luma.clamp(16, 235);
                if is_accent && (px & 1) == 0 && (py & 1) == 0 {
                    let ci = (py / 2) * (w / 2) + (px / 2);
                    u_plane[ci] = accent_u;
                    v_plane[ci] = accent_v;
                }
            }
        }

        I420 {
            width: HUD_WIDTH,
            height: HUD_HEIGHT,
            y: &y_plane,
            u: &u_plane,
            v: &v_plane,
            y_stride: w,
            uv_stride: w / 2,
        }
        .to_buffer()
    }
}
