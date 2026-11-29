use std::collections::HashSet;

use gilrs::{Axis, Button, Gilrs};
use glam::{Quat, Vec3};
use winit::keyboard::KeyCode;

use crate::types::{CameraPose, FrameUniforms, NEURAL_H, NEURAL_W};

pub struct CameraAction {
    pub toggle_fullscreen: bool,
    pub toggle_split: bool,
    pub cycle_style: bool,
    pub cycle_view: bool,
}

pub struct CameraRig {
    pub pos: Vec3,
    pub vel: Vec3,
    /// Full 6-DOF camera orientation (Soluble-style yaw + pitch + roll)
    pub rot: Quat,
    pub fov_deg: f32,
    pub sim_time: f32,
    pub cruise_time: f32,
    pub auto_cruise: bool,
    /// Hold the cruise camera at `cruise_time` (reproducible captures via `--freeze-cruise T`)
    pub frozen: bool,
    pub keys_down: HashSet<KeyCode>,
    pub gilrs: Option<Gilrs>,
    pub controller_name: String,
    prev_south: bool,
    prev_east: bool,
    prev_north: bool,
    prev_west: bool,
    prev_start: bool,
}

impl CameraRig {
    pub fn new() -> Self {
        let gilrs = Gilrs::new().ok();
        let controller_name = gilrs
            .as_ref()
            .and_then(|g| g.gamepads().next().map(|(_, gp)| format!("🎮 {}", gp.name())))
            .unwrap_or_else(|| "键鼠模式 (支持 Soluble 手柄)".to_string());

        let mut cam = Self {
            pos: Vec3::new(0.0, 3.5, -34.0),
            vel: Vec3::ZERO,
            rot: Quat::IDENTITY,
            fov_deg: 60.0,
            sim_time: 0.0,
            cruise_time: 0.0,
            auto_cruise: true,
            frozen: false,
            keys_down: HashSet::new(),
            gilrs,
            controller_name,
            prev_south: false,
            prev_east: false,
            prev_north: false,
            prev_west: false,
            prev_start: false,
        };
        cam.eval_cruise_pose(0.0);
        cam
    }

    pub fn reset_view(&mut self) {
        self.auto_cruise = true;
        self.vel = Vec3::ZERO;
        self.fov_deg = 60.0;
        self.cruise_time = 0.0;
        self.eval_cruise_pose(0.0);
    }

    pub fn toggle_cruise(&mut self) {
        self.auto_cruise = !self.auto_cruise;
        if self.auto_cruise {
            self.vel = Vec3::ZERO;
        }
    }

    /// Rotate camera in its right-handed local frame (+X=right, +Y=up, -Z=forward)
    fn apply_local_rotation(&mut self, d_yaw: f32, d_pitch: f32, d_roll: f32) {
        let q_yaw = Quat::from_axis_angle(Vec3::Y, d_yaw);
        let q_pitch = Quat::from_axis_angle(Vec3::X, d_pitch);
        let q_roll = Quat::from_axis_angle(-Vec3::Z, d_roll);
        self.rot = (self.rot * q_yaw * q_pitch * q_roll).normalize();
    }

    pub fn mouse_look(&mut self, dx: f32, dy: f32) {
        self.auto_cruise = false;
        self.apply_local_rotation(-dx * 0.0045, -dy * 0.0045, 0.0);
    }

    /// Unobstructed hero glide across the arched red bridge & down lantern-lit Hanamikoji toward illuminated Yasaka Pagoda
    fn eval_cruise_pose(&mut self, t: f32) {
        let a = t * 0.12;
        let x = 1.15 * a.sin();
        let y = 3.1 + 1.4 * (a * 0.6).sin().abs();
        let z = -29.0 + 24.0 * (0.5 - 0.5 * a.cos());
        let pos = Vec3::new(x, y, z);
        let target = Vec3::new(0.0, 11.5, 18.0); // Frame the towering 5-story Yasaka Pagoda dead center!
        let forward = (target - pos).normalize_or_zero();
        let right = forward.cross(Vec3::Y).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();

        self.pos = pos;
        // Right-handed orthonormal basis (det = +1): local +X = right, +Y = up, -Z = forward
        self.rot = Quat::from_mat3(&glam::Mat3::from_cols(right, up, -forward)).normalize();
    }

    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let right = (self.rot * Vec3::X).normalize();
        let up = (self.rot * Vec3::Y).normalize();
        let forward = (self.rot * -Vec3::Z).normalize();
        (forward, right, up)
    }

    pub fn current_pose(&self) -> CameraPose {
        let (forward, right, up) = self.basis();
        CameraPose {
            pos: [self.pos.x, self.pos.y, self.pos.z, 0.0],
            forward: [forward.x, forward.y, forward.z, 0.0],
            right: [right.x, right.y, right.z, 0.0],
            up: [up.x, up.y, up.z, 0.0],
        }
    }

    pub fn update(&mut self, dt: f32) -> CameraAction {
        self.sim_time += dt;
        let mut action = CameraAction {
            toggle_fullscreen: false,
            toggle_split: false,
            cycle_style: false,
            cycle_view: false,
        };

        let mut move_x = 0.0f32;
        let mut move_y = 0.0f32;
        let mut move_z = 0.0f32;
        let mut yaw_in = 0.0f32;
        let mut pitch_in = 0.0f32;
        let mut roll_in = 0.0f32;
        let mut fov_delta = 0.0f32;
        let mut speedy_boost = false;
        let mut slow_precision = false;

        // Keyboard controls
        if self.keys_down.contains(&KeyCode::KeyW) || self.keys_down.contains(&KeyCode::ArrowUp) {
            move_z += 1.0;
        }
        if self.keys_down.contains(&KeyCode::KeyS) || self.keys_down.contains(&KeyCode::ArrowDown) {
            move_z -= 1.0;
        }
        if self.keys_down.contains(&KeyCode::KeyA) || self.keys_down.contains(&KeyCode::ArrowLeft) {
            move_x -= 1.0;
        }
        if self.keys_down.contains(&KeyCode::KeyD) || self.keys_down.contains(&KeyCode::ArrowRight) {
            move_x += 1.0;
        }
        if self.keys_down.contains(&KeyCode::Space) {
            move_y += 1.0;
        }
        if self.keys_down.contains(&KeyCode::ControlLeft)
            || self.keys_down.contains(&KeyCode::ControlRight)
            || self.keys_down.contains(&KeyCode::KeyC)
        {
            move_y -= 1.0;
        }
        if self.keys_down.contains(&KeyCode::KeyQ) {
            roll_in += 1.2;
        }
        if self.keys_down.contains(&KeyCode::KeyE) {
            roll_in -= 1.2;
        }
        if self.keys_down.contains(&KeyCode::ShiftLeft)
            || self.keys_down.contains(&KeyCode::ShiftRight)
        {
            speedy_boost = true;
        }
        if self.keys_down.contains(&KeyCode::AltLeft) || self.keys_down.contains(&KeyCode::AltRight)
        {
            slow_precision = true;
        }

        // Soluble-style 6-DOF Gamepad mapping (matching soluble/lib/src/control.mjs):
        //   Left Stick Y  -> forward / backward (move_z)
        //   Left Stick X  -> yaw left / right
        //   Right Stick X -> strafe left / right (move_x)
        //   Right Stick Y -> elevate up / down (move_y)
        //   D-Pad Up/Down -> pitch look up / down
        //   D-Pad L/R     -> roll / spin camera left / right (6-DOF!)
        //   L1 / R1       -> speedy boost (faster movement & faster turning)
        //   L2 / R2       -> zoom FOV out / in (wider / narrower field of view)
        let mut gp_toggle_cruise = false;
        let mut gp_reset = false;
        let deadzone = 0.18f32;
        let dz = |v: f32| if v.abs() > deadzone { v } else { 0.0 };

        if let Some(gilrs) = self.gilrs.as_mut() {
            while gilrs.next_event().is_some() {}
            if let Some((_, gp)) = gilrs.gamepads().next() {
                self.controller_name = format!("🎮 {}", gp.name());

                let lx = dz(gp.value(Axis::LeftStickX));
                let ly = dz(gp.value(Axis::LeftStickY));
                let rx = dz(gp.value(Axis::RightStickX));
                let ry = dz(gp.value(Axis::RightStickY));

                // Left stick: Y = forward/back, X = yaw left/right (right stick push = turn right)
                move_z += ly;
                yaw_in -= lx * 1.45;

                // Right stick: X = strafe left/right, Y = move up/down (exact Soluble feel!)
                move_x += rx;
                move_y += ry;

                // D-Pad: Up/Down = pitch (Up looks up), Left/Right = roll (6-DOF Soluble spinGlanceBy!)
                let d_up = if gp.is_pressed(Button::DPadUp) { 1.0 } else { 0.0 };
                let d_down = if gp.is_pressed(Button::DPadDown) { 1.0 } else { 0.0 };
                let d_left = if gp.is_pressed(Button::DPadLeft) { 1.0 } else { 0.0 };
                let d_right = if gp.is_pressed(Button::DPadRight) { 1.0 } else { 0.0 };
                pitch_in += (d_up - d_down) * 1.15;
                roll_in += (d_left - d_right) * 1.25;

                // L1 / R1: Soluble speedy boost
                if gp.is_pressed(Button::LeftTrigger) || gp.is_pressed(Button::RightTrigger) {
                    speedy_boost = true;
                }

                // L2 / R2: smooth FOV zoom out / in (Soluble changeScaleBy equivalent)
                let l2 = gp
                    .button_data(Button::LeftTrigger2)
                    .map(|d| d.value())
                    .unwrap_or(0.0);
                let r2 = gp
                    .button_data(Button::RightTrigger2)
                    .map(|d| d.value())
                    .unwrap_or(0.0);
                if l2 > 0.1 {
                    fov_delta += l2 * l2 * 35.0;
                }
                if r2 > 0.1 {
                    fov_delta -= r2 * r2 * 35.0;
                }

                // Face buttons & Start
                let south = gp.is_pressed(Button::South);
                let east = gp.is_pressed(Button::East);
                let north = gp.is_pressed(Button::North);
                let west = gp.is_pressed(Button::West);
                let start = gp.is_pressed(Button::Start);

                if south && !self.prev_south {
                    gp_toggle_cruise = true;
                }
                if east && !self.prev_east {
                    action.toggle_split = true;
                }
                if north && !self.prev_north {
                    action.cycle_view = true;
                }
                if west && !self.prev_west {
                    action.cycle_style = true;
                }
                if start && !self.prev_start {
                    gp_reset = true;
                }

                self.prev_south = south;
                self.prev_east = east;
                self.prev_north = north;
                self.prev_west = west;
                self.prev_start = start;
            }
        }

        if gp_toggle_cruise {
            self.toggle_cruise();
        }
        if gp_reset {
            self.reset_view();
        }

        if fov_delta.abs() > 0.01 {
            self.fov_deg = (self.fov_deg + fov_delta * dt).clamp(28.0, 96.0);
        }

        let has_manual = move_x.abs() > 0.02
            || move_y.abs() > 0.02
            || move_z.abs() > 0.02
            || yaw_in.abs() > 0.02
            || pitch_in.abs() > 0.02
            || roll_in.abs() > 0.02;
        if has_manual && self.auto_cruise {
            self.auto_cruise = false;
        }

        if self.auto_cruise {
            let speed_mul = if speedy_boost {
                2.5
            } else if slow_precision {
                0.45
            } else {
                1.0
            };
            if !self.frozen {
                self.cruise_time += dt * speed_mul;
            }
            self.eval_cruise_pose(self.cruise_time);
            return action;
        }

        let rot_mul = if speedy_boost {
            2.4
        } else if slow_precision {
            0.45
        } else {
            1.0
        };
        self.apply_local_rotation(
            yaw_in * rot_mul * dt,
            pitch_in * rot_mul * dt,
            roll_in * rot_mul * dt,
        );

        let (forward, right, up) = self.basis();
        let mut wish = forward * move_z + right * move_x + up * move_y;
        if wish.length() > 1.0 {
            wish = wish.normalize();
        }

        let max_speed = if speedy_boost {
            34.0
        } else if slow_precision {
            4.5
        } else {
            12.0
        };
        self.vel += (wish * max_speed - self.vel) * (7.5 * dt).min(1.0);
        self.pos += self.vel * dt;

        self.pos.x = self.pos.x.clamp(-110.0, 110.0);
        self.pos.z = self.pos.z.clamp(-110.0, 110.0);
        self.pos.y = self.pos.y.clamp(1.2, 95.0);
        action
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_uniforms(
        &self,
        width: u32,
        height: u32,
        box_count: u32,
        tri_count: u32,
        view_mode: u32,
        split_screen: bool,
        neural_ready: bool,
        style_idx: u32,
        neural_blend: f32,
        has_prev_ai: bool,
        ai_curr_cam: CameraPose,
        ai_prev_cam: CameraPose,
    ) -> FrameUniforms {
        FrameUniforms {
            width,
            height,
            box_count,
            tri_count,
            view_mode,
            split_screen: if split_screen { 1 } else { 0 },
            neural_ready: if neural_ready { 1 } else { 0 },
            style_idx,
            time: self.sim_time,
            fov: self.fov_deg.to_radians(),
            neural_w: NEURAL_W,
            neural_h: NEURAL_H,
            neural_blend,
            has_prev_ai: if has_prev_ai { 1 } else { 0 },
            _pad0: 0,
            _pad1: 0,
            curr_cam: self.current_pose(),
            ai_curr_cam,
            ai_prev_cam,
        }
    }
}
