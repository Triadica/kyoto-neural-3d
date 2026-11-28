mod camera;
mod kyoto_scene;
mod neural_bridge;
mod renderer;
mod types;

use std::env;
use std::sync::Arc;
use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Fullscreen, Window, WindowId};

use crate::camera::CameraRig;
use crate::kyoto_scene::KyotoScene;
use crate::neural_bridge::{NeuralBridge, STYLE_NAMES};
use crate::renderer::KyotoMetalRenderer;
use crate::types::{CameraPose, NEURAL_H, NEURAL_W};

struct App {
    start_fullscreen: bool,
    scene: KyotoScene,
    window: Option<Arc<Window>>,
    renderer: Option<KyotoMetalRenderer>,
    camera: CameraRig,
    neural: NeuralBridge,
    staging_neural: Vec<u8>,
    view_mode: u32,
    split_screen: bool,
    style_idx: u32,
    neural_ready: bool,
    has_prev_ai: bool,
    neural_blend: f32,
    ai_curr_cam: CameraPose,
    ai_prev_cam: CameraPose,
    neural_connected: bool,
    neural_fps: f32,
    dragging: bool,
    last_cursor: Option<(f64, f64)>,
    last_frame: Instant,
    smoothed_fps: f64,
    title_tick: u32,
}

impl App {
    fn new(start_fullscreen: bool, obj_path: Option<String>) -> Self {
        let scene = KyotoScene::load_or_default(obj_path.as_deref());
        let camera = CameraRig::new();
        let init_pose = camera.current_pose();
        Self {
            start_fullscreen,
            scene,
            window: None,
            renderer: None,
            camera,
            neural: NeuralBridge::start(),
            staging_neural: vec![0u8; (NEURAL_W * NEURAL_H * 4) as usize],
            view_mode: 0,
            split_screen: true,
            style_idx: 0,
            neural_ready: false,
            has_prev_ai: false,
            neural_blend: 1.0,
            ai_curr_cam: init_pose,
            ai_prev_cam: init_pose,
            neural_connected: false,
            neural_fps: 0.0,
            dragging: false,
            last_cursor: None,
            last_frame: Instant::now(),
            smoothed_fps: 60.0,
            title_tick: 0,
        }
    }

    fn toggle_fullscreen(&self) {
        if let Some(win) = self.window.as_ref() {
            if win.fullscreen().is_some() {
                win.set_fullscreen(None);
            } else {
                win.set_fullscreen(Some(Fullscreen::Borderless(None)));
            }
        }
    }

    fn format_title(&self) -> String {
        let mode_label = if self.split_screen {
            "⚖️ 左右对比(3D | 神经渲染+60fps重投影)"
        } else {
            match self.view_mode {
                0 => "🏛 传统 3D 渲染",
                1 => "📏 深度图条件 (Depth)",
                2 => "🧭 法线+语义图 (Normal/Sem)",
                _ => "✨ 实时神经网络渲染 (60fps重投影)",
            }
        };
        let ai_status = if self.neural_connected {
            format!(
                "🧠 AI {:.1} FPS [{}]",
                self.neural_fps, STYLE_NAMES[self.style_idx as usize]
            )
        } else {
            "🧠 未连神经服务 (运行 python3 neural_renderer/server.py)".to_string()
        };
        format!(
            "京都神经渲染 3D ({}) | Metal {:.1} FPS | {} | {} | 1-4视图 V分屏 T换风格 G漫游",
            self.scene.label, self.smoothed_fps, mode_label, ai_status
        )
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let mut attrs = Window::default_attributes()
            .with_title("京都神经渲染 3D · Rust + Metal + Neural Renderer")
            .with_inner_size(LogicalSize::new(1440.0, 900.0))
            .with_maximized(true);
        if self.start_fullscreen {
            attrs = attrs.with_fullscreen(Some(Fullscreen::Borderless(None)));
        }

        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("Failed to create window"),
        );
        if !self.start_fullscreen {
            window.set_maximized(true);
        }

        let renderer = KyotoMetalRenderer::new(&window, &self.scene.boxes, &self.scene.tris);
        self.window = Some(window);
        self.renderer = Some(renderer);
        self.last_frame = Instant::now();
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.resize(new_size.width, new_size.height);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if button == MouseButton::Left {
                    self.dragging = state == ElementState::Pressed;
                    if !self.dragging {
                        self.last_cursor = None;
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if self.dragging {
                    if let Some((lx, ly)) = self.last_cursor {
                        let dx = (position.x - lx) as f32;
                        let dy = (position.y - ly) as f32;
                        self.camera.mouse_look(dx, dy);
                    }
                }
                self.last_cursor = Some((position.x, position.y));
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match event.state {
                        ElementState::Pressed => {
                            self.camera.keys_down.insert(code);
                            if !event.repeat {
                                match code {
                                    KeyCode::KeyF | KeyCode::F11 => self.toggle_fullscreen(),
                                    KeyCode::KeyG => self.camera.toggle_cruise(),
                                    KeyCode::KeyR => self.camera.reset_view(),
                                    KeyCode::KeyV => self.split_screen = !self.split_screen,
                                    KeyCode::KeyT => {
                                        self.style_idx =
                                            (self.style_idx + 1) % (STYLE_NAMES.len() as u32);
                                        self.has_prev_ai = false;
                                        eprintln!(
                                            "[STYLE] -> {}",
                                            STYLE_NAMES[self.style_idx as usize]
                                        );
                                    }
                                    KeyCode::Digit1 => {
                                        self.split_screen = false;
                                        self.view_mode = 0;
                                    }
                                    KeyCode::Digit2 => {
                                        self.split_screen = false;
                                        self.view_mode = 1;
                                    }
                                    KeyCode::Digit3 => {
                                        self.split_screen = false;
                                        self.view_mode = 2;
                                    }
                                    KeyCode::Digit4 => {
                                        self.split_screen = false;
                                        self.view_mode = 3;
                                    }
                                    KeyCode::Escape => event_loop.exit(),
                                    _ => {}
                                }
                            }
                        }
                        ElementState::Released => {
                            self.camera.keys_down.remove(&code);
                        }
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let raw_dt = now
                    .duration_since(self.last_frame)
                    .as_secs_f64()
                    .max(1.0 / 240.0);
                let dt = (raw_dt as f32).min(0.05);
                self.last_frame = now;
                self.smoothed_fps = self.smoothed_fps * 0.88 + (1.0 / raw_dt) * 0.12;

                let action = self.camera.update(dt);
                if action.toggle_fullscreen {
                    self.toggle_fullscreen();
                }
                if action.toggle_split {
                    self.split_screen = !self.split_screen;
                }
                if action.cycle_style {
                    self.style_idx = (self.style_idx + 1) % (STYLE_NAMES.len() as u32);
                    self.has_prev_ai = false;
                }
                if action.cycle_view {
                    self.split_screen = false;
                    self.view_mode = (self.view_mode + 1) % 4;
                }

                // Smooth crossfade ramp (~0.20s) so newly generated AI frames never pop harshly
                self.neural_blend = (self.neural_blend + dt * 5.0).min(1.0);

                if let Some(renderer) = self.renderer.as_mut() {
                    let (got_new, new_pose, connected, nfps) =
                        self.neural.fetch_neural_frame(&mut self.staging_neural);
                    self.neural_connected = connected;
                    self.neural_fps = nfps;
                    if got_new {
                        renderer.promote_and_write_neural(&self.staging_neural);
                        if self.neural_ready {
                            self.ai_prev_cam = self.ai_curr_cam;
                            self.has_prev_ai = true;
                            self.neural_blend = 0.0;
                        } else {
                            self.has_prev_ai = false;
                            self.neural_blend = 1.0;
                        }
                        if let Some(p) = new_pose {
                            self.ai_curr_cam = p;
                        }
                        self.neural_ready = true;
                    }
                    if !connected {
                        self.neural_ready = false;
                        self.has_prev_ai = false;
                    }

                    let (rw, rh) = renderer.render_size;
                    let uniforms = self.camera.build_uniforms(
                        rw.max(320),
                        rh.max(180),
                        renderer.box_count,
                        renderer.tri_count,
                        self.view_mode,
                        self.split_screen,
                        self.neural_ready,
                        self.style_idx,
                        self.neural_blend,
                        self.has_prev_ai,
                        self.ai_curr_cam,
                        self.ai_prev_cam,
                    );
                    renderer.render_frame(&uniforms);

                    // Stream current 640x384 sRGB+Depth conditioning buffer & exact camera pose
                    self.neural.submit_conditioning_frame(
                        renderer.conditioning_bytes(),
                        self.style_idx,
                        self.camera.current_pose(),
                    );
                }

                self.title_tick += 1;
                if self.title_tick >= 12 {
                    self.title_tick = 0;
                    let title = self.format_title();
                    if let Some(win) = self.window.as_ref() {
                        win.set_title(&title);
                    }
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = self.window.as_ref() {
            window.request_redraw();
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let fullscreen = args.iter().any(|a| a == "--fullscreen");
    let obj_path = args
        .windows(2)
        .find(|w| w[0] == "--obj")
        .map(|w| w[1].clone());

    let event_loop = EventLoop::new().expect("Failed to create winit EventLoop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new(fullscreen, obj_path);
    event_loop.run_app(&mut app).expect("EventLoop error");
}
