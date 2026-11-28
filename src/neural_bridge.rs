use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::types::{CameraPose, NEURAL_H, NEURAL_W};

const MAGIC: [u8; 4] = *b"KYOT";
const SERVER_ADDR: &str = "127.0.0.1:18765";

pub const STYLE_NAMES: [&str; 4] = [
    "雨夜霓虹京都",
    "雪后初霁町屋",
    "黄昏樱花鸭川",
    "水墨浮世绘京都",
];

struct SharedNeuralState {
    latest_input: Vec<u8>,   // NEURAL_W * NEURAL_H * 4 (R, G, B, Depth8)
    latest_pose: CameraPose, // Exact camera pose matching latest_input
    input_seq: u64,
    style_idx: u32,
    latest_output: Vec<u8>,  // NEURAL_W * NEURAL_H * 4 (R, G, B, A)
    output_pose: CameraPose, // Exact camera pose matching latest_output for 60 FPS 3D reprojection
    output_seq: u64,
    connected: bool,
    neural_fps: f32,
}

pub struct NeuralBridge {
    state: Arc<Mutex<SharedNeuralState>>,
    last_copied_seq: u64,
}

impl NeuralBridge {
    pub fn start() -> Self {
        let buf_len = (NEURAL_W * NEURAL_H * 4) as usize;
        let state = Arc::new(Mutex::new(SharedNeuralState {
            latest_input: vec![0u8; buf_len],
            latest_pose: CameraPose::default(),
            input_seq: 0,
            style_idx: 0,
            latest_output: vec![0u8; buf_len],
            output_pose: CameraPose::default(),
            output_seq: 0,
            connected: false,
            neural_fps: 0.0,
        }));

        let worker_state = Arc::clone(&state);
        thread::spawn(move || {
            let mut local_in = vec![0u8; buf_len];
            let mut local_out = vec![0u8; buf_len];
            let mut last_sent_seq = 0u64;

            loop {
                match TcpStream::connect_timeout(
                    &SERVER_ADDR.parse().unwrap(),
                    Duration::from_millis(250),
                ) {
                    Ok(mut stream) => {
                        let _ = stream.set_nodelay(true);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
                        let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                        if let Ok(mut st) = worker_state.lock() {
                            st.connected = true;
                        }
                        eprintln!("[NEURAL] Connected to local neural renderer at {}", SERVER_ADDR);

                        loop {
                            let (seq, style_idx, sent_pose) = {
                                let Ok(st) = worker_state.lock() else {
                                    break;
                                };
                                if st.input_seq == last_sent_seq {
                                    drop(st);
                                    thread::sleep(Duration::from_millis(3));
                                    continue;
                                }
                                local_in.copy_from_slice(&st.latest_input);
                                (st.input_seq, st.style_idx, st.latest_pose)
                            };
                            last_sent_seq = seq;

                            let t0 = Instant::now();
                            let mut hdr = [0u8; 16];
                            hdr[0..4].copy_from_slice(&MAGIC);
                            hdr[4..8].copy_from_slice(&NEURAL_W.to_le_bytes());
                            hdr[8..12].copy_from_slice(&NEURAL_H.to_le_bytes());
                            hdr[12..16].copy_from_slice(&style_idx.to_le_bytes());

                            if stream.write_all(&hdr).is_err() || stream.write_all(&local_in).is_err()
                            {
                                break;
                            }
                            if stream.read_exact(&mut local_out).is_err() {
                                break;
                            }

                            let dt = t0.elapsed().as_secs_f32().max(0.001);
                            if let Ok(mut st) = worker_state.lock() {
                                st.latest_output.copy_from_slice(&local_out);
                                st.output_pose = sent_pose;
                                st.output_seq = st.output_seq.wrapping_add(1);
                                let inst_fps = 1.0 / dt;
                                st.neural_fps = if st.neural_fps == 0.0 {
                                    inst_fps
                                } else {
                                    st.neural_fps * 0.75 + inst_fps * 0.25
                                };
                            }
                        }

                        if let Ok(mut st) = worker_state.lock() {
                            st.connected = false;
                            st.neural_fps = 0.0;
                        }
                        eprintln!("[NEURAL] Disconnected; waiting for server reconnect...");
                    }
                    Err(_) => {
                        thread::sleep(Duration::from_millis(600));
                    }
                }
            }
        });

        Self {
            state,
            last_copied_seq: 0,
        }
    }

    pub fn submit_conditioning_frame(&self, rgba_depth: &[u8], style_idx: u32, pose: CameraPose) {
        if let Ok(mut st) = self.state.try_lock() {
            if st.connected && rgba_depth.len() == st.latest_input.len() {
                st.latest_input.copy_from_slice(rgba_depth);
                st.latest_pose = pose;
                st.style_idx = style_idx;
                st.input_seq = st.input_seq.wrapping_add(1);
            }
        }
    }

    /// Returns `(got_new_frame, new_frame_pose, connected, neural_fps)`
    pub fn fetch_neural_frame(
        &mut self,
        dst_rgba: &mut [u8],
    ) -> (bool, Option<CameraPose>, bool, f32) {
        if let Ok(st) = self.state.try_lock() {
            let connected = st.connected;
            let fps = st.neural_fps;
            if st.output_seq != self.last_copied_seq && dst_rgba.len() == st.latest_output.len() {
                dst_rgba.copy_from_slice(&st.latest_output);
                self.last_copied_seq = st.output_seq;
                return (true, Some(st.output_pose), connected, fps);
            }
            return (false, None, connected, fps);
        }
        (false, None, false, 0.0)
    }
}
