#!/usr/bin/env python3
"""
Pure Apple CoreML + NumPy Real-Time Kyoto Neural Rendering Server (Target: 15-30 FPS on M5 Max)
Zero PyTorch, zero diffusers, zero CLIP runtime overhead!
Executes pre-compiled `.mlpackage` MLPrograms directly on Apple M5 Max GPU + Neural Engine:
  vae_encoder.mlpackage -> deterministic Euler 1-3 steps (unet_control.mlpackage) -> vae_decoder.mlpackage

Usage:
  1. First compile once (takes ~2-4 min):
       python3 neural_renderer/export_coreml.py

  2. Run pure CoreML real-time server:
       python3 neural_renderer/coreml_server.py
"""

import argparse
import os
import socket
import struct
import time
import numpy as np
import coremltools as ct
from PIL import Image

HOST = "127.0.0.1"
PORT = 18765
MAGIC = b"KYOT"

COMPUTE_UNITS_MAP = {
    "all": ct.ComputeUnit.ALL,
    "gpu": ct.ComputeUnit.CPU_AND_GPU,
    "ane": ct.ComputeUnit.CPU_AND_NE,
}


def recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Client closed connection")
        buf.extend(chunk)
    return bytes(buf)


class CoreMLKyotoRenderer:
    """Zero-PyTorch pure Apple CoreML MLProgram real-time neural renderer."""

    def __init__(self, bundle_dir: str, steps: int, strength: float, compute_units_key: str, adaptive: bool = True):
        meta_path = os.path.join(bundle_dir, "metadata.npz")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(
                f"CoreML bundle not found at '{bundle_dir}'. Run `python3 neural_renderer/export_coreml.py` first!"
            )

        meta = np.load(meta_path)
        self.w = int(meta["width"][0])
        self.h = int(meta["height"][0])
        self.lw = self.w // 8
        self.lh = self.h // 8
        self.is_sdxl = bool(meta["is_sdxl"][0])
        self.use_cn = bool(meta["use_controlnet"][0])
        self.prompt_embeds = meta["prompt_embeds"]  # (4, seq, dim) fp16
        self.pooled_embeds = meta["pooled_embeds"] if self.is_sdxl else None
        # Older bundles baked the full-VAE scaling_factor into the Tiny VAE wrappers; undo it here.
        baked = float(meta["vae_baked_scale"][0]) if "vae_baked_scale" in meta.files else float(meta["vae_scale"][0])
        self.latent_unbake = np.float32(1.0 / baked)
        self.latent_bake = np.float32(baked)

        def schedule(total_steps: int, s: float):
            total = max(1, min(4, total_steps))
            ts = meta[f"timesteps_{total}"].astype(np.float32)
            sg = meta[f"sigmas_{total}"].astype(np.float32)
            n = max(1, min(total, int(round(total * s))))
            return ts[total - n:], sg[total - n:]  # sigmas len = n + 1 (last is 0.0)

        self.adaptive = adaptive
        # Motion-adaptive detail levels: 1 / 2 / 3 active UNet passes (~100 ms each on M5 Max GPU)
        self.levels = [schedule(2, 0.55), schedule(3, 0.67), schedule(4, 0.75)]
        self.fixed = schedule(steps, strength)
        self.level = len(self.levels) - 1
        self.upgrade_votes = 0
        self.prev_small = None
        self.last_motion = 0.0
        n_active = len(self.fixed[0])

        rng = np.random.default_rng(20261125)
        self.fixed_noise = rng.standard_normal((1, 4, self.lh, self.lw)).astype(np.float32)
        self.time_ids = np.array(
            [[float(self.h), float(self.w), 0.0, 0.0, float(self.h), float(self.w)]],
            dtype=np.float16,
        )

        cu = COMPUTE_UNITS_MAP.get(compute_units_key, ct.ComputeUnit.CPU_AND_GPU)
        t0 = time.time()
        print(f"[COREML] Loading compiled MLPrograms from '{bundle_dir}' (compute_units={compute_units_key})...")
        self.vae_enc = ct.models.MLModel(os.path.join(bundle_dir, "vae_encoder.mlpackage"), compute_units=cu)
        self.unet = ct.models.MLModel(os.path.join(bundle_dir, "unet_control.mlpackage"), compute_units=cu)
        self.vae_dec = ct.models.MLModel(os.path.join(bundle_dir, "vae_decoder.mlpackage"), compute_units=cu)
        print(
            f"[COREML] Ready in {time.time() - t0:.1f}s! "
            f"({self.w}x{self.h}, sdxl={self.is_sdxl}, controlnet={self.use_cn}, "
            + ("adaptive 1-3 steps)" if adaptive else f"active_steps={n_active})")
        )

    def _pick_schedule(self, rgb: np.ndarray, speed_hint: int = 0):
        if not self.adaptive:
            return self.fixed
        small = rgb[::8, ::8].astype(np.int16)
        motion = 0.0
        if self.prev_small is not None and self.prev_small.shape == small.shape:
            motion = float(np.abs(small - self.prev_small).mean())
        self.prev_small = small
        self.last_motion = motion

        if 1 <= speed_hint <= len(self.levels):
            # Exact camera speed from the viewport beats pixel-diff motion (which grows with latency)
            target = speed_hint - 1
        else:
            target = 0 if motion > 4.0 else (1 if motion > 1.2 else 2)
        if target < self.level:
            # Drop detail immediately so fast camera moves stay responsive
            self.level = target
            self.upgrade_votes = 0
        elif target > self.level:
            # Refine only after motion stays low for 2 frames (avoids step-count flicker)
            self.upgrade_votes += 1
            if self.upgrade_votes >= 2:
                self.level += 1
                self.upgrade_votes = 0
        else:
            self.upgrade_votes = 0
        return self.levels[self.level]

    def render(self, rgb: np.ndarray, depth: np.ndarray, style_idx: int, speed_hint: int = 0) -> np.ndarray:
        in_h, in_w = rgb.shape[:2]
        if in_w != self.w or in_h != self.h:
            rgb_work = np.array(Image.fromarray(rgb).resize((self.w, self.h), Image.BILINEAR), dtype=np.uint8)
            depth_work = np.array(Image.fromarray(depth).resize((self.w, self.h), Image.BILINEAR), dtype=np.uint8)
        else:
            rgb_work = rgb
            depth_work = depth

        # 1. CoreML Tiny VAE Encode: uint8 HWC -> fp16 NCHW [-1, 1]
        img_in = (rgb_work.astype(np.float16).transpose(2, 0, 1)[None, ...] / np.float16(127.5)) - np.float16(1.0)
        z = self.vae_enc.predict({"image": img_in})["latents"].astype(np.float32) * self.latent_unbake

        # 2. Deterministic Euler denoising (1-3 fused CoreML UNet+ControlNet passes)
        active_timesteps, active_sigmas = self._pick_schedule(rgb_work, speed_hint)
        sigma_init = float(active_sigmas[0])
        latents = z + sigma_init * self.fixed_noise

        s_idx = style_idx % len(self.prompt_embeds)
        enc_hidden = self.prompt_embeds[s_idx]

        depth_cond = None
        if self.is_sdxl:
            d_f16 = depth_work.astype(np.float16) / np.float16(255.0)
            depth_cond = np.broadcast_to(d_f16[None, None, :, :], (1, 3, self.h, self.w)).copy()

        for i, t_val in enumerate(active_timesteps):
            sigma = float(active_sigmas[i])
            sigma_next = float(active_sigmas[i + 1])
            scale = float(1.0 / np.sqrt(sigma * sigma + 1.0))
            sample_in = (latents * scale).astype(np.float16)
            t_in = np.array([t_val], dtype=np.float16)

            if self.is_sdxl:
                unet_inputs = {
                    "sample": sample_in,
                    "timestep": t_in,
                    "encoder_hidden_states": enc_hidden,
                    "text_embeds": self.pooled_embeds[s_idx],
                    "time_ids": self.time_ids,
                    "depth_cond": depth_cond,
                }
            else:
                unet_inputs = {
                    "sample": sample_in,
                    "timestep": t_in,
                    "encoder_hidden_states": enc_hidden,
                }

            eps = self.unet.predict(unet_inputs)["noise_pred"].astype(np.float32)
            # Exact deterministic Euler update: x_{i+1} = x_i + eps * (sigma_{i+1} - sigma_i)
            latents = latents + eps * (sigma_next - sigma)

        # 3. CoreML Tiny VAE Decode
        dec = self.vae_dec.predict({"latents": (latents * self.latent_bake).astype(np.float16)})["image"].astype(np.float32)
        out_rgb = np.clip((dec[0].transpose(1, 2, 0) + 1.0) * 127.5, 0.0, 255.0).astype(np.uint8)

        if in_w != self.w or in_h != self.h:
            out_rgb = np.array(Image.fromarray(out_rgb).resize((in_w, in_h), Image.BILINEAR), dtype=np.uint8)

        # Pack exact captured Depth8 in alpha channel for Metal 60 FPS disocclusion-aware reprojection
        return np.concatenate([out_rgb, depth[..., None]], axis=-1)


def main():
    parser = argparse.ArgumentParser(description="Pure Apple CoreML Real-Time Kyoto Neural Rendering Server")
    parser.add_argument(
        "--bundle",
        default="neural_renderer/coreml_bundle",
        help="Path to compiled CoreML bundle directory",
    )
    parser.add_argument("--steps", type=int, default=2, help="Total Euler steps for --no-adaptive (1-4)")
    parser.add_argument("--strength", type=float, default=0.55, help="Denoising strength for --no-adaptive (0.45-0.75)")
    parser.add_argument(
        "--no-adaptive",
        action="store_true",
        help="Disable motion-adaptive 1-3 step detail levels (use fixed --steps/--strength)",
    )
    parser.add_argument(
        "--compute-units",
        choices=["gpu", "all", "ane"],
        default="gpu",
        help="CoreML target: 'gpu' (M5 Max 40-core GPU, lowest latency) or 'all' (GPU+ANE)",
    )
    args = parser.parse_args()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        srv.bind((HOST, PORT))
    except OSError as exc:
        print(f"[COREML] 端口 {PORT} 已被占用：{exc}")
        print(f"[COREML] 可先执行清理命令再重试：lsof -ti:{PORT} | xargs kill -9")
        return

    renderer = CoreMLKyotoRenderer(
        args.bundle, args.steps, args.strength, args.compute_units, adaptive=not args.no_adaptive
    )
    t_warm = time.time()
    print("[COREML] Warming up GPU kernels (first prediction after launch can take 1-3 min)...", flush=True)
    dummy = np.zeros((renderer.h, renderer.w, 3), dtype=np.uint8)
    renderer.render(dummy, dummy[..., 0], 0)
    renderer.prev_small = None
    print(f"[COREML] Warm-up done in {time.time() - t_warm:.1f}s", flush=True)

    # Listen only after the model is loaded so clients don't stall in the backlog
    srv.listen(1)
    print(f"[COREML] Listening on {HOST}:{PORT} ...")

    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"[COREML] Viewport connected from {addr}")
        frames = 0
        t_log = time.time()
        try:
            while True:
                hdr = recv_exact(conn, 16)
                magic, w, h, style_raw = struct.unpack("<4sIII", hdr)
                if magic != MAGIC:
                    raise ValueError(f"Bad magic: {magic}")
                style_idx = style_raw & 0xFF
                speed_hint = (style_raw >> 8) & 0xFF  # 1=fast, 2=moderate, 3=still, 0=unknown
                payload = recv_exact(conn, w * h * 4)
                arr = np.frombuffer(payload, dtype=np.uint8).reshape((h, w, 4))
                rgb = arr[..., :3]
                depth = arr[..., 3]

                out_rgba = renderer.render(rgb, depth, style_idx, speed_hint)
                conn.sendall(out_rgba.tobytes())

                frames += 1
                now = time.time()
                if now - t_log >= 2.0:
                    fps = frames / (now - t_log)
                    print(
                        f"[COREML] {fps:.1f} FPS | {renderer.w}x{renderer.h} | style={style_idx} "
                        f"| steps={len(renderer.levels[renderer.level][0]) if renderer.adaptive else len(renderer.fixed[0])} "
                        f"| motion={renderer.last_motion:.2f}",
                        flush=True,
                    )
                    frames = 0
                    t_log = now
        except Exception as exc:
            print(f"[COREML] Client disconnected ({exc})")
        finally:
            conn.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[COREML] Shutting down cleanly.")
        os._exit(0)
