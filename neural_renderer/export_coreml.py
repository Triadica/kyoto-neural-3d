#!/usr/bin/env python3
"""
One-time Apple CoreML Compiler for Kyoto Real-Time Neural Rendering
Traces and compiles:
  1. Tiny VAE Encoder (madebyollin/taesdxl or taesd) -> vae_encoder.mlpackage
  2. Fused ControlNet-Depth + SDXL-Turbo UNet (or SD-Turbo UNet) -> unet_control.mlpackage
  3. Tiny VAE Decoder -> vae_decoder.mlpackage
  4. Pre-cached Kyoto CLIP style embeddings + exact deterministic Euler schedules -> metadata.npz

At runtime, `coreml_server.py` runs 100% pure Apple CoreML + NumPy (no PyTorch/CLIP overhead!)
to saturate Apple M5 Max GPU + Neural Engine for 15-30 FPS real-time rendering.

Usage:
  # Default: High-detail Depth-Locked SDXL-Turbo + ControlNet-Depth at 1024x576
  python3 neural_renderer/export_coreml.py

  # Ultra-fast 20-35 FPS SD-Turbo at 768x448 (smaller, compiles in ~1 min)
  python3 neural_renderer/export_coreml.py --model stabilityai/sd-turbo --width 768 --height 448 --no-controlnet
"""

import argparse
import os
import shutil
import time
import numpy as np
import torch
import torch.nn as nn
import coremltools as ct
from diffusers import (
    AutoPipelineForImage2Image,
    AutoencoderTiny,
    ControlNetModel,
    EulerDiscreteScheduler,
)

STYLE_PROMPTS = [
    # 0: 雨夜霓虹京都 (< 65 CLIP tokens so zero truncation!)
    (
        "RAW photorealistic 8k night architectural photography of Kyoto Gion street, "
        "glowing five-story Yasaka wooden pagoda centered in background, vermilion canal bridge, "
        "wet cobblestone reflecting warm orange lanterns, dark cedar machiya with glowing shoji windows, "
        "pink cherry blossom trees, Leica 35mm"
    ),
    # 1: 雪后初霁町屋
    (
        "RAW photorealistic 8k winter architectural photography of Kyoto Gion street, "
        "five-story Yasaka wooden pagoda centered in background, fresh white snow on dark kawara tile roofs, "
        "wooden canal bridge, weathered cedar machiya townhouses, snow-laden cherry trees, crisp morning sunlight, Sony A7R V 35mm"
    ),
    # 2: 黄昏樱花鸭川
    (
        "RAW photorealistic golden hour sunset photography of Kyoto Gion street, "
        "five-story Yasaka wooden pagoda centered in background, vermilion canal bridge, blooming pink sakura blossoms, "
        "warm amber sunlight on dark wooden machiya eaves, glowing lanterns, dramatic sunset sky, 35mm film"
    ),
    # 3: 水墨浮世绘京都
    (
        "traditional Japanese ukiyo-e woodblock print of Kyoto Gion street and five-story Yasaka pagoda at twilight, "
        "Hiroshige masterwork, deep indigo sky, warm glowing lanterns, cherry blossom trees, handmade washi paper grain, crisp carved lines"
    ),
]


class TinyVAEEncoderWrapper(nn.Module):
    def __init__(self, vae, scale: float):
        super().__init__()
        self.vae = vae
        self.scale = scale

    def forward(self, x):
        return self.vae.encode(x).latents * self.scale


class TinyVAEDecoderWrapper(nn.Module):
    def __init__(self, vae, scale: float):
        super().__init__()
        self.vae = vae
        self.scale = scale

    def forward(self, z):
        return self.vae.decode(z / self.scale).sample


class FusedSDXLDepthUNet(nn.Module):
    """Fuses ControlNet-Depth + SDXL UNet into ONE CoreML MLProgram for maximum graph fusion."""

    def __init__(self, unet, controlnet, control_scale: float):
        super().__init__()
        self.unet = unet
        self.controlnet = controlnet
        self.control_scale = float(control_scale)

    def forward(self, sample, timestep, encoder_hidden_states, text_embeds, time_ids, depth_cond):
        added_cond = {"text_embeds": text_embeds, "time_ids": time_ids}
        if self.controlnet is not None:
            down_res, mid_res = self.controlnet(
                sample,
                timestep,
                encoder_hidden_states=encoder_hidden_states,
                controlnet_cond=depth_cond,
                conditioning_scale=self.control_scale,
                added_cond_kwargs=added_cond,
                return_dict=False,
            )
            return self.unet(
                sample,
                timestep,
                encoder_hidden_states=encoder_hidden_states,
                down_block_additional_residuals=down_res,
                mid_block_additional_residual=mid_res,
                added_cond_kwargs=added_cond,
                return_dict=False,
            )[0]
        return self.unet(
            sample,
            timestep,
            encoder_hidden_states=encoder_hidden_states,
            added_cond_kwargs=added_cond,
            return_dict=False,
        )[0]


class SDUNetWrapper(nn.Module):
    def __init__(self, unet):
        super().__init__()
        self.unet = unet

    def forward(self, sample, timestep, encoder_hidden_states):
        return self.unet(
            sample,
            timestep,
            encoder_hidden_states=encoder_hidden_states,
            return_dict=False,
        )[0]


def _patch_coreml_numpy2_cast():
    """Fix coremltools + NumPy 2.x TypeError on 1-element ndarray -> int/float scalar casts."""
    import coremltools.converters.mil.frontend.torch.ops as ct_ops
    from coremltools.converters.mil import Builder as mb

    if getattr(ct_ops, "_kyoto_np2_patched", False):
        return
    orig_cast = ct_ops._cast

    def patched_cast(context, node, dtype, dtype_name):
        x = context[node.inputs[0]]
        if x.val is not None and isinstance(x.val, np.ndarray) and x.val.size == 1:
            res = mb.const(val=dtype(x.val.item()), name=node.name)
            context.add(res, node.name)
            return
        return orig_cast(context, node, dtype, dtype_name)

    ct_ops._cast = patched_cast
    ct_ops._kyoto_np2_patched = True


def convert_and_save(traced_mod, inputs, outputs, save_path: str):
    _patch_coreml_numpy2_cast()
    t0 = time.time()
    print(f"[COREML] Converting -> {save_path} ...")
    mlmodel = ct.convert(
        traced_mod,
        convert_to="mlprogram",
        inputs=inputs,
        outputs=outputs,
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
    )
    mlmodel.save(save_path)
    print(f"[COREML] Saved {save_path} in {time.time() - t0:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="Compile Kyoto Neural Renderer to Apple CoreML (.mlpackage)")
    parser.add_argument("--model", default="stabilityai/sdxl-turbo", help="Base diffusion model ID")
    parser.add_argument(
        "--controlnet",
        default="diffusers/controlnet-depth-sdxl-1.0-small",
        help="SDXL Depth ControlNet ID",
    )
    parser.add_argument("--no-controlnet", action="store_true", help="Export UNet without ControlNet")
    parser.add_argument("--control-scale", type=float, default=0.85, help="Baked ControlNet-Depth lock scale")
    parser.add_argument("--width", type=int, default=1024, help="Static compiled width (multiple of 64)")
    parser.add_argument("--height", type=int, default=576, help="Static compiled height (multiple of 64)")
    parser.add_argument(
        "--out-dir",
        default="neural_renderer/coreml_bundle",
        help="Output directory for compiled .mlpackage bundle",
    )
    parser.add_argument(
        "--prompts-only",
        action="store_true",
        help="Only re-encode STYLE_PROMPTS into an existing bundle's metadata.npz (seconds; no model re-export)",
    )
    args = parser.parse_args()

    if args.prompts_only:
        update_prompt_embeddings(args.model, args.out_dir)
        return

    # Convert into a staging dir and publish only after every artifact succeeds, so a failed
    # re-export never leaves new metadata next to stale fixed-shape .mlpackage files.
    stage_dir = args.out_dir.rstrip("/") + ".staging"
    shutil.rmtree(stage_dir, ignore_errors=True)
    os.makedirs(stage_dir)
    is_sdxl = "sdxl" in args.model.lower()
    use_cn = is_sdxl and not args.no_controlnet
    w, h = args.width, args.height
    lw, lh = w // 8, h // 8

    print(f"[COREML] Loading {args.model} on CPU float32 for clean TorchScript tracing...")
    try:
        pipe = AutoPipelineForImage2Image.from_pretrained(args.model, dtype=torch.float32)
    except TypeError:
        pipe = AutoPipelineForImage2Image.from_pretrained(args.model, torch_dtype=torch.float32)

    tae_id = "madebyollin/taesdxl" if is_sdxl else "madebyollin/taesd"
    print(f"[COREML] Loading Tiny VAE ({tae_id})...")
    try:
        tiny_vae = AutoencoderTiny.from_pretrained(tae_id, dtype=torch.float32).eval()
    except TypeError:
        tiny_vae = AutoencoderTiny.from_pretrained(tae_id, torch_dtype=torch.float32).eval()

    controlnet = None
    if use_cn:
        print(f"[COREML] Loading ControlNet-Depth ({args.controlnet})...")
        try:
            controlnet = ControlNetModel.from_pretrained(
                args.controlnet, dtype=torch.float32, use_safetensors=True
            ).eval()
        except TypeError:
            controlnet = ControlNetModel.from_pretrained(
                args.controlnet, torch_dtype=torch.float32, use_safetensors=True
            ).eval()

    # 1. Pre-encode all 4 Kyoto style CLIP embeddings + exact deterministic Euler schedules
    print("[COREML] Pre-computing CLIP embeddings & deterministic Euler schedules...")
    prompt_list, pooled_list = encode_style_prompts(pipe, is_sdxl)

    sched = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    sched_data = {}
    for total_steps in (1, 2, 3, 4):
        sched.set_timesteps(total_steps)
        sched_data[f"timesteps_{total_steps}"] = sched.timesteps.cpu().numpy().astype(np.float32)
        sched_data[f"sigmas_{total_steps}"] = sched.sigmas.cpu().numpy().astype(np.float32)

    vae_scale = float(getattr(pipe.vae.config, "scaling_factor", 0.13025 if is_sdxl else 0.18215))
    # TAESD/TAESDXL latents are already in diffusion latent space (scaling_factor = 1.0);
    # baking the full-VAE factor would shrink latents ~7.7x and wreck the UNet input.
    tae_scale = float(getattr(tiny_vae.config, "scaling_factor", 1.0))
    meta = {
        "width": np.array([w], dtype=np.int32),
        "height": np.array([h], dtype=np.int32),
        "is_sdxl": np.array([1 if is_sdxl else 0], dtype=np.int32),
        "use_controlnet": np.array([1 if use_cn else 0], dtype=np.int32),
        "vae_scale": np.array([vae_scale], dtype=np.float32),
        "vae_baked_scale": np.array([tae_scale], dtype=np.float32),
        "prompt_embeds": np.stack(prompt_list, axis=0),
        **sched_data,
    }
    if is_sdxl:
        meta["pooled_embeds"] = np.stack(pooled_list, axis=0)
    meta_path = os.path.join(stage_dir, "metadata.npz")
    np.savez(meta_path, **meta)
    print(f"[COREML] Saved {meta_path}")

    # 2. Trace & Compile Tiny VAE Encoder
    print(f"[COREML] Tracing Tiny VAE Encoder ({w}x{h})...")
    with torch.no_grad():
        enc_wrap = TinyVAEEncoderWrapper(tiny_vae, tae_scale).eval()
        dummy_img = torch.randn(1, 3, h, w, dtype=torch.float32)
        traced_enc = torch.jit.trace(enc_wrap, (dummy_img,), check_trace=False)
    convert_and_save(
        traced_enc,
        inputs=[ct.TensorType(name="image", shape=(1, 3, h, w), dtype=np.float16)],
        outputs=[ct.TensorType(name="latents", dtype=np.float16)],
        save_path=os.path.join(stage_dir, "vae_encoder.mlpackage"),
    )

    # 3. Trace & Compile Tiny VAE Decoder
    print(f"[COREML] Tracing Tiny VAE Decoder ({lw}x{lh} -> {w}x{h})...")
    with torch.no_grad():
        dec_wrap = TinyVAEDecoderWrapper(tiny_vae, tae_scale).eval()
        dummy_lat = torch.randn(1, 4, lh, lw, dtype=torch.float32)
        traced_dec = torch.jit.trace(dec_wrap, (dummy_lat,), check_trace=False)
    convert_and_save(
        traced_dec,
        inputs=[ct.TensorType(name="latents", shape=(1, 4, lh, lw), dtype=np.float16)],
        outputs=[ct.TensorType(name="image", dtype=np.float16)],
        save_path=os.path.join(stage_dir, "vae_decoder.mlpackage"),
    )

    # 4. Trace & Compile Fused UNet (+ ControlNet-Depth)
    pipe.unet.eval()
    p_shape = prompt_list[0].shape
    print(f"[COREML] Tracing UNet (is_sdxl={is_sdxl}, controlnet={use_cn}, latent={lw}x{lh})...")
    with torch.no_grad():
        dummy_sample = torch.randn(1, 4, lh, lw, dtype=torch.float32)
        dummy_t = torch.tensor([500.0], dtype=torch.float32)
        dummy_enc = torch.randn(*p_shape, dtype=torch.float32)

        if is_sdxl:
            fused = FusedSDXLDepthUNet(pipe.unet, controlnet, args.control_scale).eval()
            dummy_pool = torch.randn(*pooled_list[0].shape, dtype=torch.float32)
            dummy_time = torch.tensor([[float(h), float(w), 0.0, 0.0, float(h), float(w)]], dtype=torch.float32)
            dummy_depth = torch.rand(1, 3, h, w, dtype=torch.float32)
            traced_unet = torch.jit.trace(
                fused,
                (dummy_sample, dummy_t, dummy_enc, dummy_pool, dummy_time, dummy_depth),
                check_trace=False,
            )
            unet_inputs = [
                ct.TensorType(name="sample", shape=(1, 4, lh, lw), dtype=np.float16),
                ct.TensorType(name="timestep", shape=(1,), dtype=np.float16),
                ct.TensorType(name="encoder_hidden_states", shape=p_shape, dtype=np.float16),
                ct.TensorType(name="text_embeds", shape=pooled_list[0].shape, dtype=np.float16),
                ct.TensorType(name="time_ids", shape=(1, 6), dtype=np.float16),
                ct.TensorType(name="depth_cond", shape=(1, 3, h, w), dtype=np.float16),
            ]
        else:
            wrapped = SDUNetWrapper(pipe.unet).eval()
            traced_unet = torch.jit.trace(
                wrapped, (dummy_sample, dummy_t, dummy_enc), check_trace=False
            )
            unet_inputs = [
                ct.TensorType(name="sample", shape=(1, 4, lh, lw), dtype=np.float16),
                ct.TensorType(name="timestep", shape=(1,), dtype=np.float16),
                ct.TensorType(name="encoder_hidden_states", shape=p_shape, dtype=np.float16),
            ]

    convert_and_save(
        traced_unet,
        inputs=unet_inputs,
        outputs=[ct.TensorType(name="noise_pred", dtype=np.float16)],
        save_path=os.path.join(stage_dir, "unet_control.mlpackage"),
    )

    publish_bundle(stage_dir, args.out_dir)
    print(f"\n[COREML] All done! Launch real-time server with:")
    print(f"         python3 neural_renderer/coreml_server.py --bundle {args.out_dir}")



def encode_style_prompts(pipe, is_sdxl: bool):
    prompt_list, pooled_list = [], []
    with torch.no_grad():
        for p in STYLE_PROMPTS:
            enc = pipe.encode_prompt(
                prompt=p,
                device="cpu",
                num_images_per_prompt=1,
                do_classifier_free_guidance=False,
            )
            prompt_list.append(enc[0].cpu().numpy().astype(np.float16))
            if is_sdxl:
                pooled_list.append(enc[2].cpu().numpy().astype(np.float16))
    return prompt_list, pooled_list


def update_prompt_embeddings(model_id: str, bundle_dir: str):
    """Refresh prompt embeddings in place; the compiled UNet takes them as runtime inputs."""
    meta_path = os.path.join(bundle_dir, "metadata.npz")
    meta = dict(np.load(meta_path))
    is_sdxl = bool(meta["is_sdxl"][0])
    print(f"[COREML] Loading text encoders from {model_id}...")
    try:
        pipe = AutoPipelineForImage2Image.from_pretrained(model_id, dtype=torch.float32)
    except TypeError:
        pipe = AutoPipelineForImage2Image.from_pretrained(model_id, torch_dtype=torch.float32)
    prompt_list, pooled_list = encode_style_prompts(pipe, is_sdxl)
    meta["prompt_embeds"] = np.stack(prompt_list, axis=0)
    if is_sdxl:
        meta["pooled_embeds"] = np.stack(pooled_list, axis=0)
    tmp_path = meta_path + ".tmp.npz"
    np.savez(tmp_path, **meta)
    os.replace(tmp_path, meta_path)
    print(f"[COREML] Updated {len(prompt_list)} style embeddings in {meta_path}")


BUNDLE_ARTIFACTS = ("metadata.npz", "vae_encoder.mlpackage", "vae_decoder.mlpackage", "unet_control.mlpackage")


def publish_bundle(stage_dir: str, out_dir: str):
    """Swap a fully converted staging bundle into `out_dir` (previous artifacts are replaced)."""
    os.makedirs(out_dir, exist_ok=True)
    for name in BUNDLE_ARTIFACTS:
        dst = os.path.join(out_dir, name)
        if os.path.isdir(dst):
            shutil.rmtree(dst)
        elif os.path.exists(dst):
            os.remove(dst)
        shutil.move(os.path.join(stage_dir, name), dst)
    shutil.rmtree(stage_dir, ignore_errors=True)
    print(f"[COREML] Published bundle to {out_dir}")


if __name__ == "__main__":
    main()
