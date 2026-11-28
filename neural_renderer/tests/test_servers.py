"""Fast model-free checks for the neural servers (run: python -m unittest discover -s neural_renderer/tests).

coremltools is replaced by an in-process stub so CoreMLKyotoRenderer's full render() path runs
against fake models in milliseconds, on any OS, without downloading or compiling anything.
"""

import os
import sys
import tempfile
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

H, W = 64, 128
LH, LW = H // 8, W // 8
SIGMA_TABLE = {
    1: [14.6, 0.0],
    2: [14.6, 1.61, 0.0],
    3: [14.6, 2.92, 0.93, 0.0],
    4: [14.6, 4.08, 1.61, 0.69, 0.0],
}


class FakeModel:
    """Stands in for ct.models.MLModel; behaviour keyed on the .mlpackage file name."""

    registry = {}

    def __init__(self, path, compute_units=None, **_):
        self.kind = os.path.basename(path).split(".")[0]
        self.calls = []
        FakeModel.registry[self.kind] = self

    def predict(self, inputs):
        self.calls.append(inputs)
        if self.kind == "vae_encoder":
            # Encoder bakes `latent_scale` into its output, like the exported wrappers do.
            return {"latents": np.full((1, 4, LH, LW), FakeModel.latent_scale, dtype=np.float16)}
        if self.kind == "unet_control":
            # Predicting exactly the injected noise makes deterministic Euler land back on the clean latent.
            return {"noise_pred": FakeModel.noise.astype(np.float16)}
        return {"image": np.zeros((1, 3, H, W), dtype=np.float16)}


def install_fake_coremltools():
    ct = types.ModuleType("coremltools")
    ct.ComputeUnit = types.SimpleNamespace(ALL=1, CPU_AND_GPU=2, CPU_AND_NE=3)
    ct.models = types.SimpleNamespace(MLModel=FakeModel)
    sys.modules["coremltools"] = ct


install_fake_coremltools()
import coreml_server  # noqa: E402
import server  # noqa: E402


def write_bundle(dirname, baked_scale=None):
    meta = {
        "width": np.array([W], np.int32),
        "height": np.array([H], np.int32),
        "is_sdxl": np.array([1], np.int32),
        "use_controlnet": np.array([1], np.int32),
        "vae_scale": np.array([0.13025], np.float32),
        "prompt_embeds": np.zeros((4, 1, 4, 8), np.float16),
        "pooled_embeds": np.zeros((4, 1, 8), np.float16),
    }
    if baked_scale is not None:
        meta["vae_baked_scale"] = np.array([baked_scale], np.float32)
    for n, sig in SIGMA_TABLE.items():
        meta[f"timesteps_{n}"] = np.linspace(999, 999 // n, n).astype(np.float32)
        meta[f"sigmas_{n}"] = np.array(sig, np.float32)
    np.savez(os.path.join(dirname, "metadata.npz"), **meta)


def sample_frame():
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
    depth = rng.integers(0, 255, (H, W), dtype=np.uint8)
    return rgb, depth


class CoreMLRendererTest(unittest.TestCase):
    def make_renderer(self, baked_scale):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        write_bundle(tmp.name, baked_scale)
        FakeModel.latent_scale = 0.13025 if baked_scale is None else baked_scale
        r = coreml_server.CoreMLKyotoRenderer(tmp.name, 2, 0.55, "gpu")
        FakeModel.noise = r.fixed_noise
        return r

    def decoder_input(self):
        return FakeModel.registry["vae_decoder"].calls[-1]["latents"].astype(np.float32)

    def test_legacy_bundle_unbakes_full_vae_scale(self):
        # Old exports baked 0.13025 into the Tiny VAE; the server must undo it on both ends.
        r = self.make_renderer(baked_scale=None)
        rgb, depth = sample_frame()
        r.render(rgb, depth, 0, speed_hint=1)
        np.testing.assert_allclose(self.decoder_input(), 0.13025, atol=2e-3)

    def test_fixed_bundle_uses_unit_scale(self):
        r = self.make_renderer(baked_scale=1.0)
        rgb, depth = sample_frame()
        r.render(rgb, depth, 0, speed_hint=1)
        np.testing.assert_allclose(self.decoder_input(), 1.0, atol=2e-2)

    def test_output_is_rgb_plus_captured_depth(self):
        r = self.make_renderer(baked_scale=1.0)
        rgb, depth = sample_frame()
        out = r.render(rgb, depth, 3, speed_hint=2)
        self.assertEqual(out.shape, (H, W, 4))
        self.assertEqual(out.dtype, np.uint8)
        np.testing.assert_array_equal(out[..., 3], depth)

    def test_speed_hint_drops_fast_and_refines_with_hysteresis(self):
        r = self.make_renderer(baked_scale=1.0)
        rgb, depth = sample_frame()
        unet = FakeModel.registry["unet_control"]

        def steps_for(hint):
            before = len(unet.calls)
            r.render(rgb, depth, 0, speed_hint=hint)
            return len(unet.calls) - before

        self.assertEqual(steps_for(1), 1)  # fast camera: drop to 1 step immediately
        self.assertEqual([steps_for(3) for _ in range(5)], [1, 2, 2, 3, 3])  # still: refine gradually
        self.assertEqual(steps_for(2), 2)

    def test_no_hint_falls_back_to_pixel_motion(self):
        r = self.make_renderer(baked_scale=1.0)
        rgb, depth = sample_frame()
        r.render(rgb, depth, 0)
        r.render(255 - rgb, depth, 0)  # huge pixel change -> fastest level
        self.assertEqual(r.level, 0)


class FastDemoRendererTest(unittest.TestCase):
    def test_all_styles_keep_depth_in_alpha(self):
        rgb, depth = sample_frame()
        for style in range(len(server.STYLE_PROMPTS)):
            out = server.FastDemoRenderer().render(rgb, depth, style)
            self.assertEqual(out.shape, (H, W, 4))
            np.testing.assert_array_equal(out[..., 3], depth)


if __name__ == "__main__":
    unittest.main()
