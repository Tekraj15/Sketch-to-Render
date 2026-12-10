import numpy as np
import pytest
import torch
from diffusers import ControlNetModel
from diffusers.models.controlnet import ControlNetOutput

from src.engine import coreml_engine
from src.engine.coreml_engine import (CoreMLControlNetWrapper, CoreMLEngine, NUM_DOWN_RESIDUALS,
                                      sanitize_input)

CONFIG = {"_class_name": "ControlNetModel", "global_pool_conditions": False, "in_channels": 4}


class FakeCoreMLControlNet:
    """Mimics CoreMLModel: batch-2 compiled inputs; residual i is +(i+1) in row 0 and -(i+1) in row 1."""

    def __init__(self, batch=2):
        self.expected_inputs = {
            "sample": {"shape": [batch, 4, 64, 64], "dtype": "float16"},
            "timestep": {"shape": [batch], "dtype": "float16"},
            "encoder_hidden_states": {"shape": [batch, 768, 1, 77], "dtype": "float16"},
            "controlnet_cond": {"shape": [batch, 3, 512, 512], "dtype": "float16"},
        }
        self.calls = []

    def predict(self, inputs):
        self.calls.append(inputs)
        return {f"additional_residual_{i}": np.stack([np.full((2, 2), i + 1.0), np.full((2, 2), -(i + 1.0))])
                .astype(np.float32) for i in range(NUM_DOWN_RESIDUALS + 1)}


def _inputs(batch):
    return dict(sample=torch.randn(batch, 4, 64, 64), timestep=torch.tensor(759.0),
                encoder_hidden_states=torch.randn(batch, 77, 768),
                controlnet_cond=torch.rand(batch, 3, 512, 512))


# ---------- shared helpers ----------
def test_sanitize_scalar_timestep_is_expanded_padded_and_cast():
    out = sanitize_input(torch.tensor(759.0), {"shape": [2], "dtype": "float16"})
    assert out.shape == (2,) and out.dtype == np.float16 and np.all(out == 759)


def test_sanitize_text_embeddings_to_ane_layout():
    ehs = torch.randn(1, 77, 768)
    out = sanitize_input(ehs, {"shape": [2, 768, 1, 77], "dtype": "float16"})
    assert out.shape == (2, 768, 1, 77)
    np.testing.assert_allclose(out[0, :, 0, 5], ehs[0, 5].numpy().astype(np.float16))


def test_sanitize_keeps_a_full_cfg_batch_unchanged():
    ehs = torch.stack([torch.zeros(77, 768), torch.ones(77, 768)])   # [uncond, cond]
    out = sanitize_input(ehs, {"shape": [2, 768, 1, 77], "dtype": "float16"})
    assert out.shape == (2, 768, 1, 77) and np.all(out[0] == 0) and np.all(out[1] == 1)


def test_sanitize_leaves_batch_one_targets_alone():
    out = sanitize_input(torch.tensor(759.0), {"shape": [1], "dtype": "float32"})
    assert out.shape == (1,)


# ---------- wrapper ----------
def test_wrapper_satisfies_pipeline_type_contract():
    cn = CoreMLControlNetWrapper(FakeCoreMLControlNet(), CONFIG)
    assert isinstance(cn, ControlNetModel)
    assert cn.config.global_pool_conditions is False
    assert "_class_name" not in cn.config
    assert cn.dtype == torch.float32 and cn.device == torch.device("cpu")
    assert sum(p.numel() for p in cn.parameters()) == 0   # no PyTorch weights allocated


def test_config_gets_init_defaults_like_controlnetmodel():
    # lllyasviel/sd-controlnet-scribble's config.json predates `global_pool_conditions`;
    # ControlNetModel.__init__ fills such keys from its signature defaults, so must the wrapper.
    cn = CoreMLControlNetWrapper(FakeCoreMLControlNet(), {"_class_name": "ControlNetModel", "in_channels": 4})
    assert cn.config.global_pool_conditions is False
    assert cn.config.in_channels == 4 and cn.config.conditioning_channels == 3


def test_batch1_is_padded_then_sliced_and_scaled():
    fake = FakeCoreMLControlNet()
    cn = CoreMLControlNetWrapper(fake, CONFIG)
    down, mid = cn(**_inputs(1), conditioning_scale=0.5, return_dict=False)
    sent = fake.calls[-1]
    assert sent["sample"].shape == (2, 4, 64, 64) and sent["sample"].dtype == np.float16
    assert sent["encoder_hidden_states"].shape == (2, 768, 1, 77)
    assert sent["controlnet_cond"].shape == (2, 3, 512, 512)
    assert len(down) == NUM_DOWN_RESIDUALS
    assert all(d.shape[0] == 1 for d in down) and mid.shape[0] == 1
    assert torch.allclose(down[3], torch.full((1, 2, 2), 4 * 0.5))       # residual 3, row 0, scaled
    assert torch.allclose(mid, torch.full((1, 2, 2), 13 * 0.5))          # residual 12 is the mid block
    assert all(d.dtype == torch.float32 for d in down)


def test_batch2_cfg_is_passed_through():
    fake = FakeCoreMLControlNet()
    down, mid = CoreMLControlNetWrapper(fake, CONFIG)(**_inputs(2), return_dict=False)
    assert mid.shape[0] == 2 and torch.all(mid[1] == -13)


def test_return_dict_and_guess_mode():
    cn = CoreMLControlNetWrapper(FakeCoreMLControlNet(), CONFIG)
    out = cn(**_inputs(1))
    assert isinstance(out, ControlNetOutput) and len(out.down_block_res_samples) == NUM_DOWN_RESIDUALS
    with pytest.raises(NotImplementedError):
        cn(**_inputs(1), guess_mode=True)


# ---------- engine wiring ----------
def test_engine_fails_loudly_when_coreml_controlnet_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="coreml_compiler"):
        CoreMLEngine(model_dir=str(tmp_path), controlnet_backend="coreml")


def test_engine_rejects_unknown_backend(tmp_path):
    with pytest.raises(ValueError):
        CoreMLEngine(model_dir=str(tmp_path), controlnet_backend="tpu")


def test_engine_rejects_unknown_compute_unit(tmp_path):
    with pytest.raises(ValueError, match="compute_unit"):
        CoreMLEngine(model_dir=str(tmp_path), compute_unit="NE_ONLY")


def test_engine_rejects_unknown_component_units(tmp_path):
    with pytest.raises(ValueError, match="vae_unit"):
        CoreMLEngine(model_dir=str(tmp_path), vae_unit="GPU")
    with pytest.raises(ValueError, match="text_encoder_unit"):
        CoreMLEngine(model_dir=str(tmp_path), text_encoder_unit="NE")


def _fake_engine_build(tmp_path, monkeypatch, **engine_kwargs):
    """Run CoreMLEngine.__init__ end to end with no models: records {model file: compute unit}."""
    from types import SimpleNamespace
    from diffusers import LCMScheduler
    prefix = "Stable_Diffusion_version_runwayml_stable-diffusion-v1-5_"
    for name in ("ControlNet", f"{prefix}text_encoder", f"{prefix}vae_decoder",
                 f"{prefix}unet_chunk1", f"{prefix}unet_chunk2"):
        (tmp_path / f"{name}.mlpackage").mkdir()
    placed = {}

    def fake_coreml_model(path, compute_unit):
        placed[path.split("/")[-1].replace(prefix, "")] = compute_unit
        return FakeCoreMLControlNet(batch=2)

    fake_pipe = SimpleNamespace(text_encoder=None, unet=None, vae=SimpleNamespace(decode=None),
                                scheduler=SimpleNamespace(config=LCMScheduler().config))
    fake_pipe.to = lambda device: fake_pipe
    monkeypatch.setattr(coreml_engine, "CoreMLModel", fake_coreml_model)
    monkeypatch.setattr(coreml_engine.StableDiffusionControlNetPipeline, "from_pretrained",
                        staticmethod(lambda *a, **k: fake_pipe))
    CoreMLEngine(model_dir=str(tmp_path), **engine_kwargs)
    return placed


def test_engine_default_placement_keeps_only_per_step_models_on_ane(tmp_path, monkeypatch):
    placed = _fake_engine_build(tmp_path, monkeypatch)
    assert placed == {"ControlNet.mlpackage": "CPU_AND_NE", "unet_chunk1.mlpackage": "CPU_AND_NE",
                      "unet_chunk2.mlpackage": "CPU_AND_NE", "text_encoder.mlpackage": "CPU_ONLY",
                      "vae_decoder.mlpackage": "CPU_AND_GPU"}


def test_engine_compute_unit_moves_unet_and_controlnet_together(tmp_path, monkeypatch):
    placed = _fake_engine_build(tmp_path, monkeypatch, compute_unit="ALL", vae_unit="CPU_AND_NE")
    assert placed["ControlNet.mlpackage"] == placed["unet_chunk1.mlpackage"] == placed["unet_chunk2.mlpackage"] == "ALL"
    assert placed["vae_decoder.mlpackage"] == "CPU_AND_NE" and placed["text_encoder.mlpackage"] == "CPU_ONLY"


def test_engine_defaults_controlnet_to_cpu_and_ne(tmp_path, monkeypatch):
    units = []

    class StopAfterControlNet(Exception):
        pass

    def fake_coreml_model(path, compute_unit):
        units.append(compute_unit)
        raise StopAfterControlNet  # first Core ML model built is the ControlNet

    (tmp_path / "ControlNet.mlpackage").mkdir()
    monkeypatch.setattr(coreml_engine, "CoreMLModel", fake_coreml_model)
    with pytest.raises(StopAfterControlNet):
        CoreMLEngine(model_dir=str(tmp_path))
    assert units == ["CPU_AND_NE"]


def test_harness_forwards_controlnet_backend(monkeypatch):
    seen = {}

    class Spy:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            self.pipe = None

    monkeypatch.setattr(coreml_engine, "CoreMLEngine", Spy)
    from src.evaluation.engines import build_engine
    build_engine("coreml", {"model_dir": "m", "controlnet_backend": "pytorch", "compute_unit": "ALL",
                            "text_encoder_unit": "CPU_AND_NE", "vae_unit": "CPU_AND_NE"})
    assert seen == {"model_dir": "m", "controlnet_backend": "pytorch", "compute_unit": "ALL",
                    "text_encoder_unit": "CPU_AND_NE", "vae_unit": "CPU_AND_NE"}
    build_engine("coreml", {})
    assert (seen["controlnet_backend"], seen["compute_unit"], seen["text_encoder_unit"], seen["vae_unit"]) == \
        ("coreml", "CPU_AND_NE", "CPU_ONLY", "CPU_AND_GPU")
