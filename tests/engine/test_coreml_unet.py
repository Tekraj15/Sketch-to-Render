"""CHG-20261014-02: the Core ML UNet wrapper must honour the diffusers UNet contract for both
the CFG-off (batch 1, padded to the compiled batch 2) and CFG (batch 2) paths."""
import numpy as np
import pytest
import torch
from diffusers.models.unets.unet_2d_condition import UNet2DConditionOutput

from src.engine.coreml_engine import CoreMLChunkedUNetWrapper, NUM_DOWN_RESIDUALS

RES_SHAPES = [(320, 64, 64)] * 3 + [(320, 32, 32)] + [(640, 32, 32)] * 2 + [(640, 16, 16)] + \
             [(1280, 16, 16)] * 2 + [(1280, 8, 8)] * 4


class StrictFakeChunk:
    """Core ML stand-in that rejects any input whose shape differs from the compiled description."""

    def __init__(self, expected_inputs, outputs):
        self.expected_inputs = expected_inputs
        self.outputs = outputs
        self.received = None

    def predict(self, inputs):
        for name, meta in self.expected_inputs.items():
            if list(inputs[name].shape) != list(meta["shape"]):
                raise RuntimeError(f"MultiArray shape {inputs[name].shape} does not match {meta['shape']} for {name}")
        self.received = inputs
        return self.outputs


def _chunks(batch=2):
    meta = lambda shape: {"shape": [batch, *shape], "dtype": "float16"}
    c1_in = {"sample": meta((4, 64, 64)), "timestep": {"shape": [batch], "dtype": "float16"},
             "encoder_hidden_states": meta((768, 1, 77)),
             **{f"additional_residual_{i}": meta(s) for i, s in enumerate(RES_SHAPES)}}
    hidden = np.zeros((batch, 8), np.float32)
    c1 = StrictFakeChunk(c1_in, {"hidden": hidden})
    # noise_pred row 0 = +1 (uncond), row 1 = -1 (cond) so slicing mistakes are visible
    noise = np.stack([np.ones((4, 64, 64)), -np.ones((4, 64, 64))]).astype(np.float32)
    c2 = StrictFakeChunk({"encoder_hidden_states": meta((768, 1, 77)), "hidden": {"shape": [batch, 8], "dtype": "float32"}},
                         {"noise_pred": noise})
    return c1, c2


def _call(unet, batch, **kw):
    down = [torch.full((batch, *s), float(i)) for i, s in enumerate(RES_SHAPES[:NUM_DOWN_RESIDUALS])]
    mid = torch.full((batch, *RES_SHAPES[12]), 12.0)
    return unet(torch.randn(batch, 4, 64, 64), torch.tensor(759.0), torch.randn(batch, 77, 768),
                down_block_additional_residuals=down, mid_block_additional_residual=mid, **kw)


def test_cfg_batch2_runs_and_keeps_both_halves():
    c1, c2 = _chunks()
    out = _call(CoreMLChunkedUNetWrapper(c1, c2), batch=2, return_dict=False)
    noise_pred = out[0]                                     # exactly how the pipeline indexes it
    assert noise_pred.shape == (2, 4, 64, 64)
    assert torch.all(noise_pred[0] == 1) and torch.all(noise_pred[1] == -1)
    assert c1.received["timestep"].shape == (2,)            # scalar timestep broadcast to the CFG batch


def test_cfg_off_batch1_is_padded_and_sliced_back():
    c1, c2 = _chunks()
    out = _call(CoreMLChunkedUNetWrapper(c1, c2), batch=1, return_dict=False)
    assert isinstance(out, tuple) and out[0].shape == (1, 4, 64, 64)
    assert torch.all(out[0] == 1)
    assert c1.received["sample"].shape == (2, 4, 64, 64)


def test_residuals_map_to_named_inputs():
    c1, c2 = _chunks()
    _call(CoreMLChunkedUNetWrapper(c1, c2), batch=1, return_dict=False)
    assert np.all(c1.received["additional_residual_3"] == 3)
    assert np.all(c1.received["additional_residual_12"] == 12)   # mid block


def test_return_dict_gives_unet_output():
    c1, c2 = _chunks()
    out = _call(CoreMLChunkedUNetWrapper(c1, c2), batch=2)
    assert isinstance(out, UNet2DConditionOutput) and out.sample.shape == (2, 4, 64, 64)


def test_shape_mismatch_still_surfaces():
    c1, c2 = _chunks()
    with pytest.raises(RuntimeError, match="does not match"):
        CoreMLChunkedUNetWrapper(c1, c2)(torch.randn(3, 4, 64, 64), torch.tensor(759.0), torch.randn(3, 77, 768),
                                         return_dict=False)
