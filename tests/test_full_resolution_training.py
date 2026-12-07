from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from PIL import Image
import torch
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

from diffsynth.models.wan_video_dit import WanModel
from diffsynth.pipelines.wan_video import model_fn_wan_video
from forward_precision import WanSDPAttention, denoiser_forward
from fp32_adamw import FP32AdamW
from large_dit import WanDenoiser
from solar_pairs import fit_frame, read_ref
from training_recovery import capture_training_state, learning_rate_at_step, load_training_state, training_state_path


class FullResolutionTrainingTests(unittest.TestCase):
    def test_forward_bf16_with_fp32_replay_and_parameter_gradients(self):
        model = nn.Linear(8, 4)
        inputs = torch.randn(3, 8)
        target = torch.randn(3, 4)
        calls = []

        def forward(x, time, context):
            output = model(x)
            calls.append((torch.is_grad_enabled(), output.dtype))
            return output

        prediction = denoiser_forward(forward, inputs, None, None)
        self.assertEqual(prediction.dtype, torch.float32)
        incoming = 2 * (prediction.detach() - target) / prediction.numel()
        (prediction - target).square().mean().backward()
        self.assertEqual(calls, [(False, torch.bfloat16), (True, torch.float32)])
        torch.testing.assert_close(model.weight.grad, incoming.T @ inputs)

    def test_wan_fp32_replay_with_block_checkpoint(self):
        dit = WanModel(dim=24, in_dim=4, ffn_dim=48, out_dim=4, text_dim=8, freq_dim=8,
                       eps=1e-6, patch_size=(1, 2, 2), num_heads=1, num_layers=2,
                       has_image_input=False, seperated_timestep=True, require_vae_embedding=False,
                       require_clip_embedding=False, fuse_vae_embedding_in_latents=True)
        for index, block in enumerate(dit.blocks):
            for attention in (block.self_attn, block.cross_attn):
                attention.attn = WanSDPAttention(attention.num_heads)
            dit.blocks[index] = checkpoint_wrapper(block)
        model = WanDenoiser(dit, model_fn_wan_video)
        video = torch.randn(1, 4, 3, 4, 4)
        text = torch.randn(1, 6, 8)
        time = torch.tensor([660.])
        prediction = denoiser_forward(model, video, time, text)
        prediction.square().mean().backward()
        self.assertEqual(prediction.shape, video.shape)
        for param in model.parameters():
            self.assertEqual(param.grad.dtype, torch.float32)
            self.assertTrue(torch.isfinite(param.grad).all())

    def test_warmup_only(self):
        cfg = {"learning_rate": 2e-5, "lr_warmup_steps": 100}
        self.assertAlmostEqual(learning_rate_at_step(cfg, 1), 2e-7, places=15)
        self.assertEqual(learning_rate_at_step(cfg, 100), 2e-5)
        self.assertEqual(learning_rate_at_step(cfg, 1500), 2e-5)
        self.assertEqual(learning_rate_at_step({"learning_rate": 1e-5}, 1), 1e-5)

    def test_native_pixels_and_rejects_wrong_dimensions(self):
        image = Image.new("RGB", (1344, 768), "red")
        image.putpixel((0, 0), (1, 2, 3))
        sample = BytesIO()
        image.save(sample, format="PNG")
        sample.seek(0)
        reference = read_ref(sample, (1344, 768), require_native_size=True)
        self.assertEqual(reference.tobytes(), image.tobytes())
        low_res = Image.new("RGB", (576, 320))
        with self.assertRaisesRegex(ValueError, "native size"):
            fit_frame(low_res, (1344, 768), Image.Resampling.BICUBIC, True, "proxy")

    def test_adamw_ema_and_checkpoint_are_fp32(self):
        weights = nn.Parameter(torch.tensor([1., -0.5]))
        reference = nn.Parameter(weights.detach().clone())
        optimizer = FP32AdamW([weights], lr=0.01, weight_decay=0.01, ema_decay=0.995)
        expected = torch.optim.AdamW([reference], lr=0.01, weight_decay=0.01)
        ema = None
        for grad in (torch.tensor([0.2, -0.5]), torch.tensor([0.1, 0.6])):
            weights.grad = reference.grad = grad
            optimizer.step()
            expected.step()
            ema = reference.detach().clone() if ema is None else ema.lerp_(reference.detach(), 0.005)
        torch.testing.assert_close(weights, reference)
        snapshot = weights.detach().clone()
        with optimizer.ema_parameters():
            torch.testing.assert_close(weights, ema)
        self.assertTrue(torch.equal(weights, snapshot))
        with TemporaryDirectory() as folder:
            checkpoint = Path(folder)
            cfg = {"max_steps": 2}
            state = capture_training_state(optimizer, SimpleNamespace(), weights.device, cfg, step=2, world_size=1)
            torch.save(state, training_state_path(checkpoint, 0))
            restored = FP32AdamW([weights], lr=0.01, weight_decay=0.01, ema_decay=0.995)
            load_training_state(checkpoint, restored, cfg, step=2, rank=0, world_size=1)
            for key in ("exp_avg", "exp_avg_sq", "ema"):
                self.assertEqual(restored.state[weights][key].dtype, torch.float32)
                torch.testing.assert_close(restored.state[weights][key], optimizer.state[weights][key])


if __name__ == "__main__":
    unittest.main()
