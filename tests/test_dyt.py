"""Смысловые проверки: авторский эталон, градиенты, отсутствие нормализации."""
import json
import unittest
from pathlib import Path
import torch
from torch import nn
from src.dyt import DyT
from src.model import TinyViT, load_official


class DyTTests(unittest.TestCase):
    def test_reference_outputs_and_gradients(self):
        official = load_official().DynamicTanh
        torch.manual_seed(2025)
        for channels_last, shape in [(True, (2, 5, 4)), (False, (2, 4, 3, 3))]:
            ours = DyT(4, channels_last=channels_last).double()
            ref = official(4, channels_last).double()
            with torch.no_grad():
                ours.alpha.fill_(0.7)
                ours.scale.copy_(torch.randn(4, dtype=torch.float64))
                ours.shift.copy_(torch.randn(4, dtype=torch.float64))
                ref.alpha.copy_(ours.alpha)
                ref.weight.copy_(ours.scale)
                ref.bias.copy_(ours.shift)
            x = torch.randn(shape, dtype=torch.float64, requires_grad=True)
            z = x.detach().clone().requires_grad_(True)
            out, expected = ours(x), ref(z)
            torch.testing.assert_close(out, expected, rtol=1e-12, atol=1e-12)
            out.square().sum().backward()
            expected.square().sum().backward()
            torch.testing.assert_close(x.grad, z.grad, rtol=1e-12, atol=1e-12)
            for a, b in [(ours.alpha, ref.alpha), (ours.scale, ref.weight), (ours.shift, ref.bias)]:
                torch.testing.assert_close(a.grad, b.grad, rtol=1e-12, atol=1e-12)

    def test_numerical_gradient(self):
        layer = DyT(3).double()
        x = torch.randn(2, 2, 3, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(layer, (x,), eps=1e-6, atol=1e-5))

    def test_no_cross_element_dependency(self):
        # Изменение другого канала не должно менять выход выбранного элемента.
        layer = DyT(3)
        x = torch.tensor([[1., 2., 3.]])
        changed = x.clone()
        changed[0, 2] = 1000.
        self.assertEqual(layer(x)[0, 0].item(), layer(changed)[0, 0].item())
        self.assertNotEqual(nn.LayerNorm(3)(x)[0, 0].item(), nn.LayerNorm(3)(changed)[0, 0].item())

    def test_full_model_equivalence_and_backbone(self):
        torch.manual_seed(11)
        ours = TinyViT("own")
        torch.manual_seed(11)
        ref = TinyViT("official")
        torch.manual_seed(11)
        baseline = TinyViT("ln")
        self.assertFalse(any(isinstance(m, nn.LayerNorm) for m in ours.modules()))
        self.assertFalse(any(isinstance(m, nn.LayerNorm) for m in ref.modules()))
        self.assertEqual(sum(isinstance(m, DyT) for m in ours.modules()), 5)
        torch.testing.assert_close(ours.patch_embed.weight, baseline.patch_embed.weight, rtol=0, atol=0)
        for a, b in zip(ours.blocks, baseline.blocks):
            torch.testing.assert_close(a.attn.in_proj_weight, b.attn.in_proj_weight, rtol=0, atol=0)
        x = torch.randn(4, 1, 28, 28)
        ours.eval()
        ref.eval()
        torch.testing.assert_close(ours(x), ref(x), rtol=0, atol=0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
