"""Component shape, initialization and gradient checks with synthetic tensors."""
import unittest

import torch
from models.egsa import EGSA
from models.lprm_align_up import LPRMAlignUp, reassemble
from models.lqe import LQE, decode
from models.losses import distribution_focal, quality_focal


class ModuleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        torch.set_num_threads(2)

    def test_attention_compression(self):
        model = EGSA(32, 16, 4, 32)
        x = torch.randn(2, 32, 8, 12, requires_grad=True)
        y = model(x)
        self.assertEqual(y.shape, x.shape)
        self.assertEqual(model.key(model.split(x).chunk(2, 1)[1]).shape[-2:], (2, 3))
        y.mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_uniform_source(self):
        x = torch.ones(1, 3, 4, 4)
        logits = torch.randn(1, 9, 8, 8, requires_grad=True)
        z = reassemble(x, logits, 2)
        torch.testing.assert_close(z, torch.ones_like(z))
        z.sum().backward()
        self.assertLess(logits.grad.abs().max().item(), 1e-6)

    def test_guidance_skip(self):
        for ratio in (1, 2):
            net = LPRMAlignUp(2, 2, 3, 4, ratio)
            guide = torch.randn(1, 2, ratio * 4, ratio * 4, requires_grad=True)
            out = net(torch.zeros(1, 2, 4, 4), guide)
            out.sum().backward()
            expected = net.skip.weight.detach().sum(0).expand_as(guide)
            torch.testing.assert_close(guide.grad, expected)

    def test_relation_derivative(self):
        x = torch.arange(9.).reshape(1, 1, 3, 3)
        logits = torch.randn(1, 9, 3, 3, requires_grad=True)
        z = reassemble(x, logits, 1)[0, 0, 1, 1]
        z.backward()
        expected = logits.detach()[0, :, 1, 1].softmax(0) * (x.flatten() - z.detach())
        torch.testing.assert_close(logits.grad[0, :, 1, 1], expected)

    def test_quality_gradient(self):
        head = LQE()
        edge = torch.randn(3, 4, 16, requires_grad=True)
        raw = torch.randn(3, 3)
        torch.testing.assert_close(head(raw, edge), raw)
        with torch.no_grad():
            head.mlp[-1].weight.fill_(.1)
        corrected = head(raw, edge)
        self.assertTrue(torch.equal(raw.argsort(), corrected.argsort()))
        target = torch.tensor([.8, .6, .4], requires_grad=True)
        quality_focal(corrected, torch.tensor([0, 1, 2]), target).sum().backward()
        self.assertIsNone(target.grad)
        self.assertGreater(edge.grad.abs().sum().item(), 0)

    def test_decoded_variance(self):
        anchors = torch.tensor([[128., 256.]])
        boxes, centers, raw = decode(torch.zeros(1, 4, 16), anchors, 8, (0.5, 1.))
        torch.testing.assert_close(centers, anchors)
        torch.testing.assert_close(boxes, torch.tensor([[68., 196., 188., 316.]]))
        # Discrete uniform variance is (16^2 - 1) / 12 = 21.25.
        torch.testing.assert_close(raw[0], torch.diag(torch.tensor([2720., 680.])))

    def test_dfl_endpoints(self):
        value = distribution_focal(torch.zeros(3, 16), torch.tensor([0., 3.4, 15.]))
        torch.testing.assert_close(value, torch.full((3,), 16.).log())

    def test_half_precision_decode_at_all_strides(self):
        for dtype in (torch.float16, torch.bfloat16):
            edges = torch.zeros(1, 4, 16, dtype=dtype, requires_grad=True)
            anchor = torch.tensor([[320., 320.]], dtype=dtype)
            for stride, variance in ((8, 6120.), (16, 24480.), (32, 97920.)):
                with self.subTest(dtype=dtype, stride=stride):
                    _, center, raw = decode(edges, anchor, stride, (1/3, 1/3))
                    torch.testing.assert_close(center, anchor.float())
                    torch.testing.assert_close(raw[0], variance * torch.eye(2))
                    self.assertTrue(torch.isfinite(raw).all())
            raw.mean().backward()
            self.assertTrue(torch.isfinite(edges.grad).all())

    def test_jacobian_under_autocast(self):
        edges = torch.zeros(2, 4, 16, dtype=torch.float16)
        j = torch.tensor([[1., .25], [.5, 1.]], dtype=torch.float16)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            _, _, raw = decode(edges, torch.zeros(2, 2), 32, (1/3, 1/3), j)
        expected = 97920. * (j.float() @ j.float().T)
        torch.testing.assert_close(raw, expected.expand(2, 2, 2))

    def test_mixed_precision_quality_focal(self):
        labels = torch.tensor([2, -1, 1])
        for dtype in (torch.float16, torch.bfloat16):
            logits = torch.randn(3, 3, dtype=dtype, requires_grad=True)
            iou = torch.tensor([.76, .0, .64], requires_grad=True)
            loss = quality_focal(logits, labels, iou)
            reference = quality_focal(logits.detach().float(), labels, iou.detach())
            torch.testing.assert_close(loss, reference)
            loss.sum().backward()
            self.assertTrue(torch.isfinite(logits.grad).all())
            self.assertIsNone(iou.grad)
