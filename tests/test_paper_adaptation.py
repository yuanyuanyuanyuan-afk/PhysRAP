import math
import unittest

import numpy as np
import torch
from torch import nn

from datasets.transforms import augmented_domain
from utils.adaptation import (
    domain_uncertainty, frozen_weights, future_batch_statistics, soft_psd_loss, update_student,
)
from utils.util import augment_time_reversal, cal_psd_hr


class PaperAdaptationTest(unittest.TestCase):
    def test_uncertainty_and_soft_target(self):
        signal = torch.tensor([[1., -1., 2., -2.]])
        psd = torch.tensor([[0.9, 0.1]])
        u = domain_uncertainty(signal, psd, torch.stack([signal, -signal]), torch.stack([psd, psd]))
        torch.testing.assert_close(u[:, 0], torch.tensor([0., (1 - math.exp(-2)) / 2]))
        loss = soft_psd_loss(psd, torch.tensor([[0., 0.5]]))
        torch.testing.assert_close(loss, -0.5 * psd[0, 1].log())

    def test_fisher_diagonal_and_off_diagonal(self):
        gradients = [torch.tensor([0.1, -0.1]), torch.tensor([5., -5.]), torch.tensor([0.5, 0.5])]
        self.assertEqual(frozen_weights(gradients, 1/3, 0), [True, False, False])
        gradients = [torch.tensor([1., 1.]), torch.tensor([10., 10.]), torch.tensor([-8., -8.])]
        self.assertEqual(frozen_weights(gradients, 1/3, 0.5), [True, True, False])

    def test_parameter_step(self):
        params = [torch.ones(1) for _ in range(4)]
        current = [torch.ones(1) for _ in params]
        future = [torch.ones(1), -torch.ones(1), torch.ones(1), torch.zeros(1)]
        update_student(params, current, future, [True, False, False, False], 0.1)
        expected = [1., 1., 1 - 0.1 / (1 + math.exp(math.sqrt(0.5)-1)), 0.95]
        torch.testing.assert_close(torch.cat(params), torch.tensor(expected))

    def test_future_batches_do_not_change_inference_statistics(self):
        layer = nn.BatchNorm1d(3)
        layer(torch.randn(4, 3))
        before = {k: v.clone() for k, v in layer.named_buffers()}
        with future_batch_statistics(layer):
            layer(torch.randn(4, 3) + 100).square().sum().backward()
        for name, buffer in layer.named_buffers():
            torch.testing.assert_close(buffer, before[name])
        self.assertTrue(layer.track_running_stats)
        self.assertIsNotNone(layer.weight.grad)

    def test_domain_transform_preserves_time_and_applies_one_transform_per_recording(self):
        frame = np.linspace(0, 255, 13*15*3, dtype=np.float32).reshape(13, 15, 3)
        frames = np.stack((frame, frame, np.full_like(frame, 255)))
        transformed = augmented_domain(frames)
        self.assertEqual(transformed.shape, (3, 3, 13, 15))
        torch.testing.assert_close(transformed[:, 0], transformed[:, 1])
        torch.testing.assert_close(transformed[:, 2], torch.ones_like(transformed[:, 2]))

    def test_spectrum_and_time_axis(self):
        signal = (2 * torch.pi * 1.2 * torch.arange(160) / 30).sin()
        self.assertEqual(cal_psd_hr(signal, 30, 'hr').item(), 72)
        batch = cal_psd_hr(signal.expand(2, 4, -1), 30, 'psd')
        self.assertEqual(batch.shape, (2, 4, 140))
        torch.testing.assert_close(batch.sum(-1), torch.ones(2, 4))
        clip = torch.arange(24).reshape(1, 1, 4, 2, 3)
        torch.testing.assert_close(augment_time_reversal(clip), clip.flip((2,)))
