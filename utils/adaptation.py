"""PhysRAP test-time adaptation, equations 3–13."""
from contextlib import contextmanager
import math
import random

import torch
from torch.nn import functional as F

from utils.util import (
    augment_flip, augment_gaussian_noise, augment_time_reversal, cal_psd_hr,
    random_resized_crop,
)


def normalized_distance(reference, views):
    return torch.linalg.vector_norm(
        F.normalize(reference, dim=-1) - F.normalize(views, dim=-1), dim=-1
    )


def domain_uncertainty(reference, reference_psd, views, view_psds):
    temporal = normalized_distance(reference, views)
    spectral = normalized_distance(reference_psd, view_psds)
    return (-torch.expm1(-temporal) - torch.expm1(-spectral)) * 0.5


def frozen_weights(gradients, insensitive_ratio=0.8, correlated_ratio=0.2):
    means = torch.stack([g.mean() for g in gradients])
    sensitivity = torch.stack([g.square().mean() for g in gradients])
    fisher = torch.outer(means, means)
    fisher.diagonal().copy_(sensitivity)
    count = len(gradients)
    seeds = sensitivity.argsort(stable=True)[:round(count * insensitive_ratio)]
    frozen = torch.zeros_like(sensitivity, dtype=torch.bool)
    frozen[seeds] = True
    # Only off-diagonal entries denote correlations to other weights.
    fisher.fill_diagonal_(-torch.inf)
    neighbors = fisher[seeds].argsort(dim=1, descending=True, stable=True)
    frozen[neighbors[:, :round((count - 1) * correlated_ratio)]] = True
    return frozen.tolist()


def soft_psd_loss(predicted_psd, target):
    # Eq. 8 retains the total confidence mass of each individual target.
    return -(target * predicted_psd.clamp_min(1e-12).log()).sum(dim=-1).mean()


@torch.no_grad()
def update_student(parameters, current_grads, future_grads, frozen, lr):
    for param, current, future, skip in zip(parameters, current_grads, future_grads, frozen):
        if skip:
            continue
        current_norm = current.norm()
        future_norm = future.norm()
        dot = torch.sum(current * future)
        norm_product = current_norm * future_norm
        cosine = (dot / norm_product.clamp_min(1e-30)).clamp(-1, 1)
        scale = torch.sigmoid((future_norm / current_norm.clamp_min(1e-30))
                              * (cosine - math.sqrt(0.5)))
        # For a zero future gradient the continuous limit of Eq. 11 is 1/2.
        param.add_(current * torch.where(dot < 0, 0.0, scale), alpha=-lr)


@contextmanager
def future_batch_statistics(student):
    """Use the future minibatch for gradients, keep running statistics from real videos."""
    tracked = [m for m in student.modules()
               if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.track_running_stats]
    try:
        for layer in tracked:
            layer.track_running_stats = False
        yield
    finally:
        for layer in tracked:
            layer.track_running_stats = True


def adapt_batch(student, teacher, clip, fps, lr):
    transforms = (augment_gaussian_noise, random_resized_crop, augment_flip, augment_time_reversal)
    views = [random.choice(transforms)(clip) for _ in range(10)]
    parameters = tuple(p for p in student.parameters() if p.requires_grad)
    with torch.no_grad():
        teacher_signals = torch.stack([teacher({'input_clip': v})['rPPG'] for v in views])
        teacher_psds = cal_psd_hr(teacher_signals, fps, 'psd')

    reference = student({'input_clip': clip})['rPPG']
    reference_psd = cal_psd_hr(reference, fps, 'psd')
    uncertainty = domain_uncertainty(reference, reference_psd, teacher_signals, teacher_psds)
    target = ((1 - uncertainty.detach()).unsqueeze(-1) * teacher_psds).mean(dim=0)
    gradients = torch.autograd.grad(uncertainty.mean(), parameters, retain_graph=True)
    frozen = frozen_weights(gradients)
    current = torch.autograd.grad(soft_psd_loss(reference_psd, target), parameters)

    future_views = random.sample(views, 4)
    student.zero_grad(set_to_none=True)
    with future_batch_statistics(student):
        for view in future_views:
            signal = student({'input_clip': view})['rPPG']
            loss = soft_psd_loss(cal_psd_hr(signal, fps, 'psd'), target)
            (loss / len(future_views)).backward()
    update_student(parameters, current, [p.grad for p in parameters], frozen, lr)
    student.zero_grad(set_to_none=True)
    with torch.no_grad():
        for teacher_param, student_param in zip(teacher.parameters(), student.parameters()):
            teacher_param.lerp_(student_param, 0.01)
