"""Contrastive loss"""
import torch
import torch.nn.functional as F

TEMPERATURE = 0.07


def contrastive_loss(z, v):
    s = z @ v.T / TEMPERATURE                         # (B, B): every EEG vs every photo
    target = torch.arange(len(z), device=z.device)    # right answers: the diagonal
    return (F.cross_entropy(s, target) + F.cross_entropy(s.T, target)) / 2
