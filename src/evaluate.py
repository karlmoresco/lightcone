"""200-way retrieval"""
import numpy as np
import torch

from model import EEGEncoder
from train import topk

# Test data: row i of x is the EEG for photo i in v
x = torch.from_numpy(np.load("data/processed/eeg.npz")["test"])       # (200, 17, 80)
v = torch.from_numpy(np.load("data/processed/clip.npz")["test_v"])    # (200, 1024)

# Score each of the three trained models
scores = []
for seed in (0, 1, 2):
    model = EEGEncoder()
    model.load_state_dict(torch.load(f"runs/seed{seed}.pt", map_location="cpu"))
    model.eval()
    with torch.no_grad():
        z = model(x)                                                  # (200, 1024)
    top1, top5 = topk(z, v, 1), topk(z, v, 5)
    scores.append([top1, top5])
    print(f"seed {seed}  top-1 {top1:.1%}  top-5 {top5:.1%}")

# Average over the seeds
table = np.array(scores)                                              # (3, 2)
mean, std = table.mean(axis=0), table.std(axis=0)                     # 2 numbers each
print(f"mean    top-1 {mean[0]:.1%} ± {std[0]:.1%}  top-5 {mean[1]:.1%} ± {std[1]:.1%}")
