"""Train the encoder"""
import sys
from pathlib import Path

import numpy as np
import torch

from loss import contrastive_loss
from model import EEGEncoder

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
LR, WEIGHT_DECAY, BATCH_SIZE = 3e-4, 0.05, 256
EPOCHS, PATIENCE = 50, 10
DEVICE = "mps"


def topk(z, v, k):
    """How often the right photo is among the k most similar"""
    best = (z @ v.T).topk(k, dim=1).indices
    target = torch.arange(len(z), device=z.device)[:, None]
    return (best == target).any(dim=1).float().mean().item()


def validate(model, x, v):
    """Pick the right photo out of 165, one per object type. Averaged over 10 rounds."""
    model.eval()
    with torch.no_grad():
        z = model(x)
    z, v = z.view(165, 10, 1024), v.view(165, 10, 1024)
    return [np.mean([topk(z[:, i], v[:, i], k) for i in range(10)]) for k in (1, 5)]


def main():
    torch.manual_seed(SEED)
    eeg, clip = np.load("data/processed/eeg.npz"), np.load("data/processed/clip.npz")
    x = torch.from_numpy(eeg["train"]).to(DEVICE)
    v = torch.from_numpy(clip["v"][eeg["train_idx"]]).to(DEVICE)
    x_val = torch.from_numpy(eeg["val"]).to(DEVICE)
    v_val = torch.from_numpy(clip["v"][eeg["val_idx"]]).to(DEVICE)

    model = EEGEncoder().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    Path("runs").mkdir(exist_ok=True)
    best, best_epoch = 0, 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = []
        for rows in torch.randperm(len(x)).split(BATCH_SIZE):
            rows = rows.to(DEVICE)
            loss = contrastive_loss(model(x[rows]), v[rows])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())

        top1, top5 = validate(model, x_val, v_val)
        print(f"epoch {epoch:2d}  loss {np.mean(losses):.3f}  val top-1 {top1:.1%}  top-5 {top5:.1%}", flush=True)
        if top5 > best:
            best, best_epoch = top5, epoch
            torch.save(model.state_dict(), f"runs/seed{SEED}.pt")
        elif epoch - best_epoch >= PATIENCE:
            break

    print(f"best: epoch {best_epoch}, top-5 {best:.1%}")


if __name__ == "__main__":
    main()
