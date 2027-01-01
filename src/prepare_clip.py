"""Convert the ready-made CLIP ViT-H/14 vectors. Run once"""
import numpy as np
import torch

train = torch.load("data/clip/ViT-H-14_features_train.pt", map_location="cpu")
test = torch.load("data/clip/ViT-H-14_features_test.pt", map_location="cpu")

v = train["img_features"].float().numpy()
test_v = test["img_features"].float().numpy()
np.savez("data/processed/clip.npz", v=v, test_v=test_v)
print("v", v.shape, "test", test_v.shape)