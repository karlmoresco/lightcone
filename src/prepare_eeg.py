"""Process the EEG data. Run once"""
from pathlib import Path

import numpy as np

EEG_DIR = Path("data/eeg/sub-08")
OUT_DIR = Path("data/processed")
ONSET = 20  # the first 20 snapshots are the 200 ms before the photo appears
VAL_FRACTION = 0.1
SEED = 0


def load(name):
    d = np.load(EEG_DIR / f"preprocessed_eeg_{name}.npy", allow_pickle=True)
    d = d.item() if d.shape == () else d
    return d["preprocessed_eeg_data"][..., ONSET:].astype(np.float32).mean(axis=1)


meta = np.load("data/images/image_metadata.npy", allow_pickle=True).item()
concepts = np.array(meta["train_img_concepts"])  # object type of each training photo

# Hold out whole object types, so validation tests unseen objects
types = np.unique(concepts)
rng = np.random.default_rng(SEED)
val_types = rng.choice(types, round(len(types) * VAL_FRACTION), replace=False)
is_val = np.isin(concepts, val_types)
train_idx, val_idx = np.where(~is_val)[0], np.where(is_val)[0]

eeg, test = load("training"), load("test")

# One mean and std per electrode, from the training photos only
mean = eeg[train_idx].mean(axis=(0, 2), keepdims=True)
std = eeg[train_idx].std(axis=(0, 2), keepdims=True)

OUT_DIR.mkdir(parents=True, exist_ok=True)
np.savez(
    OUT_DIR / "eeg.npz",
    train=(eeg[train_idx] - mean) / std,
    val=(eeg[val_idx] - mean) / std,
    test=(test - mean) / std,
    train_idx=train_idx,  # rows in the metadata, to find each photo later
    val_idx=val_idx,
)

assert not set(concepts[train_idx]) & set(concepts[val_idx])
print("train", len(train_idx), "val", len(val_idx), "val object types", len(val_types))