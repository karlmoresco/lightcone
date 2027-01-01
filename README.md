# Lightcone

EEG to image.

## Architecture overview

```
image ──> CLIP encoder ────> v  (1024, locked)  ────────┐
                                                        ├──> contrastive loss ──> image prediction
EEG   ──> EEG encoder (train) ───> z  (1024) ───────────┘
```

## Scoreboard

| | Top-1 | Top-5 |
|---|---|---|
| Guessing | 0.5% | 2.5% |
| NICE (2023) | 15.6% | 42.8% |
| MindAlign (2026) | 54.1% | 83.4% |
| **Lightcone, 80 viewings averaged, initial run** | 22.5% ± 1.5% | 53.7% ± 0.5% |

## Results from run 0
```
seed 0  top-1 23.0%  top-5 54.0%
seed 1  top-1 20.5%  top-5 53.0%
seed 2  top-1 24.0%  top-5 54.0%
mean    top-1 22.5% ± 1.5%  top-5 53.7% ± 0.5%
```

- Train 3 models with different random seeds
- The Lightcone score averages 80 viewings per photo, which isn't possible in live use. Expect lower scores from a single viewing.
- NICE and MindAlign are averages over 10 people, and Lightcone is one person, so the scores aren't directly comparable.