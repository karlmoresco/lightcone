# Lightcone

EEG to image.

## Architecture overview

An encoder is trained to map ~0.8 s of EEG to the CLIP embedding of the photo the subject was seeing. Use output embedding to generate image with pretrained diffusion model.

```
TRAINING
image ──> CLIP encoder (locked) ────> v (1024)  ────────┐
                                                        ├──> contrastive loss
EEG   ──> EEG encoder (train) ───> z  (1024) ───────────┘

RETRIEVAL
new EEG ──> EEG encoder ──> z ──> nearest of 200 photo vectors

GENERATE
new EEG ──> EEG encoder ──> z ──┬──> nearest of 200 photo vectors   (retrieve)
                                └──> IP-Adapter + Stable Diffusion  (generate)
```

## Scoreboard

| | Top-1 | Top-5 |
|---|---|---|
| Guessing | 0.5% | 2.5% |
| NICE (2023) | 15.6% | 42.8% |
| MindAlign (2026) | 54.1% | 83.4% |
| **Lightcone, 80 viewings averaged, initial run** | 22.5% ± 1.5% | 53.7% ± 0.5% |

*200-way retrieval on THINGS-EEG2, `sub-08`, with objects unseen in training. Top-1 is how often the right photo comes first, top-5 how often it's in the first five.*

## Results from run 0
```
seed 0  top-1 23.0%  top-5 54.0%
seed 1  top-1 20.5%  top-5 53.0%
seed 2  top-1 24.0%  top-5 54.0%
mean    top-1 22.5% ± 1.5%  top-5 53.7% ± 0.5%
```

- 3 models trained with different random seeds.
- The Lightcone score averages 80 viewings per photo, which isn't possible in live use. Expect lower scores from a single viewing.
- NICE and MindAlign are averages over 10 people, and Lightcone is one person, so the scores aren't directly comparable.