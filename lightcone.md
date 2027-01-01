# Lightcone

EEG to image.

## Overview

Train an encoder that maps ~1 s of EEG to the CLIP embedding of the photo the person was seeing. Use that embedding to retrieve the photo from the 200 candidates never seen in training, and generate image with pretrained diffusion model.

```
TRAINING
photo ──> CLIP image encoder ──> v  (1024, saved in advance)  ──┐
                                                                ├──> contrastive loss
EEG   ──> EEG encoder (trained) ────────> z  (1024) ────────────┘

INFERENCE
new EEG ──> EEG encoder ──> z ──┬──> nearest of 200 photo vectors   (retrieve)
                                └──> IP-Adapter + Stable Diffusion  (generate)
```

## Data: THINGS-EEG2

| | Training | Test |
|---|---|---|
| Photos | 16,540 | 200 |
| Object types | 1,654 | 200, none of them in training |
| Viewings per photo | 4 | 80 |

- 10 people, 63 electrodes
- Window: 0-1000 ms starting after the photo appears, at 250 Hz, so each example is `63 × 250`.
- Average the 4 training viewings into one example per photo.
- Average the 80 test viewings into one example per photo.

- **Normalize:**, calculate the mean and standard deviation from the training data only, then apply them to training, validation and test.
- **Validation:** hold out about 10% of the training *object types* with related photos, not random photos, so that validation also tests unseen objects.
- **The test set is used once, at the end.** All choices are made on validation.

## Image side

- Model: **CLIP ViT-H/14**, 1,024-length vector per photo. Matches the version that the IP-Adapter was trained with.
- Run every photo through it once and save:
  - `v_raw`: the original vector
  - `v = v_raw / ||v_raw||`: the training target
  - `avg_norm`: mean norm of `v_raw` over the training photos, needed for generation

CLIP puts similar images close together because it was trained to match photos with their captions.

## EEG encoder

| Step | Output shape |
|---|---|
| Raw EEG | 63 × 250 |
| Cut into 10 slices of 100 ms | 10 × (63 × 25) |
| Flatten each slice | 10 × 1,575 |
| Linear layer | tokens: 10 × 128 |
| Add CLS token and learned positions | 11 × 128 |
| 3 transformer blocks | 11 × 128 |
| Keep CLS | 128 |
| Linear projection | 1,024 |
| Normalize to length 1 | z, 1,024 |

- **Each block:** attention and MLP, each with layer norm and a residual connection. Attention allows trading info between tokens, and the MLP processes each token independently.
- **No causal mask:** nothing is being predicted in time, so every token can see all the others.
- **No embedding table:** EEG has no vocabulary, so a linear layer replaces the lookup.
- **Size:** about 0.9 million parameters. Keep it small, because 16,540 examples is little for a transformer.

## Loss

For a batch of `n` pairs, compute the similarity of every EEG vector to every photo vector:

$$S_{ij} = \frac{z_i \cdot v_j}{\tau}$$

where $z_i$ is the EEG vector for example $i$, $v_j$ is the image vector for photo $j$, and $\tau$ is the **temperature**, fixed at 0.07.

Since $z$ and $v$ have length 1, their similarity is always between -1 and 1, which is too narrow a range for softmax to separate well. Dividing by $\tau$ spreads the values out, so a clear match gets a probability close to 1. A lower $\tau$ makes the softmax sharper, but too low makes training unstable.