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

- **Dataset:** the official preprocessed THINGS-EEG2 from OSF (`anp5v`), with 17 electrodes at the back of the head, sampled at 100 Hz. Chosen over the full version (63 electrodes, 250 Hz) to save on memory. Vision is processed at the back of the head, so little should be lost.
- **Subject:** `sub-08` only.
- **Normalize:** calculate the mean and standard deviation from the training data only, then apply them to training, validation and test.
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

The correct answer is the diagonal, so the target is the identity matrix $I$. The loss averages the cross-entropy in both directions:

$$L = \tfrac{1}{2}\left[\mathrm{CE}(S, I) + \mathrm{CE}(S^T, I)\right]$$

$\mathrm{CE}$ applies softmax along each **row**, takes $-\log$ of the probability on the diagonal, and averages over the rows. Transposing $S$ does the same along the columns.

**Rows: each EEG example picks its own photo**

$$\mathrm{CE}(S, I) = -\frac{1}{n}\sum_{i=1}^{n} \log \frac{e^{S_{ii}}}{\sum_{j=1}^{n} e^{S_{ij}}}$$

**Columns: each photo picks its own EEG example.** This catches EEG vectors that are similar to everything.

$$\mathrm{CE}(S^T, I) = -\frac{1}{n}\sum_{i=1}^{n} \log \frac{e^{S_{ii}}}{\sum_{j=1}^{n} e^{S_{ji}}}$$

- **Why the wrong pairs matter:** without them, the encoder could output the same average vector every time and still get a low loss.

In PyTorch, `F.cross_entropy` includes the softmax, so it takes the raw $S$.

## Training settings

Starting points, not tuned yet:

| Setting | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 3e-4 |
| Weight decay | 0.05 |
| Batch size | 256 |
| Dropout | 0.3 |
| Attention heads | 4 |
| Temperature ($\tau$) | 0.07 |
| Epochs | up to 50, stop when validation stops improving |
| Random seeds | 3 for any result that gets reported |

## Evaluation

**200-way retrieval:** for each test EEG clip, rank all 200 test photos by similarity to the predicted vector.

- **Top-1:** how often the right photo comes first
- **Top-5:** how often it's among the first five

**Scoreboard:**
| | Top-1 | Top-5 |
|---|---|---|
| Guessing | 0.5% | 2.5% |
| NICE (2023) | 15.6% | 42.8% |
| MindAlign (2026) | 54.1% | 83.4% |
| **Lightcone, 80 viewings averaged** | - | - |
| **Lightcone, single viewing** | - | - |

- The same trained model is used for both Lightcone rows. Averaging 80 viewings isn't possible in live use, so the single-viewing score matters most in practice.
- NICE and MindAlign are averages over 10 people, and Lightcone is one person, so the scores aren't directly comparable.

## Generation

1. Load Stable Diffusion 1.5 with the IP-Adapter that uses CLIP ViT-H/14.
2. Test with a real photo's vector first to catch setup failures.
3. Rescale the prediction: `z * avg_norm`.
4. Generate, and show it next to the real photo.

**Showing results honestly**

- The generator makes good-looking pictures from almost any vector, so the retrieval score is the real evidence, not the pictures.
- Show typical results as well as the best ones.

## Limitations

- Works for the person it was trained on. Expect worse results on new subjects.
- Only covers photos being viewed, not imagination, dreams or thoughts.
- Inherits CLIP's weaknesses: good at what's in a photo, weaker at image details.

## What is a good brain data token? (potential future experiment)

Keep the data, model size, loss and training the same, and change only how the EEG is cut up:

| Token | Cut | Numbers per token | Number of tokens |
|---|---|---|---|
| **Moment** | one token per time slice, covering all electrodes | 630 / 1,575 / 3,150 | 25 / 10 / 5 (40 / 100 / 200 ms) |
| **Place** | one token per electrode, covering the whole second | 250 | 63 |
| **Both** | one token per electrode per 200 ms slice | 50 | 315 (63 × 5) |

Compare on validation, with 3 seeds each. If the differences are smaller than the spread between seeds, there's no clear winner.

**Link to neuroscience:** microstates are patterns across the scalp that stay stable for roughly 60-120 ms, which makes slices around 100 ms an interesting case.

## References

- CLIP: https://arxiv.org/abs/2103.00020
- LiT, training against a frozen image encoder: https://arxiv.org/abs/2111.07991
- Scaling laws for decoding images from brain activity: https://arxiv.org/abs/2501.15322