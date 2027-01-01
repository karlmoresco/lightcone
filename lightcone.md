# Lightcone

EEG to image.

## Overview

Train an encoder that maps ~0.8 s of EEG to the CLIP embedding of the photo the person was seeing. Use that embedding to retrieve the photo from the 200 candidates never seen in training, and generate image with pretrained diffusion model.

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

- 10 people, 17 electrodes
- Window: 0-800 ms starting after the photo appears, at 100 Hz, so each example is `17 × 80`.
- Average the 4 training viewings into one example per photo.
- Average the 80 test viewings into one example per photo.

- **Dataset:** the official preprocessed THINGS-EEG2 from OSF (`anp5v`), with 17 electrodes at the back of the head, sampled at 100 Hz. Chosen over the full version (63 electrodes, 250 Hz) to save on memory. Vision is processed at the back of the head, so little should be lost.
- **Subject:** `sub-08` only.
- **Normalize:** calculate the mean and standard deviation from the training data only, then apply them to training, validation and test.
- **Validation:** hold out about 10% of the training *object types* with related photos, not random photos, so that validation also tests unseen objects.
- **The test set is used once, at the end.** All choices are made on validation.

## Image side

- **Model:** **CLIP ViT-H/14**, 1,024-length vector per photo. The IP-Adapter needs this version.
- **Vectors:** ready-made, from `LidongYang/EEG_Image_decode` via Hugging Face, for all 16,540 training and 200 test photos. They are already scaled to length 1, and are the training target `v`.

CLIP puts similar images close together because it was trained to match photos with their captions.

## EEG encoder

| Step | Output shape |
|---|---|
| Raw EEG | 17 × 80 |
| Cut into 8 slices of 100 ms | 8 × (17 × 10) |
| Flatten each slice | 8 × 170 |
| Linear layer | tokens: 8 × 128 |
| Add CLS token and learned positions | 9 × 128 |
| 3 transformer blocks | 9 × 128 |
| Keep CLS | 128 |
| Linear projection | 1,024 |
| Normalize to length 1 | z, 1,024 |

- **Each block:** attention and MLP, each with layer norm and a residual connection. Attention allows trading info between tokens, and the MLP processes each token independently.
- **No causal mask:** nothing is being predicted in time, so every token can see all the others.
- **No embedding table:** EEG has no vocabulary, so a linear layer replaces the lookup.
- **Size:** about 0.75 million parameters. Keep it small, because 16,540 examples is little for a transformer.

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
| Epochs | up to 50, stop after 10 without a better validation top-5 |
| Random seeds | 3 for any result that gets reported |

## Evaluation

**200-way retrieval:** for each test EEG clip, rank all 200 test photos by similarity to the predicted vector.

- **Top-1:** how often the right photo comes first
- **Top-5:** how often it's among the first five

- **Validation:** the same task with 165 photos, one per held-out object type, averaged over 10 rounds.

**Scoreboard:**
| | Top-1 | Top-5 |
|---|---|---|
| Guessing | 0.5% | 2.5% |
| NICE (2023) | 15.6% | 42.8% |
| MindAlign (2026) | 54.1% | 83.4% |
| **Lightcone, 80 viewings averaged** | 22.5% ± 1.5% | 53.7% ± 0.5% |

**Results from first run:**
```
seed 0  top-1 23.0%  top-5 54.0%
seed 1  top-1 20.5%  top-5 53.0%
seed 2  top-1 24.0%  top-5 54.0%
mean    top-1 22.5% ± 1.5%  top-5 53.7% ± 0.5%
```

- The Lightcone score averages 80 viewings per photo, which isn't possible in live use. Expect lower scores from a single viewing.
- NICE and MindAlign are averages over 10 people, and Lightcone is one person, so the scores aren't directly comparable.

## Generation

1. Load Stable Diffusion 1.5 with the IP-Adapter that uses CLIP ViT-H/14.
2. Estimate `avg_norm`, the mean length of CLIP's original vectors, by running a few hundred training photos through CLIP.
3. Test with a real photo's vector first, `v * avg_norm`, to catch setup failures.
4. Rescale the prediction: `z * avg_norm`.
5. Generate, and show it next to the real photo.

**Why use average norm, `avg_norm`:** the IP-Adapter expects vectors of CLIP's original length, but `z` and the ready-made `v` both have length 1. Multiplying by the average length brings them back to about the right size without changing their direction, which carries what's in the photo. It's only used for generation, not for training or retrieval. The encoder's own length from before normalizing can't be used, because the loss only trains the direction, so that length is arbitrary.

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
| **Moment** | one token per time slice, covering all electrodes | 68 / 170 / 340 | 20 / 8 / 4 (40 / 100 / 200 ms) |
| **Place** | one token per electrode, covering the whole 0.8 s | 80 | 17 |
| **Both** | one token per electrode per 200 ms slice | 20 | 68 (17 × 4) |

Compare on validation, with 3 seeds each. If the differences are smaller than the spread between seeds, there's no clear winner.

**Link to neuroscience:** microstates are patterns across the scalp that stay stable for roughly 60-120 ms, which makes slices around 100 ms an interesting case.

## References

- CLIP: https://arxiv.org/abs/2103.00020
- LiT, training against a frozen image encoder: https://arxiv.org/abs/2111.07991
- Scaling laws for decoding images from brain activity: https://arxiv.org/abs/2501.15322