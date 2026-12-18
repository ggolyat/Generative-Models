# Generative Models on a 2D Checkerboard

This PyTorch course project compares GAN, DDPM, and DDIM samples against a synthetic checkerboard distribution. I used Energy Distance (ED) and 2-Wasserstein Distance (WD) to measure how closely each model reproduced the distribution. Lower values indicate a closer match.

**DDIM used 90% fewer sampling steps with nearly unchanged distribution metrics** when I reduced the step count from 1,000 to 100. ED stayed at 0.0182 and WD changed from 0.5209 to 0.5195. These experiments measured sampling steps and output quality. A wall-clock speedup would require separate timing measurements.

## Sampling results

| Method | Sampling steps | ED | WD |
| --- | ---: | ---: | ---: |
| GAN | 1 | 0.01834 | 0.45923 |
| DDPM | 1,000 | 0.0132 | 0.4559 |
| DDIM | 1,000 | 0.0182 | 0.5209 |
| DDIM | 500 | 0.0182 | 0.5204 |
| DDIM | 100 | 0.0182 | 0.5195 |
| DDIM | 10 | 0.0348 | 0.6695 |
| DDIM | 1 | 1.0561 | 2.8515 |

DDPM had the lowest distances in this comparison. Reducing DDIM from 100 steps to 10 increased both distances, and the single-step run lost much of the checkerboard structure.

### Generated samples

| GAN | DDPM | DDIM (50 steps, η = 0) |
| --- | --- | --- |
| ![GAN samples](results/gan_generated_sample.png) | ![DDPM samples](results/ddpm_generated_sample.png) | ![DDIM samples](results/ddim_steps50_eta0.0_generated_sample.png) |

The GAN samples show uneven density and some points between squares. The diffusion samples have more distinct boundaries. The DDIM image illustrates the separate 50-step experiment below.

## Training

Use Python 3.10 or later with [uv](https://docs.astral.sh/uv/). The training script reads `data/checkerboard.npy` and uses Weights & Biases for logging. Make sure the data file is in place and configure online or offline logging before training.

Run the following from the repository root, choosing the training command for the model you want.

```bash
uv sync
uv run train.py --method gan
uv run train.py --method ddpm
```

The training entry point accepts [GAN](configs/gan.yaml) and [DDPM](configs/ddpm.yaml). DDIM uses the trained diffusion model for sampling.

## Ablation studies

### DDPM time embeddings at 1,000 steps

| Embedding | ED | WD |
| --- | ---: | ---: |
| Learned | 0.0178 | 0.5157 |
| Sinusoidal | 0.0132 | 0.4559 |

Fixed sinusoidal embeddings yielded lower distances on both metrics in this experiment.

### DDIM stochasticity at 50 steps

| η | ED | WD |
| ---: | ---: | ---: |
| 0 | 0.0184 | 0.5212 |
| 0.25 | 0.0151 | 0.4864 |
| 0.5 | 0.0107 | 0.4346 |
| 0.75 | 0.0070 | 0.3650 |
| 1 | 0.0049 | 0.3304 |

At a fixed 50 steps, both distances decreased as η increased. The best result in this sweep came from η = 1. This makes the sampling noise level an important variable to control when comparing step counts.

## Training dynamics

| GAN | DDPM |
| --- | --- |
| ![GAN samples over training](results/gan_training.gif) | ![DDPM samples over training](results/ddpm_training.gif) |

The GAN initially placed samples between neighboring squares. DDPM covered the main regions early and refined their boundaries over training.

| Metric | GAN | DDPM |
| --- | --- | --- |
| Loss | ![Generator loss](results/gan_gloss.png) ![Discriminator loss](results/gan_dloss.png) | ![Denoising loss](results/dif_loss.png) |
| Energy Distance | ![GAN ED](results/gan_ed.png) | ![DDPM ED](results/dif_ed.png) |
| 2-Wasserstein Distance | ![GAN WD](results/gan_wd.png) | ![DDPM WD](results/dif_wd.png) |
