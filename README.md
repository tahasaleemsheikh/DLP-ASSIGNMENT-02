# Robust CIFAR-10 Classification with 500 Training Images

**Deep Learning for Perception, Assignment 2, Section E**  
Taha Saleem · Roll No. 23F-0517 · FAST-NUCES · Fall 2026

A small Inception-style CNN (**567,018 parameters**) trained **from scratch** on only 500 CIFAR-10 images (400 train / 100 validation). The goal is to generalise to a **shifted** test set with rotation, brightness/contrast changes, blur, noise, occlusion and one hidden corruption.

## Results (mean ± std over seeds 0, 1, 2)

| Configuration | Val Acc (%) | Clean Test (%) | Shifted Test (%) |
|---|---|---|---|
| Plain baseline (Part A, no regularisation) | 47.0 ± 4.5 | 43.1 ± 0.5 | 20.5 ± 0.3 |
| No augmentation (regularised, Part D) | 47.7 ± 1.9 | 40.7 ± 2.1 | 19.6 ± 0.7 |
| Geometric only | 44.7 ± 1.9 | 41.5 ± 1.1 | 21.7 ± 0.3 |
| Photometric only | 44.7 ± 1.9 | 37.5 ± 0.6 | 21.0 ± 0.7 |
| Geometric + photometric | 46.0 ± 0.8 | 40.5 ± 1.9 | 24.8 ± 1.0 |
| + Cutout / Random Erasing | 48.3 ± 2.5 | 42.9 ± 2.0 | 26.8 ± 1.4 |
| + Mixup or CutMix + label smoothing | 42.7 ± 3.3 | 40.8 ± 0.4 | 26.4 ± 0.6 |
| **Final model** (Cutout config + weight EMA) | **44.3 ± 1.9** | **43.1 ± 1.5** | **27.2 ± 1.1** |

With test-time augmentation (8 views), the final model gets **27.4 ± 1.1 %** on the shifted test.

> **Note on data.** No official `train_small` / `shifted_test` files were used for these results. `train_small` is drawn from the CIFAR-10 training set with a fixed seed, and the shifted test set is a **simulated** corruption pipeline built in the notebook. The shifted-test numbers above are on that simulated set.

## Repository contents

| File | Description |
|---|---|
| `DL_ASS01_23F_0517.ipynb` | Complete notebook, fully executed with all outputs (Parts A–F) |
| `README.md` | This file |

## How to reproduce

**Requirements:** Python 3.10+, PyTorch ≥ 2.1, torchvision ≥ 0.16, NumPy, pandas, matplotlib, scikit-learn. A GPU is strongly recommended. The full notebook takes about 25 minutes on a Kaggle/Colab T4 GPU, but several hours on a CPU.

```bash
pip install torch torchvision numpy pandas matplotlib scikit-learn jupyter
```

1. Clone the repository and open `DL_ASS01_23F_0517.ipynb`.
2. **Optional: official data.** If you have the instructor's files, create a folder called `provided/` next to the notebook and put them there as `provided/train_small.npz` and `provided/shifted_test.npz`. Each file should contain arrays `x` (uint8, N×32×32×3) and `y` (int labels). The notebook uses them automatically. Without them it builds the seeded substitutes.
3. Run all cells in order (**Kernel → Restart & Run All**). CIFAR-10 is downloaded automatically by `torchvision` into `data/`. This needs internet access.
   * **Kaggle:** turn on *Settings → Internet* and pick a **GPU T4** accelerator. Use *Save Version → Save & Run All* so the run finishes even if the browser closes.
   * **Colab:** *Runtime → Change runtime type → T4 GPU*.

### Seeds

| Seed | Value | Controls |
|---|---|---|
| `SEEDS` | 0, 1, 2 | model initialisation, augmentation and data order (one run per seed) |
| `DATA_SEED` | 42 | which 500 images form `train_small` and the 400/100 split |
| `SHIFT_SEED` | 2026 | the simulated shifted test set |

The training cells set these seeds, and cuDNN runs in deterministic mode. Results can still vary slightly (by tenths of a percent) between GPU models and library versions.

### Outputs

Running the notebook writes:
* `checkpoints/`: trained weights for every configuration and seed
* `results/`: per-run metrics and training histories as JSON, plus `ablation_table.csv`

## Method summary

* **Model:** convolutional stem → 4 Inception blocks (parallel 1×1, 1×1→3×3, 1×1→5×5 and pool→1×1 branches) → Global Average Pooling → dropout 0.3 → linear layer.
* **Augmentation:** applied on the fly to training data only.
  * Geometric: random crop with padding, horizontal flip, affine (±30° rotation).
  * Photometric: colour jitter, grayscale, blur, noise.
  * Random Erasing.
* **Training:**
  * SGD with Nesterov momentum, LR 0.05 chosen on validation.
  * Warm-up followed by cosine decay.
  * Weight decay 5e-4, BatchNorm.
  * Early stopping on validation, up to 60 epochs.
  * Weight EMA.
* **Selection rule:** every hyper-parameter and the final configuration were chosen using only the validation split. Test sets were only used for reporting.

## Key findings

* Combining geometric with photometric augmentation gave the largest gain. Adding geometric augmentation on top of photometric added **+3.8 pp** on the shifted test.
* Random Erasing, which matches the occlusion corruption, added **+2.0 pp**.
* Mixup/CutMix slightly hurt (−0.4 pp) because the small model under-fit.
* The hidden channel-swap corruption is the main remaining weakness: accuracy is 34.8 % on shifted images without it and 19.4 % on images with it.
