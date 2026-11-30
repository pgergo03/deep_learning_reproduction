# Reproducing Table 1 (EfficientNet-B0, CIFAR-10)

Reproduction of Table 1 of Stalder et al., *A Combination of Noise and Bilateral Filters Achieve
Supralinear and Scalable Adversarial Robustness in CNNs* (CVPR 2026), using the authors' code
with fixed seeds added.

## Requirements

- NVIDIA GPU with CUDA (CPU works in principle but takes days)
- Python 3.12, git
- About 1 GB of disk for CIFAR-10, models and results
- Internet access on the first run (CIFAR-10 is downloaded automatically)

## Setup

All commands run from the repository root. The run scripts expect the virtual environment in
`.venv` at the repository root.

```bash
git clone https://github.com/pgergo03/deep_learning_reproduction
cd deep_learning_reproduction
git checkout <commit>            # the commit used for the presented results

python -m venv .venv
# Linux:   source .venv/bin/activate
# Windows: .venv\Scripts\activate
```

Install the CUDA build of PyTorch first (pick the command for your CUDA version on
https://pytorch.org/get-started/locally/), then the rest:

```bash
pip install -r requirements.txt
pip install scipy                # only needed for aggregate.py
```

Check that the GPU is visible: `python -c "import torch; print(torch.cuda.is_available())"` must print `True`.

## Run one seed

Trains the five variants (Standard CNN, + Bil., + Noise, + Noise + Bil., + Bil. + Noise) for
80 epochs each, then evaluates FGSM, APGD-Linf, EoT-PGD, APGD-L2 (eps = 0.03, L2 eps = 0.51)
and C&W (c = 1.8).

```bash
cd Standard
bash run_table1.sh 42            # Linux
run_table1.bat -Seed 42          # Windows
```

`JOBS` (default 3) sets how many runs go in parallel, e.g. `JOBS=1 bash run_table1.sh 42` on a
GPU with little memory.

Outputs, all labelled with the seed:

| Folder / file | Content |
|---|---|
| `Models/` | trained weights |
| `Results/Bil_*_<variant>_seed_<seed>/` | clean accuracy, mean (`m.xlsx`) and std (`v.xlsx`) over the last 10 epochs |
| `mult_adv/`, `CW_adv/` | attack results |
| `logs/` | full logs; `aggregate.py` reads the attack accuracies from here |
| `table1_seed_<seed>.md` | Table 1 for this seed next to the paper's values |

A model that already exists for the same seed is not retrained. Delete its files from
`Models/` and `Results/` for a fresh run.

## Seeds used

21, 42, 85467, 461208, 535987, 998244353

## Aggregate over seeds

With the `logs/` and `Results/` folders of all seeds inside `Standard/`:

```bash
python aggregate.py
```

Writes `aggregate/table1_agg.md` (mean ± std over seeds next to the paper, difference to the
paper, 95% confidence intervals, paired t-tests for the supralinear gain and for the order of
noise and filter) and `aggregate/per_seed.csv` (every value per seed and variant).

## Notes on reproducibility

- Seeds fix Python, NumPy, PyTorch and CUDA randomness, the data order and the APGD attacks,
  and PyTorch runs in deterministic mode. The same seed gives identical results on the same
  hardware and software; on a different GPU or driver the results can differ slightly.
- Logs written by Windows PowerShell are UTF-16; `aggregate.py` reads both UTF-16 and UTF-8.
- Known deviation inherited from the authors' code: `train.py` and `CW_adv.py` do not pass
  `color2` to the bilateral filter, so it runs with 0.01, while `mult_adv.py` and the paper
  (Table 5) use 0.05.
