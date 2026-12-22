# Is the encoding map a source of quantum advantage?

Code, results and LaTeX source for **A Matched Spectral Benchmark of Quantum Inspired Feature Maps** by Toheeb Ogunade, Taofeek Kassim and Etinosa Osaro.

Paper: [arXiv:2605.24324](https://arxiv.org/abs/2605.24324)

Before a quantum model can learn from classical data, the data has to be encoded into a quantum state. We tested whether that encoding step helps by itself. We ran the three standard encodings (amplitude, angle and basis) as ordinary feature maps and compared them with classical baselines given the same number of output features.

**They didn't help.** Across 30 comparisons (3 encodings on 10 datasets), no encoding was significantly better than the best classical baseline. 27 were significantly worse and 3 were near-ties.

This only covers fixed encodings on classical data. It says nothing about trainable circuits, entanglement or data that comes from quantum systems.

## Results

Mean test accuracy. Dry Bean and high-dimensional parity use ten seeds, the rest use five.

| Dataset | Amplitude | Angle | Basis | Best classical |
| --- | ---: | ---: | ---: | --- |
| Wine | 0.628 | 0.972 | 0.917 | **0.978** raw linear |
| Breast Cancer | 0.779 | **0.977** | 0.940 | 0.975 PyTorch MLP |
| Dry Bean | 0.260 | 0.928 | 0.920 | **0.931** PyTorch MLP |
| Credit Card Fraud | 0.999 | 0.999 | 0.999 | **0.999** MLP |
| Fashion-MNIST | 0.821 | 0.823 | 0.819 | **0.859** PyTorch MLP |
| CIFAR-10 | 0.378 | 0.306 | 0.328 | **0.457** RBF SVM |
| HIGGS | 0.643 | 0.658 | 0.669 | **0.748** PyTorch MLP |
| High-dimensional parity | 0.485 | 0.497 | 0.504 | **0.524** PyTorch MLP |
| High-rank noise | **0.795** | 0.780 | 0.699 | **0.795** RBF SVM |
| Covertype | 0.587 | 0.725 | 0.724 | **0.859** MLP |

The near-ties are angle on Wine, angle on Breast Cancer and amplitude on high-rank noise. All methods stay close to chance on parity.

Why each encoding falls short:

- **Amplitude** puts every sample on the unit sphere, which throws away magnitude. The features can collapse to almost one dimension (effective rank 1.04 on Dry Bean).
- **Angle** is nearly the same representation as the raw features. Its similarity to them (linear CKA) is at least 0.95 on 7 of 10 datasets.
- **Basis** gives a different representation, but its binary geometry doesn't match the smooth class boundaries in these tasks.

### Sample sizes

The larger image and tabular datasets were subsampled to keep the sweep affordable. These are the sizes used, before the 80/20 train/test split:

| Dataset | Samples used | Full dataset |
| --- | ---: | ---: |
| Fashion-MNIST | 10,000 | 70,000 |
| CIFAR-10 | 10,000 | 60,000 |
| Covertype | 50,000 | 581,012 |
| HIGGS | 500,000 | 11,000,000 |

The limits are set by `max_samples` in [`configs/`](configs/), and each file in [`results/metrics/`](results/metrics/) records the split it used. The RBF SVM baseline trains on at most 20,000 samples.

## Run it

Needs Python 3.11 or newer.

```bash
git clone https://github.com/qeinstein/qie_research.git
cd qie_research
pip install -r requirements-runpod.txt torch
pip install -e .
```

Quick check on Wine, with no download:

```bash
python3 -m qie_research.runner configs/smoke_test.yaml --seed 42
```

One dataset and seed:

```bash
python3 -m qie_research.datasets.prepare_dry_bean   # download once
python3 -m qie_research.runner configs/dry_bean.yaml --seed 42
```

Wine, Breast Cancer and the two synthetic datasets need no download.

The five-seed sweep on all ten datasets, which downloads the data first:

```bash
./scripts/run_full_sweep.sh --skip-install
```

This overwrites the files in `results/metrics/`. To rebuild the tables and figures from them:

```bash
python3 -m qie_research.analysis.aggregate_results
python3 -m qie_research.analysis.statistical_tests
python3 -m qie_research.analysis.spectral_attribution
```

`./scripts/render.sh` builds the paper. It installs TeX Live if `pdflatex` is missing.

## What's in here

| Folder | Contents |
| --- | --- |
| [`src/qie_research/`](src/qie_research/) | Encodings, models, dataset preparation, runner and analysis |
| [`configs/`](configs/) | One config per dataset, and the seeds |
| [`results/`](results/) | Metrics and logs for every run, summary tables and figures |
| [`paper/`](paper/) | LaTeX source |
| [`scripts/`](scripts/) | Full sweep, retries, RunPod setup and paper build |
| [`tests/`](tests/) | Unit and feature tests |
| [`docs/`](docs/) | [Original plan](docs/EXECUTION_PLAN.md), [folder map](docs/STRUCTURE.md) and working rules |
| [`records/`](records/) | Notes from each phase of the project |

To contribute, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Cite

```bibtex
@misc{ogunade2026matched,
  title         = {A Matched Spectral Benchmark of Quantum Inspired Feature Maps},
  author        = {Ogunade, Toheeb and Kassim, Taofeek and Osaro, Etinosa},
  year          = {2026},
  eprint        = {2605.24324},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2605.24324}
}
```
