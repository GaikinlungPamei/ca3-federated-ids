# Context-Aware Federated Graph Learning for IoT Intrusion Detection

Code, frozen protocols and complete run logs for two studies of server-side aggregation in federated intrusion
detection. Ten simulated IoT sites each train a GATv2 graph network on network-flow graphs; the server combines their
updates with one of several aggregation rules, and every rule is compared with FedAvg on the same seeds, data and
partitions.

- **Study 1 (CA3-v5).** CA3-v5 fits a robust size law (Siegel repeated-median slope of log update length on log reported
  size) and scores each update by its distance from that law and from the median update direction. Weights are a capped
  softmax of these scores, and updates are clipped to the median length. Compared rules: FedAvg, FedProx, norm bounding,
  coordinate-wise median, trimmed mean, Multi-Krum, CA3-v4 and CA3-v5.
- **Study 2 (CA3-v6).** CA3-v6 adds a memory of past scores to CA3-v5 (exponential average with rho = 0.5). It is compared
  with FedAvg and CA3-v5 everywhere, with norm bounding on clean data and with Multi-Krum under attack.

Each study has five clean settings (TON_IoT and Edge-IIoTset, Dirichlet alpha 0.1 and 0.5, plus a natural source-host
split of TON_IoT) and five attacks (scale, sign flip, label flip, inflated size report, and an adaptive attack that
inflates its size report and sends a reversed update scaled by the square root of 10), with 2 of the 10 sites malicious. The success criteria were
fixed before the final runs (`configs/final/protocol_v5.json`, `configs/final/protocol_v6.json`).

The verdicts are mixed and are reported as they came out: see `results/tables/verdicts_v5.md` and
`results/tables/verdicts_v6.md`, or open the dashboard.

## Results dashboard

Open `dashboard/index.html` in a browser. It is a single offline page (no network requests) built from the run logs,
with an explorer for every run, the rules side by side, the round-to-round swing and per-class recall.

## Repository layout

| Folder | Contents |
|---|---|
| `src/` | data preparation, graph construction, models, federated simulation, aggregation rules, attacks, statistics |
| `scripts/` | experiment runner, hyperparameter selection, verdict and diagnostic scripts |
| `configs/` | dataset settings, frozen protocols, selected hyperparameters (`ca3_v4_best.json`, `ca3_v5_best.json`, `ca3_v6_best.json`) |
| `results/` | one JSON line per finished run (`fl_*.jsonl`), paired-test tables (`*_stats.csv`), verdicts and diagnostics |
| `paper/` | scripts that rebuild every number, table and figure of the paper from `results/` |
| `dashboard/` | dashboard builder, template and the built page |
| `tests/` | unit tests (pytest) |

## Install

Python 3.11 or newer. The development machine uses Python 3.14.7 with torch 2.14.1 (CPU); part of the runs used a
Google Colab GPU, as the `device` field of each log line shows. Install torch first, then the rest:

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt        # or requirements-lock.txt for the exact versions used
```

## Check the results without the datasets

The logs in `results/` hold every finished run, so the statistics, the paper outputs and the dashboard can be rebuilt
without downloading any data:

```bash
python -m pytest -q
python scripts/verdicts.py --main v5_main --robust v5_robust --ablation none --out results/tables/verdicts_v5.md --prefix v5_
python scripts/verdicts_v6.py
python scripts/v5_diagnostics.py --suite v5_main
python scripts/v5_diagnostics.py --suite v5_robust
python paper/make_numbers.py
python paper/make_tables.py
python paper/make_figures.py
python paper/make_study2.py
python dashboard/build_dashboard.py
```

The verdict and diagnostic commands rewrite the `*_stats.csv` and `v5_robustness.csv` files in `results/` and their
markdown files in `results/tables/`; compare them with the committed versions using `git diff`. The Study 1 command also writes
`results/v5_ablation.csv` with a header only, because Study 1 has no ablation suite. The paper scripts write to `paper/numbers.tex`, `paper/numbers2.tex`,
`paper/tables/` and `paper/figures/`. When `paper/numbers.tex` exists, the dashboard builder checks its own values
against it and stops on any mismatch.

## Re-run the experiments

1. **Get the data.** Download TON_IoT (network data, `train_test_network.csv`) and Edge-IIoTset (the file prepared for
   machine learning, `ML-EdgeIIoT-dataset.csv`) from their creators:
   - A. Alsaedi, N. Moustafa, Z. Tari, A. Mahmood and A. Anwar, "TON_IoT telemetry dataset: A new generation dataset of
     IoT and IIoT for data-driven intrusion detection systems," *IEEE Access*, vol. 8, pp. 165130–165150, 2020,
     doi: 10.1109/ACCESS.2020.3022862.
   - T. M. Booij, I. Chiscop, E. Meeuwissen, N. Moustafa and F. T. H. den Hartog, "ToN_IoT: The role of heterogeneity
     and the need for standardization of features and attack types in IoT network intrusion data sets," *IEEE Internet
     of Things Journal*, vol. 9, no. 1, pp. 485–496, 2022, doi: 10.1109/JIOT.2021.3085194.
   - M. A. Ferrag, O. Friha, D. Hamouda, L. Maglaras and H. Janicke, "Edge-IIoTset: A new comprehensive realistic cyber
     security dataset of IoT and IIoT applications for centralized and federated learning," *IEEE Access*, vol. 10,
     pp. 40281–40306, 2022, doi: 10.1109/ACCESS.2022.3165809.

   Set `raw_dev` in `configs/datasets/ton_iot.yaml` and `configs/datasets/edge_iiotset.yaml` to where you saved the
   files (the paths are relative to the repository root), then prepare them:

   ```bash
   python scripts/prepare_dataset.py --dataset ton_iot
   python scripts/prepare_dataset.py --dataset edge_iiotset
   ```

   Row counts after each cleaning step are written to `results/tables/prep_<dataset>.json`; the committed files show the
   counts of the runs reported here.

2. **Run the suites.** The runner appends one line per finished run to `results/fl_<suite>.jsonl` and skips runs that are
   already there, so move the committed logs aside first if you want a fresh run. `--budget` is in seconds; re-run a
   command until it prints `remaining 0`. On a GPU use `--device cuda` (one process).

   ```bash
   # Study 1: tuning on validation (seeds 100-101), then the final seeds
   python scripts/run_fl.py --suite v5_diag --budget 30000 --procs 2
   python scripts/run_fl.py --suite v5_tune --budget 30000 --procs 2
   python scripts/select_v5.py                       # writes configs/ca3_v5_best.json
   python scripts/run_fl.py --suite v5_main --budget 200000 --procs 2 --force-owner
   python scripts/run_fl.py --suite v5_robust --budget 200000 --procs 2
   # Study 2: pilot on validation, then the final seeds
   python scripts/run_fl.py --suite v6_pilot --budget 30000 --procs 2
   python scripts/select_v6.py                       # writes configs/ca3_v6_best.json if a memory setting passes
   python scripts/run_fl.py --suite v6_main --budget 200000 --procs 2
   python scripts/run_fl.py --suite v6_robust --budget 200000 --procs 2
   ```

   `--force-owner` is needed for `v5_main` because the runner records that this suite was run on Google Colab.
   Then run the commands of the previous section.

Every log line records the seed, configuration, device and the git commit of the code that produced it. Those commits
belong to the development history, which is not part of this repository.

## Citation

A paper describing both studies is in preparation. The citation will be added here once it is published.

## License

MIT; see `LICENSE`. The datasets are not included and remain under their creators' terms.
