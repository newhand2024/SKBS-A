# SKBS-A: feature-space adversarial attacks and consistency training

Research artifacts for **Adversarial Attack and Defense Methods for Software-Defined Networks**.
This release contains the authors' SKBS-A attack, seven simplified neural detectors,
ordinary adversarial-training control and consistency-regularized defense, and recorded
InSDN / ASEADOS-SDN-IoT experimental outputs. This is an exploratory research release,
not a production IDS or a packet-level attack implementation.

## Contents
- `code/`: train-only preprocessing, window loader, seven simplified model implementations.
- `scripts/`: attack search, frozen cross-model evaluation, and defense training.
- `results/`: aggregate reports, class-level searches, indices, predictions and metrics.
- `metadata/`: feature lists and path-normalized historical split/scaler metadata.
- `checkpoints/`: ordinary-AT and validation-selected consistency-AT weights (14 each).
- `figures/`: English vector figures 1–7. Figure assets reproduce the manuscript values.

Run `python scripts/plot_results.py` to regenerate English FNR charts from the
released reports in `generated_figures/` (layout may differ from the publication assets).

External attack/defense comparison implementations and their checkpoints are intentionally
not included. Their absence means the full comparison study is not reproduced by this repository.
No original CSV/PCAP, credentials, private SSH launchers or manuscript files are distributed.
No software license has yet been selected; public visibility does not grant an open-source license.

## Recorded results (attack-class metrics, percentages)
CNN-LSTM SKBS-A FNR: InSDN 54.97595; ASEADOS 60.53438.
Consistency defense CNN-LSTM FNR: InSDN 0.71525; ASEADOS 0.11913 (see reports for precision).
The JSON/NPZ/CSV files are authoritative for this release, rather than rounded manuscript values.
Run `python scripts/verify_results.py` to recalculate recorded confusion-matrix metrics
without obtaining raw traffic or running training. This verifies saved outputs, not model validity.

## Installation and reproduction
Use Python 3.10+ and install `pip install -r requirements.txt` in a virtual environment.
Dependencies are minimum compatibility specifications, not a verified frozen historical environment.
Obtain InSDN and ASEADOS-SDN-IoT from their original providers and respect their licenses:
- InSDN dataset paper: https://doi.org/10.1109/ACCESS.2020.3022633
- ASEADOS-SDN-IoT dataset paper: https://doi.org/10.1016/j.iot.2026.101891

Place the three original InSDN CSVs in `raw/insdn/`, and the ASEADOS CSV in `raw/aseados/`.
Then run:
```
python code/prepare_insdn.py
python code/prepare_aseados.py
python scripts/init_workspace.py
python code/train_insdn.py --out workspace/experiments/insdn_original_shap_20261106T114718947350Z/hybrid7_simple_20261109a
python code/train_aseados.py --out workspace/experiments/aseados_hybrid7_20261112a/models
python scripts/search_attack.py
python scripts/evaluate_transfer.py
python scripts/train_defense.py
```
Commands use CPU when CUDA is unavailable for attack/defense; the historical original-training
scripts retain their CUDA resource checks. Set `SKBS_WORKSPACE` for an external workspace and
`SKBS_DEVICE=cpu` for CPU attack/defense runs. Output directories must not already exist.
Reproduction from raw data can be expensive. A new run may differ from recorded results.
The original pre-AT checkpoints and prepared flow arrays are **not included** in this initial
release; regenerate them using the supplied preprocessing and original training scripts.
Published defended weights cannot by themselves reproduce the pre-AT baseline.

Historical metadata records the original manifest hash alongside normalized file basenames.
The metadata alone is not prepared data. Do not substitute another split or scaler when loading
historical weights. The original training uses all dataset labels; the attack evaluation filters
to four attack categories and benign windows. Features are replaced at every window position;
Init Bwd Win Byts is modified only at TCP positions, using the TCP-benign training median.

## Scientific boundaries
- Models are simplified architecture-inspired implementations, not exact literature replications.
- Labels condition the offline intervention; this does not establish attacker knowledge in deployment.
- The held-out test data were historically examined in earlier experiments: this is not a fresh
  confirmatory test. Overlapping windows are correlated. One search/training seed was used.
- There is no packet-realizability, attacker-control or attack-functionality validation.
- Defenses are tested against fixed source-model feature sets, not adaptive post-defense search.
- FNR includes pre-existing misses. Conditional evasion is separately saved in the transfer report.
- Search query budgets differ between beam and greedy ablations; do not infer equal-query superiority.
- Cross-model transfer does not imply cross-dataset transfer.

## Data availability and assistance
Original datasets remain with their providers; derived numeric results and index files are supplied
here. No claim is made that all external comparison code is public. Code packaging, documentation,
English translation and figure preparation used AI assistance with author oversight; authors remain
responsible for checking the scientific content. Retain the original experimental records.
