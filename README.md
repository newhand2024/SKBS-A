# SKBS-A: feature-space adversarial attacks and consistency training

Research artifacts for **Adversarial Attack and Defense Methods for Software-Defined Networks**.
This release contains the authors' SKBS-A attack, seven simplified neural detectors,
ordinary adversarial-training control and consistency-regularized defense, and recorded
InSDN / ASEADOS-SDN-IoT experimental outputs. 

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

### Colour publication figures (9 December 2026)

The new colour versions of Figures 1–7 are in [`figures/color/`](figures/color/),
as PDF/SVG vectors and 1000-dpi PNGs at 9 cm width. Earlier monochrome versions
remain unchanged in `figures/`. English labels, plotted values, flow geometry,
Figure 3 inward ticks and the increased legend spacing are retained. Text in
the colour vectors is converted to outlines for portability.

To reproduce the colour exports from the original vector assets:
```
pip install -r requirements-figures.txt
python scripts/draw_publication_color.py --font /path/to/times.ttf
```
On Windows, the script defaults to `C:/Windows/Fonts/times.ttf`. The font is not
redistributed. Install Poppler separately and ensure `pdftoppm` is on PATH for
PNG export. Use `--out`, `--width-cm` and `--png-dpi` to override output settings.
For matching text outlines, use Times New Roman; another supplied font may change
text appearance. This script deterministically recolours supplied SVG geometry;
it does not invent data or use a text-to-image generation model. Structural
assertions check that only colours change before uniform scaling/text outlining.
Use `scripts/plot_results.py` for fresh data-driven statistical chart renderings.
