# Hopfield hidden sparsity sweeps - November 25, 2026

This experiment varies hard readout sparsity and a soft hidden activity target in the current encoder / Hopfield / decoder model. Both sweeps use three recurrent sweeps. The hard k-winner gate is applied **after recurrent settling**, before the decoder; it does not impose sparse states during the recurrent updates.

## Design

| Setting | Value |
| --- | --- |
| Hidden neurons | 40 |
| Hopfield sweeps per input | 3 |
| Associations per list | 8 |
| Training | 100 AB epochs, then 100 AC epochs |
| Learning rate | 0.2 |
| Training examples | Complete patterns and blank-associate probes |
| Recall probes | A and list context supplied; associate blank |
| Seeds | 0, 1, 2, 3, 4, matched across conditions |
| Soft penalty weight | 1.0; inactive when the target is unset |

The hard sweep retains fractions 0.05, 0.1, 0.2, 0.4, and 1.0: respectively 2, 4, 8, 16, and 40 hidden positions. The soft target is unset throughout this sweep. The soft sweep tests no penalty and targets 0.05, 0.1, 0.2, and 0.4, with every hidden position retained. A target specifies mean activation, not a count of active neurons.

Each family has 25 runs. Together these are 50 executed runs and 45 distinct configuration/seed combinations: the dense, no-penalty control is deliberately run in both families, and all six measured metrics must match exactly for each of its five seeds. No feedforward control or combined hard-plus-soft conditions are included in this experiment.

## Results

Means across five seeds:

| Hard retained fraction (positions) | AB learned | AB retained after AC | AC learned | Mean hidden activity |
| --- | --- | --- | --- | --- |
| 5% (2) | 97.5% | 2.5% | 92.5% | 0.048 |
| 10% (4) | 100% | 5% | 100% | 0.098 |
| 20% (8) | 97.5% | 0% | 100% | 0.194 |
| 40% (16) | 100% | 0% | 100% | 0.350 |
| 100% (40) | 100% | 0% | 100% | 0.343 |

| Soft mean-activity target | AB learned | AB retained after AC | AC learned | Mean hidden activity |
| --- | --- | --- | --- | --- |
| No penalty | 100% | 0% | 100% | 0.343 |
| 0.05 | 100% | 0% | 100% | 0.128 |
| 0.1 | 100% | 0% | 100% | 0.150 |
| 0.2 | 100% | 2.5% | 100% | 0.209 |
| 0.4 | 100% | 0% | 100% | 0.388 |

The highest mean AB retention was 5% with four retained positions. This came from two correctly retained pairs in one seed; the other four seeds retained none. With two retained positions, one seed retained one AB pair, but its AC recall was only 62.5%. The soft target of 0.2 retained one AB pair in one seed, giving a 2.5% mean. Other soft targets and the dense controls retained no AB pairs. These conditions show limited retention rather than reliable protection against interference.

Bars in the plots show means and error bars show sample standard deviations across five seeds. Recall fractions are scored against all B and C candidates, so a wrong-list response counts as an error. Hidden activity is measured on final recall probes from both lists, after any k-winner gate.

![Hard k-winner sweep](hard_sparsity.png)

![Soft activity-target sweep](soft_sparsity.png)

## Files

- `hard_raw.csv` and `soft_raw.csv`: one row per run, including training settings, seed, retained count, recall, forgetting, and measured hidden activity.
- `hard_summary.csv` and `soft_summary.csv`: means and sample standard deviations for each condition.
- `hard_sparsity.png` / `.svg` and `soft_sparsity.png` / `.svg`: raster and vector plots of learning, retention, and measured activity.
- `metadata.json`: Python and NumPy versions, platform, code commit, source hashes, settings, timing, and plotting backend.
- `validation.json`: run-grid, metric, and duplicated-control validation.
- `run.log`: training progress, with one line per completed run.
- `run_sweeps.py`: reproducible experiment runner using the existing model and sweep functions.
- `plot_results.R`: optional base R plotting fallback when Matplotlib is unavailable.

## Reproduce

Run from the repository root after the usual `uv sync --python 3.11` setup. Choose a new output folder to preserve this recorded experiment:

```powershell
uv run python results/hopfield_sparsity_2026-11-25/run_sweeps.py --output results/hopfield_sparsity_rerun
```

The runner uses Matplotlib when available, with base R as an optional fallback. To regenerate only the recorded plots:

```powershell
uv run python results/hopfield_sparsity_2026-11-25/run_sweeps.py --plots-only
```

Equivalent existing CLI commands for the same training conditions are:

```powershell
just sweep --hopfield-steps 3 --targets none 0.05 0.1 0.2 0.4 --seeds 0 1 2 3 4 --hidden 40 --pairs 8 --epochs-ab 100 --epochs-ac 100 --lr 0.2 --sparsity 1.0 --sparsity-weight 1 --output figures/hopfield_soft.csv --plot figures/hopfield_soft.png

foreach ($fraction in 0.05, 0.1, 0.2, 0.4, 1.0) {
    just sweep --hopfield-steps 3 --targets none --sparsity $fraction --seeds 0 1 2 3 4 --hidden 40 --pairs 8 --epochs-ab 100 --epochs-ac 100 --lr 0.2 --output "figures/hopfield_hard_$fraction.csv"
}
```

The CLI loop writes separate files for each hard fraction. The experiment runner consolidates these into one raw file and one correctly grouped summary. Its results folder is tracked by Git; the CLI examples above use the ignored `figures/` folder for exploratory reruns.

## Validation and limits

The model's 20 existing tests passed on Python 3.12.14 with NumPy 2.3.5 before this sweep. The original model source was not modified. Completed raw rows are flushed to disk throughout execution, and the runner checks coverage, finite metric values, retained counts, forgetting calculations, activity bounds, and exact agreement between duplicated controls. The exact environment and source hashes are recorded in `metadata.json`.

These are trained associations, not held-out generalization tests. Five seeds and this single training regime do not establish that a sparsity setting reliably prevents interference. In particular, preserving AB must be considered alongside learning AC and the initial success in learning AB.
