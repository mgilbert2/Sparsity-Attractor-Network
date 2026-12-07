# kWTA inside Hopfield settling: matched 240- and 200-network reruns

Recurrent inhibition improved mean AB retention in 15 of 25 sparse recurrent settings, tied in 5, and reduced it in 5. These are descriptive comparisons across ten matched seeds per setting.

The highest new recurrent mean retention was 12.50% with 4/40 winners and 10 sweeps (previously 1.25%). It learned 100.00% of AB before AC and 100.00% of AC afterward.

Among recurrent settings that learned both lists fully in every seed, the best retention was 12.50% with 4/40 winners and 10 sweeps (previously 1.25%).

| Hidden width | Best new recurrent retention | Best feedforward retention |
| --- | --- | --- |
| 40 | 12.50% | 40.00% |
| 80 | 3.75% | 50.00% |
| 200 | 1.25% | 52.50% |

These maxima select different winner counts and sweep settings. Consult acquisition below before interpreting a high retention score as protection of learned associations.

![Matched retention comparison](retention_comparison.png)

![Paired retention changes](paired_changes.png)

![Acquisition and retention](learning_and_retention.png)

## What changed

The default `recurrent` mode applies kWTA to `sigmoid(drive)` before the first sweep, then after every complete sweep of asynchronous neuron updates, during both training and recall. Every sweep visits every neuron, including previous losers, in the original index order. The next sweep therefore begins with only k nonzero positions; activity can become dense inside a sweep before the next competition. This is inhibition between full sweeps, not after each individual neuron update. The encoder drive remains present throughout.

Backpropagation follows the actual updates and every gate, including the initial gate. Hard top-k masks pass derivatives through winning values while holding the selected winners fixed locally; winner changes remain nondifferentiable. `--kwta-mode readout` retains the previous dynamics and applies the gate only before decoding. The usual continuous Hopfield energy-descent guarantee applies to the dense asynchronous updates; the extra hard gates are not guaranteed to lower that energy. This experiment uses fixed sweep budgets.

## Matched design

All 440 networks were trained fresh: 240 with 40 hidden units, winner counts 1/2/3/4/8/40, and 0/3/6/10 sweeps; 200 with 80 or 200 hidden units, winner counts 1/2/4/8 plus a 20%-retained control, and 0/3 sweeps. Each setting uses seeds 0–9, eight associations per list, 100 AB then 100 AC epochs, learning rate 0.2, full-pattern and probe training, and no soft penalty. Task generation, initialization, training order, and recall scoring are unchanged. AB retention is AB recall after AC training against all B and C candidates.

Archived readout-only results are loaded directly from the original two `raw.csv` files. Three representative legacy networks reproduced all six archived metrics exactly. All 190 dense or feedforward control networks also reproduce the archived metrics within 1e-10. Original results are preserved.

The recorded environment matches the old grids: Blender Python 3.10.12 and NumPy 1.23.5. The project virtual environment points to a missing interpreter, so it could not be used. All 34 checks passed; two Python 3.11 starred tuple subscripts in the condition tests were converted to equivalent tuple concatenation in memory for Python 3.10. The repository test source was preserved. Figures use base R 4.3.1.

## 240-network grid

| Hidden | Kept | Sweeps | Old AB retained | New AB retained | Change (pp) | New AB learned | New AC learned | Fully learned seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 40 | 1 | 0 | 18.75% | 18.75% | +0.00 | 56.25% | 52.50% | 0/10 |
| 40 | 1 | 3 | 10.00% | 6.25% | -3.75 | 55.00% | 58.75% | 0/10 |
| 40 | 1 | 6 | 12.50% | 7.50% | -5.00 | 45.00% | 53.75% | 0/10 |
| 40 | 1 | 10 | 12.50% | 7.50% | -5.00 | 45.00% | 53.75% | 0/10 |
| 40 | 2 | 0 | 15.00% | 15.00% | +0.00 | 96.25% | 96.25% | 6/10 |
| 40 | 2 | 3 | 3.75% | 7.50% | +3.75 | 90.00% | 92.50% | 3/10 |
| 40 | 2 | 6 | 3.75% | 7.50% | +3.75 | 85.00% | 88.75% | 1/10 |
| 40 | 2 | 10 | 3.75% | 6.25% | +2.50 | 91.25% | 91.25% | 2/10 |
| 40 | 3 | 0 | 18.75% | 18.75% | +0.00 | 98.75% | 98.75% | 8/10 |
| 40 | 3 | 3 | 1.25% | 7.50% | +6.25 | 97.50% | 100.00% | 8/10 |
| 40 | 3 | 6 | 5.00% | 8.75% | +3.75 | 98.75% | 100.00% | 9/10 |
| 40 | 3 | 10 | 5.00% | 6.25% | +1.25 | 100.00% | 100.00% | 10/10 |
| 40 | 4 | 0 | 20.00% | 20.00% | +0.00 | 100.00% | 100.00% | 10/10 |
| 40 | 4 | 3 | 3.75% | 5.00% | +1.25 | 100.00% | 100.00% | 10/10 |
| 40 | 4 | 6 | 1.25% | 8.75% | +7.50 | 100.00% | 100.00% | 10/10 |
| 40 | 4 | 10 | 1.25% | 12.50% | +11.25 | 100.00% | 100.00% | 10/10 |
| 40 | 8 | 0 | 40.00% | 40.00% | +0.00 | 100.00% | 100.00% | 10/10 |
| 40 | 8 | 3 | 0.00% | 1.25% | +1.25 | 100.00% | 100.00% | 10/10 |
| 40 | 8 | 6 | 1.25% | 0.00% | -1.25 | 100.00% | 100.00% | 10/10 |
| 40 | 8 | 10 | 0.00% | 1.25% | +1.25 | 100.00% | 100.00% | 10/10 |
| 40 | 40 | 0 | 0.00% | 0.00% | +0.00 | 100.00% | 100.00% | 10/10 |
| 40 | 40 | 3 | 0.00% | 0.00% | +0.00 | 100.00% | 100.00% | 10/10 |
| 40 | 40 | 6 | 0.00% | 0.00% | +0.00 | 100.00% | 100.00% | 10/10 |
| 40 | 40 | 10 | 0.00% | 0.00% | +0.00 | 100.00% | 100.00% | 10/10 |

## 200-network grid

| Hidden | Kept | Sweeps | Old AB retained | New AB retained | Change (pp) | New AB learned | New AC learned | Fully learned seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 80 | 1 | 0 | 20.00% | 20.00% | +0.00 | 53.75% | 57.50% | 0/10 |
| 80 | 1 | 3 | 1.25% | 0.00% | -1.25 | 48.75% | 51.25% | 0/10 |
| 80 | 2 | 0 | 17.50% | 17.50% | +0.00 | 97.50% | 90.00% | 5/10 |
| 80 | 2 | 3 | 1.25% | 3.75% | +2.50 | 93.75% | 93.75% | 3/10 |
| 80 | 4 | 0 | 23.75% | 23.75% | +0.00 | 100.00% | 100.00% | 10/10 |
| 80 | 4 | 3 | 0.00% | 1.25% | +1.25 | 100.00% | 100.00% | 10/10 |
| 80 | 8 | 0 | 50.00% | 50.00% | +0.00 | 100.00% | 100.00% | 10/10 |
| 80 | 8 | 3 | 0.00% | 1.25% | +1.25 | 100.00% | 100.00% | 10/10 |
| 80 | 16 | 0 | 45.00% | 45.00% | +0.00 | 100.00% | 100.00% | 10/10 |
| 80 | 16 | 3 | 0.00% | 0.00% | +0.00 | 100.00% | 100.00% | 10/10 |
| 200 | 1 | 0 | 20.00% | 20.00% | +0.00 | 61.25% | 56.25% | 0/10 |
| 200 | 1 | 3 | 0.00% | 1.25% | +1.25 | 38.75% | 45.00% | 0/10 |
| 200 | 2 | 0 | 18.75% | 18.75% | +0.00 | 97.50% | 95.00% | 6/10 |
| 200 | 2 | 3 | 0.00% | 0.00% | +0.00 | 83.75% | 92.50% | 2/10 |
| 200 | 4 | 0 | 21.25% | 21.25% | +0.00 | 100.00% | 100.00% | 10/10 |
| 200 | 4 | 3 | 0.00% | 0.00% | +0.00 | 96.25% | 100.00% | 9/10 |
| 200 | 8 | 0 | 52.50% | 52.50% | +0.00 | 100.00% | 100.00% | 10/10 |
| 200 | 8 | 3 | 0.00% | 0.00% | +0.00 | 100.00% | 100.00% | 10/10 |
| 200 | 40 | 0 | 38.75% | 38.75% | +0.00 | 100.00% | 100.00% | 10/10 |
| 200 | 40 | 3 | 0.00% | 0.00% | +0.00 | 100.00% | 100.00% | 10/10 |

Values are means across ten seeds. Change is new minus old AB retention in percentage points. Fully learned seeds reach 100% AB before AC and 100% AC afterward in the new mode. Sample SDs, old acquisition scores, seedwise differences, and comparisons restricted to seeds that fully learned both lists in both modes are included in the CSVs. No claim of statistical significance or generalization beyond this protocol is made.

## Files

- `raw.csv`: all 440 freshly trained networks, settings, seed, mode, metrics, and timing.
- `summary.csv`: both gate modes for all 44 settings (88 rows), means and sample SDs.
- `comparison.csv`: 44 matched comparisons, acquisition, retention changes, and seed counts.
- `paired_seeds.csv`: all 440 matched old/new pairs and metric differences.
- `metadata.json`, `progress.json`, `run.log`: provenance, progress, and execution history.
- `validation.json`, `legacy_reproduction.json`, `model_checks.json`, `model_checks.log`: validation receipts.
- `run_sweeps.py`, `analyze_results.py`, `check_model.py`, `plot_results.R`: reproducible code.
- PNG and SVG figures: retention, paired changes, and acquisition alongside retention.

## Reproduce

From the repository root, use the recorded interpreter to match the archived baselines. The comparison validator requires the same Python and NumPy versions as those archives:

```powershell
$experimentPython = 'C:\Program Files\Blender Foundation\Blender 3.6\3.6\python\bin\python.exe'
& $experimentPython results/recurrent_kwta_2026-12-06/run_sweeps.py --workers 8 --output results/recurrent_kwta_rerun
& $experimentPython results/recurrent_kwta_2026-12-06/check_model.py --output results/recurrent_kwta_rerun
& $experimentPython results/recurrent_kwta_2026-12-06/analyze_results.py --output results/recurrent_kwta_rerun
& 'C:\Program Files\R\R-4.3.1\bin\Rscript.exe' results/recurrent_kwta_2026-12-06/plot_results.R results/recurrent_kwta_rerun
```

The interpreter path is also saved in `metadata.json`. Completed networks are flushed as they finish. Resume is allowed only with matching source, runner, references, design, Python version, and NumPy version.
