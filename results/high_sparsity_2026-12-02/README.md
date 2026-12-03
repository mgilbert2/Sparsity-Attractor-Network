# Very sparse readouts and longer settling - December 2, 2026

This 240-network experiment pushes hard readout sparsity to 97.5% zeroed positions and increases Hopfield settling from 3 to 6 and 10 sweeps. A feedforward control uses zero recurrent sweeps. Longer settling did not produce a consistent retention improvement in this training regime.

## Design

| Setting | Value |
| --- | --- |
| Hidden neurons | 40 |
| Positions retained per pattern | 1, 2, 3, 4, 8, 40 |
| Retained fractions | 0.025, 0.05, 0.075, 0.1, 0.2, 1.0 |
| Recurrent sweeps per input | 0, 3, 6, 10 |
| Seeds | 0 through 9, matched across every setting |
| Associations per list | 8 |
| Training | 100 AB epochs, then 100 AC epochs |
| Learning rate | 0.2 |
| Training examples | Complete patterns and blank-associate probes |
| Soft activity penalty | Disabled (target unset) |

The CLI calls the retained fraction `--sparsity`: a smaller value means more zeroed positions. With 40 hidden neurons, one winner is the minimum, so fractions below 0.025 do not create a sparser readout.

The hidden state remains continuous throughout recurrent settling. The hard k-winner gate is applied afterward, before decoding. Each network trains and recalls using its specified sweep budget. Changing this budget changes the training dynamics as well as inference.

Initial AB learning is the matched Baseline endpoint within each AB-then-AC run. The existing condition checks verify that this equals an independent AB-only run with the same seed. Final recall uses the original A and list context, with the associate blank, and is scored against all B and C candidates.

## AB retained after AC training

Mean recall across 10 seeds. Zero recurrent sweeps is the feedforward control.

| Kept positions (fraction) | 0 sweeps | 3 sweeps | 6 sweeps | 10 sweeps |
| --- | --- | --- | --- | --- |
| 1/40 (2.5%) | 18.75% | 10% | 12.5% | 12.5% |
| 2/40 (5%) | 15% | 3.75% | 3.75% | 3.75% |
| 3/40 (7.5%) | 18.75% | 1.25% | 5% | 5% |
| 4/40 (10%) | 20% | 3.75% | 1.25% | 1.25% |
| 8/40 (20%) | 40% | 0% | 1.25% | 0% |
| 40/40 (100%) | 0% | 0% | 0% | 0% |

The strongest setting in this grid was the feedforward control retaining 8 positions: mean AB retention was 40%, with sample SD 15.37 percentage points. Every seed learned both lists fully, and every seed retained at least one AB association. The dense feedforward control retained none.

For Hopfield models retaining 2 to 8 positions, the highest mean AB retention was 5%, with three winners and either 6 or 10 sweeps. In each case, one seed retained four of eight AB pairs and the other nine seeds retained none. Both settings learned 100% of AB initially and 96.25% of AC on average.

Six and ten sweeps produced identical initial AB, final AB, and final AC recall in 59 of the 60 matched networks.

One-winner Hopfield readouts had higher mean retention, but weak acquisition: at 10 sweeps, initial AB recall was 47.5%, final AB recall was 12.5%, and AC recall was 43.75%. This does not demonstrate preservation of well-learned lists.

The plots show all three recall measures. Error bars in the second figure are sample standard deviations across seeds, with displayed lower bounds clipped at zero. They are not confidence intervals. These results describe the trained associations in this fixed task and training regime.

![Mean recall across the full grid](recall_map.png)

![Learning and retention with seed variability](learning_and_retention.png)

## Files and validation

- [raw.csv](raw.csv): 240 networks, including seeds, training settings, recall, hidden activity, forgetting, and runtime.
- [summary.csv](summary.csv): 24 settings, means, sample standard deviations, and seed counts.
- [metadata.json](metadata.json): design, environment, source commit and hashes, and timing.
- [validation.json](validation.json): complete unique grid, bounded finite metrics, retained counts, activity bounds, forgetting identities, and recall increments.
- [previous_results_check.json](previous_results_check.json): all 20 overlapping runs reproduce the six archived November 25 metrics to absolute tolerance 1e-10.
- [model_checks.json](model_checks.json) and [condition_checks.log](condition_checks.log): 20 direct checks passed, plus eight condition checks with the syntax adaptation described below.
- PNG and SVG versions of both figures, [run.log](run.log), [run_sweep.py](run_sweep.py), and [plot_results.R](plot_results.R).

The recorded run used the available Blender Python 3.10.12 runtime with NumPy 1.23.5 because the project virtual environment referenced a missing interpreter. The project declares Python 3.11 or newer. All model and experiment code ran directly under the fallback. For eight condition tests, two Python 3.11 starred tuple subscripts were rewritten to equivalent tuple concatenation in memory; the repository test files were preserved. Base R 4.3.1 rendered the plots.

## Reproduce

From the repository root, after the usual Python 3.11+ project setup, choose a new output folder:

```powershell
uv run python results/high_sparsity_2026-12-02/run_sweep.py --output results/high_sparsity_rerun --workers 4
& 'C:\Program Files\R\R-4.3.1\bin\Rscript.exe' results/high_sparsity_2026-12-02/plot_results.R results/high_sparsity_rerun
```

The runner resumes completed rows only when the model source, design, Python version, and NumPy version match its recorded metadata. Repeating it on a completed output folder validates the existing grid without training again. The recorded local interpreter path is in `metadata.json`; it can replace `uv run python` to use the exact fallback environment.
