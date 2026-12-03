# Extreme readout sparsity: up to 99.5% zeroed

This follow-up trained 200 fresh networks with 80 or 200 hidden neurons, comparing feedforward processing (zero recurrent sweeps) with three Hopfield sweeps. The highest mean AB retention was 52.5% for the feedforward model with 8/200 positions retained (96% zeroed). Turning sparsity all the way up to a single winner impaired acquisition and did not rescue the recurrent model.

## Visual results

![Original sweep: learning and retention](original_sweep.png)

![Retention at each hidden width, including individual seeds](retention_by_width.png)

![Acquisition and retention together](learning_and_retention.png)

The original figure includes 0, 3, 6, and 10 sweeps. Follow-up figures compare 0 and 3 sweeps. The 40-neuron panels reuse the original experiment; the 80- and 200-neuron panels are fresh runs. Settings on each horizontal axis are equally spaced categories, ordered from less to more zeroed, rather than a numerical percentage scale. The retention-only plot shows all ten seeds as small marks. Error bars in the acquisition/retention figure are sample standard deviations, clipped at 0% and 100%; they are not confidence intervals.

## Design

| Setting | Value |
| --- | --- |
| Fresh hidden widths | 80, 200 |
| Positions retained at width 80 | 1, 2, 4, 8, 16 |
| Positions retained at width 200 | 1, 2, 4, 8, 40 |
| Recurrence | 0 or 3 sweeps in both training and recall |
| Seeds | 0 through 9 for every setting |
| Associations | 8 AB, then 8 AC |
| Training | 100 AB epochs, then 100 AC epochs |
| Learning rate | 0.2 |
| Training inputs | Complete patterns and blank-associate probes |
| Soft activity penalty | Disabled |

The largest retained count at each new width is a 20%-retained control. It permits a comparison at the same retained fraction as the original winning 8/40 setting. Task patterns and training order are matched across widths by seed. Encoder, decoder, and recurrent initialization are matched across sparsity/recurrence settings within each width; changing width changes weight dimensions and model capacity.

The existing 40-neuron layer cannot retain fewer than one position: smaller dial values all give the same 1/40 readout. Wider layers permit more zeroed positions while retaining at least one neuron. The hard gate remains after settling, before decoding. Recurrent hidden states remain continuous throughout their sweeps.

## AB recall after AC learning

Means across 10 seeds, scored against all B and C candidates using A and the original list context with the associate blank.

| Hidden width | Kept | Zeroed | Feedforward | Hopfield, 3 sweeps |
| --- | --- | --- | --- | --- |
| 80 | 16 | 80% | 45% | 0% |
| 80 | 8 | 90% | 50% | 0% |
| 80 | 4 | 95% | 23.75% | 0% |
| 80 | 2 | 97.5% | 17.5% | 1.25% |
| 80 | 1 | 98.75% | 20% | 1.25% |
| 200 | 40 | 80% | 38.75% | 0% |
| 200 | 8 | 96% | 52.5% | 0% |
| 200 | 4 | 98% | 21.25% | 0% |
| 200 | 2 | 99% | 18.75% | 0% |
| 200 | 1 | 99.5% | 20% | 0% |

The 8/200 feedforward setting learned AB fully before AC and learned AC fully afterward in every seed. Final AB recall ranged from 37.5% to 75%, with a mean of 52.5% and sample SD of 12.91 percentage points. The matched 8/200 Hopfield setting also acquired both lists fully in every seed, but retained none of AB. The feedforward model with 8/80 retained 50% on average and also fully learned both lists in every seed.

At the most extreme 1/200 setting, feedforward initial AB recall was only 61.25% and final AC recall was 56.25%; final AB recall was 20%. The corresponding Hopfield figures were 45%, 48.75%, and 0%. These one-winner settings do not demonstrate preservation of fully acquired lists.

The new highest mean exceeds the original 8/40 feedforward mean of 40%, but width and capacity changed along with the retained fraction. This experiment does not isolate a causal effect of the sparse fraction across widths or establish a statistically significant improvement. Within each new width, pushing the gate to one or two winners did not produce the best retention. These findings apply to this fixed task and training regime.

## Files and checks

- `raw.csv`: all 200 fresh networks, including training settings, learning/retention, activity, and timing.
- `summary.csv`: means, sample deviations, and acquisition/retention counts for all 20 configurations.
- `metadata.json`: design, source commit/hashes, runtime, and timing.
- `validation.json`: complete unique grid, fixed training protocol, bounded finite metrics, exact retained counts, forgetting identities, activity bounds, and recall increments.
- `checks.json`: independently recomputed CSV summaries, reference reproducibility, and 20 passing core model/sparsity/sweep checks.
- `model_checks.log`: the numerical gradient, dynamics, feedforward equivalence, sparsity, statistics, and CLI checks from `test_model.py`, `test_sparsity.py`, and `test_sweep.py`.
- `run.log`, `run_sweep.py`, `check_results.py`, and `plot_results.R`: execution log and reproducible analysis.
- PNG and SVG versions of all three figures; `sweep-results.html` is the conversation's interactive chart fragment.

The original and new experiments use identical model source and the same Python/NumPy runtime. Three representative original networks were retrained (one-winner feedforward, eight-winner feedforward, and eight-winner Hopfield, seed 0); all six recorded metrics reproduced exactly. The 200-network grid and every saved summary passed validation.

The recorded run used the available Blender Python 3.10.12 with NumPy 1.23.5 because the project virtual environment references a missing interpreter. Project metadata declares Python 3.11 or newer. All experiment/model code executed directly; core test files were unchanged. Base R 4.3.1 rendered the standalone figures.

## Reproduce

With the usual Python 3.11+ project environment, choose a new output folder:

```powershell
uv run python results/extreme_sparsity_2026-12-02/run_sweep.py --output results/extreme_sparsity_rerun --workers 4
& 'C:\Program Files\R\R-4.3.1\bin\Rscript.exe' results/extreme_sparsity_2026-12-02/plot_results.R results/extreme_sparsity_rerun
```

The runner resumes only when design, model source, runner source, Python version, and NumPy version match the recorded metadata. The recorded interpreter path is in `metadata.json`; use it instead of `uv run python` to reproduce the exact fallback environment. `check_results.py` verifies the recorded folder beside that script.
