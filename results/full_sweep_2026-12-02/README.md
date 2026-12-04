# Full sparsity and recurrence sweep

This experiment evaluates the requested grid of 5,400 networks: 180 parameter settings with 30 seeds each. The sweep saves each completed network and updates `progress.json` and `summary.csv` during training. Check `progress.json` for the current status; only `status: complete` means the full grid has finished. Each summary row includes its actual `n_seeds`.

| Parameter | Values |
| --- | --- |
| Hidden neurons N | 40, 80, 200 |
| Active positions k | 1, 2, 4, 6, 7, 8, 9, 10, 12, 16, 20, 32 |
| Seeds | 0 through 29 |
| Recurrent sweeps | 0, 1, 3, 5, 10 |
| Training | 100 AB epochs, then 100 AC epochs |
| Associations per list | 8 |
| Learning rate | 0.2 |
| Training examples | Full patterns and blank-associate probes |
| Soft activity penalty | Disabled |

The hard gate retains k/N hidden positions after settling, during both training and recall. Zero sweeps is the feedforward control. Task patterns and training order are matched by seed across widths. Weight initialization is matched across settings within each width. Changing width also changes capacity.

The grid incorporates 300 exactly matching recorded networks and computes 5,100 fresh networks. Reused rows retain their original results and are labeled in `result_origin`; source/runtime and training settings are checked before reuse. `metadata.json` records source hashes, the exact design, runtime, and the imported raw-file hashes. The model implementation is unchanged.

`finish_sweep.ps1` watches for training completion, independently validates the saved summaries and provenance, writes matched-seed recurrence comparisons and final findings, and regenerates the plots. `report_status.json` tracks this final stage separately from training.

## Plot saved results

From any PowerShell directory:

```powershell
$results = 'C:\Users\Mak\Attractors\Sparsity-github-repo\results\full_sweep_2026-12-02'
& 'C:\Program Files\R\R-4.3.1\bin\Rscript.exe' "$results\plot_results.R" $results
Invoke-Item "$results\retention_by_width.png"
```

The plotter also creates separate heatmaps of initial AB learning, AB recall after AC, and final AC learning, plus SVG versions. During training it labels plots PARTIAL, shows only complete 30-seed settings, and marks pending cells `--` rather than zero.

## Resume the sweep

The recorded runtime is Blender Python 3.10.12 with NumPy 1.23.5, matching the earlier experiments. The project metadata declares Python 3.11 or newer, but the local project environment references a missing interpreter.

```powershell
& 'C:\Program Files\Blender Foundation\Blender 3.6\3.6\python\bin\python.exe' 'C:\Users\Mak\Attractors\Sparsity-github-repo\results\full_sweep_2026-12-02\run_sweep.py' --workers 16
```

Completed rows are preserved. Resuming requires identical design, runner, model source, Python version, and NumPy version. With a working project environment, `uv run python` can replace the recorded interpreter when creating a new output directory.

## Final results

Completed all **5,400 networks**: 180 settings with 30 seeds each. The highest mean AB recall after AC was **62.08%**, at N=200, k=20, and 0 recurrent sweeps. Initial AB learning was 100.00% and final AC learning was 100.00% for that setting.

![AB retention versus active positions](retention_by_width.png)

![All mean AB retention values](ab_retention.png)

![Initial AB learning](ab_learning.png)

![Final AC learning](ac_learning.png)

Best feedforward setting within each width:

| N | k | Zeroed | Initial AB | AB after AC | Final AC | Sample SD of AB after AC |
| --- | --- | --- | --- | --- | --- | --- |
| 40 | 9 | 77.5% | 100.00% | 45.42% | 100.00% | 19.55 percentage points |
| 80 | 7 | 91.25% | 100.00% | 50.42% | 100.00% | 23.78 percentage points |
| 200 | 20 | 90% | 100.00% | 62.08% | 100.00% | 18.71 percentage points |

Of 144 matched comparisons against zero recurrence, 0 had a higher mean final AB recall. `paired_recurrence.csv` records the paired differences and the numbers of seeds helped, harmed, or tied; these are descriptive comparisons, without significance tests.

`best_settings.csv` preserves all ties for best mean AB retention within each width/sweep budget. Always inspect acquisition alongside retention, especially for one-winner settings. The maximum is selected from this tested grid; it is not a held-out generalization estimate. Width changes capacity as well as k/N. These findings apply to this task and training regime.

All 180 saved summaries were independently recomputed from their 30 raw seeds. The complete grid, 300 reused rows, 5,100 fresh rows, provenance, and 20 core model/sparsity/sweep checks passed validation. See `analysis_checks.json` and `model_checks.log`.
