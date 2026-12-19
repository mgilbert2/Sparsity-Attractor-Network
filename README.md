# Sparsity Attractor Network

A model of AB/AC paired-associate learning, with a continuous Hopfield network as the hidden layer of an autoencoder.

## Setup

The project declares Python 3.11 or newer. Python and dependencies are managed with `uv`. From the repository root:

```powershell
uv python install 3.11
uv sync --python 3.11
just
just run
```

`just` lists the common commands, and `just run` trains one network. The shortcuts require `just` and `uv` on your PATH; each recipe runs a Python module through `uv`. If you prefer to skip `just`, use `uv run python -m src.abac` for a single run or `uv run python -m src.sweep` for a sweep, with the same options.

## The network

The input and output layers are split into three parts:

- A, the cue item
- B/C, the associated item (B on the first list, C on the second)
- L, the list context (AB or AC)

The network learns to reproduce its input on its output. To test recall, it is given A and L with the B/C part blank, and it has to fill in B or C on the output.

By default, the input and output each have 50 units: 20 for A, 20 for B/C, and 10 for context. Each A, B, or C item has exactly 4 active units. The two contexts activate opposite halves of the context units. These input-pattern settings are defined by `Layout` in [src/patterns.py](src/patterns.py).

```text
input [A | B/C | L] --W--> hidden Hopfield network --W_out--> output [A | B/C | L]
                              recurrent W_R
```

The encoder supplies a drive `u = x @ W + b`. Hidden activations start at `sigmoid(u)`, then the Hopfield network updates one neuron at a time using `h[i] = sigmoid(u[i] + h @ W_R[:, i])`. The encoder's drive stays present throughout these updates. Each sweep visits every hidden neuron once; the decoder reads the hidden state after the requested number of sweeps.

`W_R` is symmetric with a zero diagonal, so there are no self-connections. Encoder, recurrent, and decoder weights learn together by backpropagation through the sweeps. This uses continuous sigmoid activations, following the [graded-response Hopfield model](https://pmc.ncbi.nlm.nih.gov/articles/PMC345226/), with a fixed sweep budget rather than a convergence test. It does not separately store patterns with a Hebbian learning rule.

Neurons are visited in index order on each sweep. The fixed sweep count bounds computation but does not guarantee that the state has reached equilibrium. Recurrent gradients are projected onto symmetric, zero-diagonal connections after backpropagating through the actual update sequence. Encoder and decoder weights are independent; the decoder is not constrained to be the encoder's transpose.

Optional k-winners-take-all inhibition now applies **inside** Hopfield settling by default (`--kwta-mode recurrent`). It gates the initial sigmoid state and the state after every complete asynchronous sweep. `--sparsity` sets the fraction of hidden positions retained: `k = max(1, round(sparsity * n_hidden))`. The k largest activations keep their values and all other positions are set to zero. For example, `--hidden 40 --sparsity 0.1` retains 4 positions per pattern. The default, `--sparsity 1.0`, retains every position. The minimum is one retained position, including when the fraction is zero.

Each sweep starts from a sparse state and visits every neuron, including previous losers. Activations can become dense during that sweep before kWTA is applied again. Training backpropagates through the neuron updates and every gate. The hard gates need not lower the usual continuous Hopfield energy, so the energy-descent guarantee applies only to the dense asynchronous updates. With zero recurrent sweeps, this reproduces the feedforward k-winner model. Use `--kwta-mode readout` for the previous behavior: dense settling followed by a single gate before decoding. Both modes are identical with all positions retained or with zero sweeps.

## Running

| Command | Purpose |
| --- | --- |
| `just` | List common commands. |
| `just run` | Train AB, then AC, and print recall; `--condition baseline` trains AB only. |
| `just plot` | Also save the recall curve to `figures/abac.png`. |
| `just pure` | Train on complete patterns only, without blank-slot probes. |
| `just task` | Print the generated patterns. |
| `just sweep` | Compare hidden activity targets, or named Baseline/Interference conditions. |
| `just replot` | Redraw plots from saved summary CSVs, e.g. `just replot figures/*_summary.csv`. |
| `just test` | Run the numerical and experiment checks. |

The hidden layer uses 3 recurrent sweeps by default. For example, `just run --hopfield-steps 5` uses 5 sweeps, and `just run --hopfield-steps 0` reproduces the original feedforward autoencoder. `--hidden` still controls the number of hidden neurons. `--no-probes` controls training examples and works with either setting.

Run the numerical gradient and model checks with `uv run python -m unittest discover -s tests`.

`just run` first trains on all the AB pairs for 100 epochs, then on all the AC pairs for 100 epochs. After each epoch it tests every pair on both lists. The AB and AC columns show the fraction of pairs recalled correctly. With 8 pairs, 2 correct is 2/8 = 0.25.

The AB-to-AC switch measures catastrophic interference: whether learning AC causes the network to forget AB. Recurrent connections alone do not guarantee that the model retains both lists.

Recall compares the reconstructed B/C slot with every B and C candidate by squared distance. A wrong-list response counts as an error. Both lists are tested after every epoch. High AB recall before the switch and high AC recall afterward show that each list can be learned; preserving AB **after AC training** is the test of resistance to interference. These are trained associations, so this experiment does not measure generalization to held-out pairs. The printed values are recall fractions, not reconstruction losses.

### Baseline and Interference conditions

Both conditions measure recall of **B from A + context1**, with the associate slot blank:

| Condition | Training before the AB recall test |
| --- | --- |
| `baseline` | Learn A-B-context1, then test A + context1. No AC training. |
| `interference` | Learn A-B-context1, learn A-C-context2, then test A + context1. |

Context1 is the existing AB list context; context2 is the existing AC list context. The A cues are shared between lists. For each training setting and seed, the condition sweep trains AB once, then copies the complete checkpoint for each condition, including the task patterns and next training shuffle. Only Interference continues through AC. With the default probe training, both full AB examples and A + context1 probes teach the AB associations. `--no-probes` disables probe training while keeping the same recall test.

For a single network, choose the condition explicitly:

```powershell
just run --condition baseline --sparsity 0.1
just run --condition interference --sparsity 0.1
```

For a Hopfield-only comparison across five hard sparsity fractions and five matched seeds, run:

```powershell
just sweep --conditions baseline interference --sparsities 0.05 0.1 0.2 0.4 1.0 --targets none --hopfield-steps 3 --seeds 0 1 2 3 4 --output results/hopfield_conditions/conditions.csv --plot results/hopfield_conditions/conditions.png
```

This produces 50 condition rows: five fractions x five seeds x two conditions. Baseline uses 100 AB epochs and zero AC epochs; Interference uses 100 of each. The plot compares AB recall for Baseline and Interference at each fraction. Hard sparsity applies initially and after every recurrent sweep; add `--kwta-mode readout` to reproduce the earlier gate location. To compare soft targets instead, use `--sparsity 1.0 --targets none 0.05 0.1 0.2 0.4` in place of `--sparsities ... --targets none`.

With `--conditions`, raw and summary CSVs label each condition and record the actual training epochs, `test_list=AB`, and `test_context=context1`. `ab_recall` is the primary outcome, `ab_after_ab` records the matched AB endpoint, and `ab_forgetting` is their difference. `mean_hidden` and `fraction_above_half` use only the AB recall probes at that condition's final state. Summary columns use `_mean` and `_sd` for means and sample standard deviations across seeds, grouped separately for every condition and training configuration.

The earlier wide-format sweep remains available when `--conditions` is omitted: `ab_after_ab` corresponds to Baseline and `ab_after_ac` to Interference. Its hidden activity metrics continue to pool final probes from both lists. This preserves the format of the recorded experiments below. `--sparsities` requires named conditions; `--sparsity` chooses a single fixed fraction in either mode. Select `--conditions baseline` or `--conditions interference` to run one condition alone.

## Hidden sparsity experiments

Hidden sparsity is controlled separately from the sparse A/B/C input patterns. Set `--hidden-target` to a soft target for the mean activation across hidden neurons **within each pattern**, after Hopfield settling. For example:

```powershell
just run --hidden-target 0.1 --sparsity-weight 1
just sweep
```

The training objective adds `sparsity_weight * n_hidden / 2 * (mean(h) - hidden_target)^2` to reconstruction cross-entropy, where `h` is the code passed to the decoder after any k-winner gate. The target encourages a level of activity; it does not enforce an exact number of active neurons. Omitting the target, or setting its weight to zero, preserves the reconstruction objective. The penalty is applied during training; inference uses the learned weights, Hopfield dynamics, and optional k-winner gate.

`--sparsity` and `--hidden-target` are separate controls: the first retains a fixed number of positions, and the second encourages a mean activation. They can be combined, but the hard gate limits the achievable mean activity to at most `k / n_hidden` because all other positions are zero.

The default sweep compares no penalty and targets of 0.05, 0.1, 0.2, and 0.4, using seeds 0Ã¢â‚¬â€œ4. It tests both the feedforward control (0 recurrent sweeps) and the Hopfield model (3 sweeps), keeping hidden width, input patterns, initialization, and training order matched within each seed. Use `--hopfield-steps 3` to test only the Hopfield model. Both training phases use 100 epochs, as in the main experiment; the same epoch, hidden-width, pair-count, learning-rate, and probe-training options are available.

Raw results go to `figures/hidden_sparsity.csv`, and means plus sample standard deviations across seeds go to `figures/hidden_sparsity_summary.csv`. Use `--output` to choose another location. Each result includes AB recall after AB, AB and AC recall after AC, signed AB forgetting (AB before AC minus AB after AC), and measured hidden activity on both lists' final recall probes. Both mean sigmoid activation and the fraction of activations above 0.5 are recorded, so low mean activity can be distinguished from fewer strongly active neurons. The optional plot shows mean Ã‚Â± sample standard deviation across seeds.

Every configuration starts with a fresh network. Completed raw rows are flushed to disk as runs finish; the summary is written after the sweep completes. Changing `--output` changes the summary's location and stem as well.

### Sweep commands (PowerShell)

Run these commands from the repository root after setup. `just sweep` forwards the options to `src.sweep`.

Start with a quick check: two activity settings, one seed, and both the feedforward and Hopfield models make four short runs. Each phase uses only two epochs; this checks that the sweep runs, rather than measuring learning after full training.

```powershell
just sweep --targets none 0.1 --seeds 0 --hidden 8 --epochs-ab 2 --epochs-ac 2 --output figures/smoke.csv
```

For the full soft activity-target sweep, compare five settings across five seeds and two models: 50 runs, each with 100 AB epochs followed by 100 AC epochs. `none` is the control without an activity penalty.

```powershell
just sweep --targets none 0.05 0.1 0.2 0.4 --seeds 0 1 2 3 4 --hopfield-steps 0 3 --output figures/soft_sparsity.csv --plot figures/soft_sparsity.png
```

For a hard k-winner sweep, vary the fraction of hidden positions retained and disable the soft penalty with `--targets none`. The PowerShell loop runs one sweep per fraction, for 50 runs in total:

```powershell
foreach ($fraction in 0.05, 0.1, 0.2, 0.4, 1.0) {
    just sweep --targets none --sparsity $fraction --seeds 0 1 2 3 4 --hopfield-steps 0 3 --output "figures/hard_sparsity_$fraction.csv"
}
```

With the default 40 hidden neurons, these fractions retain 2, 4, 8, 16, and 40 positions respectively. Each fraction gets its own raw CSV and summary; the 1.0 fraction is the control retaining every position. `--targets` varies a soft mean-activity target, while `--sparsity` fixes the hard fraction retained.

To run only the Hopfield model and train on complete patterns without blank-slot probes, use:

```powershell
just sweep --hopfield-steps 3 --no-probes --output figures/no_probes.csv --plot figures/no_probes.png
```

This compares the five default activity settings across five seeds, for 25 runs. Recall is still tested with blank-slot probes.

Each sweep writes the requested raw CSV and a matching `_summary.csv`; for example, `figures/soft_sparsity.csv` produces `figures/soft_sparsity_summary.csv`. Adding `--plot` also saves a chart. To plot later without rerunning, use `just replot figures/soft_sparsity_summary.csv`, which saves `figures/soft_sparsity.png`. Reusing an output path replaces its previous files. Generated files in `figures/` are ignored by Git.

### Options and controls

| Option | Default | Meaning |
| --- | --- | --- |
| `--condition` | `interference` | Single-run protocol: `baseline` trains AB only; `interference` trains AB then AC. |
| `--conditions` | Unset | Named protocols for `src.sweep`, such as `baseline interference`; each saves a separate row. |
| `--pairs` | `8` | Number of associations per list. |
| `--hidden` | `40` | Number of hidden neurons; independent of activity sparsity. |
| `--sparsity` | `1.0` | Fraction of hidden positions retained by k-winners-take-all; between 0 and 1, with at least one retained position. |
| `--kwta-mode` | `recurrent` | Gate initially and after each complete sweep; `readout` selects the previous single gate after settling. |
| `--sparsities` | Unset | Multiple hard fractions for a named-condition sweep; mutually exclusive with `--sparsity`. |
| `--lr` | `0.2` | Learning rate for all trainable connections. |
| `--epochs-ab`, `--epochs-ac` | `100` each | Training epochs per phase. |
| `--hopfield-steps` | `3` for `src.abac`; `0 3` for `src.sweep` | Recurrent sweeps; zero is the feedforward control. The sweep accepts multiple values. |
| `--hidden-target` | Unset | Single-run mean-activity target, from 0 to 1. |
| `--targets` | `none 0.05 0.1 0.2 0.4` | Activity settings for `src.sweep`; `none` disables the penalty. |
| `--sparsity-weight` | `1.0` | Nonnegative weight on the activity penalty. |
| `--seed` / `--seeds` | `0` / `0 1 2 3 4` | One seed for `src.abac`, or several for `src.sweep`. |
| `--no-probes` | Off | Train on complete patterns only; recall still uses blank-slot probes. |
| `--every` | `10` | Print every Nth epoch, plus the first, in `src.abac`. |
| `--plot` | Unset | Optional output image path. |
| `--output` | `figures/hidden_sparsity.csv` | Raw CSV path for `src.sweep`. |

`just pure` changes training examples; use `--hopfield-steps 0` to disable recurrence. For a feedforward soft-activity control, run `just run --hopfield-steps 0 --hidden-target 0.1`. Increasing `--sparsity-weight` gives the activity target more influence relative to reconstruction.

For a hard k-winner experiment, run `just run --sparsity 0.1`. The sweep also accepts one fixed `--sparsity` value, for example `just sweep --sparsity 0.1 --hopfield-steps 3`. Its `--targets` grid varies the soft activity target while keeping the k-winner fraction fixed.

Use `just run --help` or `just sweep --help` for command-specific options.

### Reading the output

| Raw metric | Meaning |
| --- | --- |
| `ab_after_ab` | AB recall at the end of AB training. |
| `ab_after_ac` | AB recall retained at the end of AC training. |
| `ac_after_ac` | AC recall at the end of AC training. |
| `ab_forgetting` | `ab_after_ab - ab_after_ac`; larger positive values mean more forgetting. |
| `mean_hidden` | Mean hidden activation after the optional k-winner gate, over neurons and final recall probes from both lists. |
| `fraction_above_half` | Fraction of those activations strictly above 0.5. This is a diagnostic threshold, not a training constraint. |

Raw rows also record the seed and training settings. Summary columns end in `_mean` or `_sd`; `_sd` is sample standard deviation across seeds, not standard error or a confidence interval. With one seed, the reported deviation is zero. A target of 0.05 does not enforce exactly 5% active neurons, so use the measured activity columns when comparing representations.

New raw outputs also record `sparsity` and `k_active`, the requested hard fraction and resulting number of retained positions, and `kwta_mode`, the gate location. Summaries keep gate modes separate. Historical results below used the `readout` gate; their runners explicitly retain that mode.

### Initial 50-run results

The recorded sweep used 8 pairs, 40 hidden neurons, learning rate 0.2, 100 AB epochs followed by 100 AC epochs, probe training enabled, sparsity weight 1, seeds 0 through 4, and 0 or 3 recurrent sweeps. The hard fraction was 1.0, so every hidden position was retained. The following command reproduces those settings and creates a plot:

```powershell
just sweep --plot figures/hidden_sparsity.png
```

Every run reached 100% AB recall before AC training and 100% AC recall afterward. The Hopfield results below are means across five seeds:

| Requested activity target | Measured mean hidden activity | AB recall after AC |
| --- | --- | --- |
| No penalty | 0.343 | 0% |
| 0.05 | 0.128 | 0% |
| 0.10 | 0.150 | 0% |
| 0.20 | 0.209 | 2.5% |
| 0.40 | 0.388 | 0% |

The 2.5% mean represents one correctly retained AB pair in one seed out of five. Every feedforward setting retained 0% AB recall after AC. The penalty changed hidden activity, but this sweep did not show substantial protection against interference. These findings apply to this soft activity penalty and training regime; they do not establish what a hard k-active constraint would do.

[Raw runs](results/hidden_sparsity.csv) | [Summary statistics](results/hidden_sparsity_summary.csv)

![Initial hidden sparsity sweep](results/hidden_sparsity.png)

The recorded runs used a locally available Python 3.10.12 and NumPy 1.23.5 fallback. The recorded chart was rendered with R 4.3.1; the Python `--plot` command uses Matplotlib. Generated files in `figures/` are ignored by Git; the files in `results/` preserve this particular experiment.

### Hopfield hard and soft sparsity sweeps (November 25, 2026)

A later [Hopfield-only experiment](results/hopfield_sparsity_2026-11-25/README.md) compares five hard k-winner fractions and five soft activity settings across five seeds, for 50 runs. It includes raw results, summaries, plots, environment metadata, and a reproducible runner. All 20 model checks passed under Python 3.12.14 with NumPy 2.3.5 before this experiment.

### Very sparse readouts and longer settling (December 2, 2026)

The [higher-sparsity experiment](results/high_sparsity_2026-12-02/README.md) retains 1, 2, 3, 4, 8, or all 40 hidden positions and compares 0, 3, 6, and 10 recurrent sweeps across 10 matched seeds, for 240 networks. One retained position zeroes 97.5% of the readout. The results include initial AB learning, AB retention after AC, AC learning, seed variability, plots, and a reproducible runner. The hard gate remains after recurrent settling.

### Extreme readout sparsity (December 2, 2026)

The [wider-layer follow-up](results/extreme_sparsity_2026-12-02/README.md) trains 200 fresh networks with 80 or 200 hidden neurons, reaching 99.5% zeroed positions. The highest mean AB retention was 52.5% for the feedforward model retaining 8/200 positions; the matched three-sweep Hopfield model retained none. One-winner settings impaired acquisition. The results include original and follow-up plots, raw runs, validation, and a reproducible runner.

### Full 30-seed sparsity and recurrence grid (December 2, 2026)

The [full grid](results/full_sweep_2026-12-02/README.md) evaluates hidden widths 40, 80, and 200; winner counts 1, 2, 4, 6, 7, 8, 9, 10, 12, 16, 20, and 32; and 0, 1, 3, 5, or 10 recurrent sweeps across 30 seeds. It contains 5,400 networks over 180 settings. Its progress file distinguishes running from completed results, and the report includes learning/retention plots, raw runs, independent checks, and matched-seed recurrence comparisons.

### kWTA inside recurrence (December 6, 2026)

The [matched reruns](results/recurrent_kwta_2026-12-06/README.md) train all 240 and 200 networks again with kWTA at initialization and after every full sweep. Mean retention improved in 15 of 25 sparse recurrent settings. The strongest new recurrent setting retained 12.5% of AB with 4/40 winners and 10 sweeps, compared with 1.25% previously; both lists were fully acquired in every seed. The 8/200 three-sweep setting still retained 0%. The report includes AB acquisition, AB retention, AC acquisition, paired differences, figures, and reproducible runners. The original results remain in their existing folders.

## Functions and programmatic use

| Module | Main functions and classes |
| --- | --- |
| [src/patterns.py](src/patterns.py) | `Layout` defines input sections; `make_task()` creates paired lists; `Task.full()` and `Task.probe()` provide complete patterns and recall cues. |
| [src/autoencoder.py](src/autoencoder.py) | `Autoencoder.encode()` returns external drive, `hidden_state()` settles with the selected `kwta_mode`, `decode()` reconstructs from that code, `forward()` runs the complete model, `activity_penalty()` returns activity loss and its gradient, and `train_step()` updates all trainable connections. |
| [src/hopfield.py](src/hopfield.py) | `Hopfield.forward()` runs recurrent sweeps for a vector or batch; optional `k` gates initially and after every sweep. `return_cache=True` returns the neuron updates and gate masks. `backward()` uses that cache to return drive and constrained recurrent gradients. |
| [src/sparsity.py](src/sparsity.py) | `n_active()` converts the hard fraction to a retained count. `k_winners_take_all()` masks all other activations; `return_mask=True` also provides the mask for backpropagation. |
| [src/abac.py](src/abac.py) | `train_epoch()` trains one shuffled pass, `recall()` scores a list, and `run()` returns the trained model, task, and epoch history. `train_ab()` returns an AB checkpoint; `train_phase()` continues its training in place. `print_history()` and `plot_history()` display the epoch history. |
| [src/recall_evaluation.py](src/recall_evaluation.py) | `evaluate_ab_recall()` returns detailed AB probe records with response identities, ambiguity, distances, ranks, and exploratory B/C line geometry. Also importable from `src.abac`. |
| [src/checkpoint.py](src/checkpoint.py) | `TrainingCheckpoint.copy()` independently copies the network parameters and configuration, task patterns, training RNG, probe-training setting, and epoch history. |
| [src/sweep.py](src/sweep.py) | `sweep()` yields one result dictionary per setting and seed. `summarize()` computes grouped means and sample standard deviations. |
| [src/conditions.py](src/conditions.py) | `sweep_conditions()` compares named protocols with matched seeds and the same AB recall probes. `summarize_conditions()` groups by condition and training configuration. |
| [src/sweep_plot.py](src/sweep_plot.py) | `plot_summary()` saves the four-panel comparison from a sweep summary. |
| [src/replot.py](src/replot.py) | `read_summary()` loads a saved summary CSV so either plot can be redrawn. |

For example, inspect a trained network's hidden state and recall:

```python
from src.abac import recall, run

net, task, history = run(
    n_pairs=8, n_hidden=40, hopfield_steps=3,
    hidden_target=0.1, sparsity_weight=1.0, seed=0,
)

probes = task.probe("AB")                  # Shape: (8, 50).
drive = net.encode(probes)                  # Shape: (8, 40); before sigmoid.
hidden = net.hidden_state(probes)          # Settled, optionally gated code, shape (8, 40).
output = net.decode(hidden)                 # Same computation as net.forward(probes).
print("AB retained:", recall(net, task, "AB"))
print("AC learned:", recall(net, task, "AC"))
print("Mean hidden activity:", hidden.mean())
```

`history` contains `(phase, AB_recall, AC_recall)` for every epoch. `train_step()` accepts one input/target pair; forward evaluation also accepts batches. The main weights are `net.W`, `net.W_out`, and `net.hopfield.W_R`, with biases in `net.b` and `net.b_out`. Direct edits to `W_R` must preserve symmetry and a zero diagonal for the Hopfield energy argument to apply.

To vary retrieval inhibition on the same learned weights, pass `retrieval_k` to `recall()`, `net.hidden_state()`, or `net.forward()`. It must be an integer from 1 through the hidden width. Omitting it, or passing `None`, keeps the existing behavior using `net.k`. The override uses the network's configured gate location: `readout` gates after dense settling; `recurrent` gates initially and after each complete sweep. Evaluation leaves weights, configuration, task data, training RNG, and history unchanged, including when evaluation raises an error. Training always uses the stored `net.k`.

Train AB once per seed and training setting, then copy that checkpoint before each later condition:

```python
from src.abac import recall, train_ab, train_phase

checkpoint = train_ab(n_hidden=40, sparsity=0.2, epochs_ab=100, seed=0,
                      kwta_mode="recurrent")
baseline = checkpoint.copy()
interference = checkpoint.copy()
train_phase(interference, "AC", 100)

# Every retrieval count tests the same frozen endpoint within its condition.
for name, branch in (("baseline", baseline), ("interference", interference)):
    for retrieval_k in (2, 4, 8, 40):
        score = recall(branch.net, branch.task, "AB", retrieval_k=retrieval_k)
        print(name, retrieval_k, score)
```

The source AB checkpoint remains available for further independent copies. Copies retain the exact training RNG state at the AB endpoint, so subsequent training continues with the same shuffle sequence as an uninterrupted run. `train_phase()` appends recall measured with the stored training `k` to that branch's history; separate retrieval evaluations return scores without changing the history. Existing commands, result columns, and `run()` return values are unchanged.

For detailed AB evaluation, call `evaluate_ab_recall()` on the same frozen endpoint. Its required `ac_epochs` argument must count AC epochs **actually completed** at that endpoint, including zero for an AB-only branch. A unique nearest response is labeled `correct_target` (B_i), `learned_same_cue_competitor_intrusion` (C_i after AC training), `untrained_c_response` (C_i without AC training), `other_b` (B_j), or `other_c` (C_j), with j different from i. All B and C candidates remain in both conditions.

```python
import json
from pathlib import Path
from src.abac import evaluate_ab_recall

# Use the baseline and interference checkpoints constructed above.
for name, branch in (("baseline", baseline), ("interference", interference)):
    actual_ac_epochs = sum(phase == "AC" for phase, _, _ in branch.history)
    records = evaluate_ab_recall(branch.net, branch.task, ac_epochs=actual_ac_epochs,
                                 retrieval_k=4)
    destination = Path("results") / f"{name}_probe_evaluation.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
```

Each record saves the reconstructed associate vector and squared distances keyed by zero-based candidate labels (`B_0`, ..., `C_0`, ...). `nearest_candidates` lists every candidate within absolute squared-distance tolerance `tie_atol` (default 1e-12, no relative tolerance) of the minimum. Multiple nearest identities receive category `ambiguous`; `ambiguity_reasons` distinguishes distinct vectors with tied distances from exact duplicate candidates, or reports both. Duplicates among losing candidates do not make a unique response ambiguous. `target_rank` is one-based and gives the best rank among target-distance ties; `target_rank_max` gives the last rank in that tie. `target_vs_c_margin = d(C_i) - d(B_i)`, so a positive margin favors B_i.

`bc_projection` saves the coefficient t on the infinite line B_i + t(C_i - B_i), with B_i at 0 and C_i at 1, without clipping to that segment. `bc_line_residual` saves the Euclidean distance from the line. Both are `null` in JSON when B_i and C_i are identical and no unique line exists. These are exploratory measurements: an unrelated output, including another B item, can project between 0 and 1. No blend category is assigned.

`recall()` retains its scalar API and first-candidate `argmin` behavior, including ties and duplicate candidates. The detailed records save `legacy_selected_candidate` and `legacy_correct` separately; averaging `legacy_correct` exactly reproduces `recall(net, task, "AB", retrieval_k=...)`, even when the detailed category is ambiguous.

## Checks

```powershell
uv run python -m unittest discover -s tests -v
```

The automated checks cover numerical gradients through encoder, decoder, recurrence, every internal k-winner gate, and the activity penalty; energy descent during dense asynchronous updates; finite activations for extreme inputs; vector/batch agreement; equivalence to the dense and k-winner feedforward models with recurrence disabled; retained-position counts and sparsity validation; reduced activity under a low target; matched zero-penalty controls; summary statistics; and CSV output from small command-line sweeps. Condition checks verify that Baseline never trains AC, Interference begins AC with the identical trained AB weights, both use the original AB cues, named recall scores reproduce the earlier wide-format endpoints, and summaries keep conditions and sparsity settings separate. All 34 current checks passed for the December 6 reruns; their environment and Python 3.10 test-syntax adaptation are recorded in the [experiment report](results/recurrent_kwta_2026-12-06/README.md).

Additional checks compare default and overridden retrieval against explicit gate equations in both modes, including zero sweeps and dense retrieval. They evaluate several winner counts on read-only weights without retraining, verify unchanged state and default recall after successful or failed evaluation, check independent copies of every checkpoint component, reproduce uninterrupted training from the copied RNG state, and confirm that the condition sweep trains AB only once per setting and seed.

Constructed recall examples cover every AB response category, trained versus untrained C_i labels with identical candidates, tied winners, duplicate winners within and across lists, tied target ranks, signed margins, undefined geometry for identical templates, unclipped projections, and an unrelated other-B output projecting halfway between B_i and C_i. Frozen-network checks verify JSON serialization, retrieval overrides, agreement with historical scalar recall, and unchanged checkpoint state.


### Matched baseline, interference, and perturbation protocols

Named condition sweeps learn AB-context1 once per training setting and seed,
then deep-copy the complete checkpoint for every condition. Baseline stops there;
interference continues AC-context2 with the same A cues; perturbation adds weight
noise without any AC training. Every endpoint is tested with A + context1.

The initial perturbation default is `--damage-scope all`: encoder (`W`), recurrent
(`W_R`), and decoder (`W_out`), with both biases unchanged. Select `encoder`,
`recurrent`, or `decoder` to damage only that matrix. The default magnitude is 0.1.
For each selected matrix, Gaussian noise has standard deviation
`damage_magnitude * sqrt(mean(pre_damage_weights ** 2))`. RMS includes all matrix
entries, including recurrent diagonal zeros. Recurrent noise uses independent
upper-triangle edges mirrored to preserve symmetry and a zero diagonal. The
magnitude specifies noise standard deviation, rather than exact realized RMS;
a matrix with zero pre-damage RMS receives zero noise.

Damage uses a separate NumPy SeedSequence keyed by damage seed, checkpoint seed,
and damage replicate, with independent streams for the three matrices. Damage is
sampled once per checkpoint and replicate, before all retrieval tests. Changing
retrieval order or condition order cannot redraw damage or alter other branches.
Zero magnitude leaves weights bitwise unchanged. Retrieval uses frozen weights
and never changes the training winner count.

```powershell
uv run python -m src.sweep --conditions baseline interference perturbation --targets none --seeds 0 1 2 --sparsities 0.1 0.4 1 --damage-scope all --damage-magnitude 0.1 --damage-seed 42 --damage-replicates 3 --retrieval-ks 1 4 40 --output results/protocols.csv
```

Raw CSV rows save training seed, damage seed, scope, magnitude, replicate,
retrieval_k, actual AC epochs, and `c_learned`. Baseline and interference have
scope `none`, magnitude zero, and blank damage seed/replicate. Summaries separate
scope, magnitude, retrieval_k, and whether C was learned; `n_seeds` counts unique
training seeds and `n_observations` includes damage replicates. Summary SD is over
all observations, so damage replicates are not independent training seeds.
The existing default condition sweep still compares baseline and interference;
include `perturbation` explicitly to add the damage control. The single-run
`src.abac` API also accepts the damage options; its history contains training
epochs only, so use endpoint evaluation for post-damage recall.


### Weight weakening plus retrieval noise (`decay_noise`)

This condition learns AB-context1, copies that checkpoint, multiplies selected
weight matrices by `weight_scale`, then evaluates A + context1 with hidden
preactivation noise. It never learns AC. This is **weight weakening plus retrieval
noise**, with no elapsed-time interpretation or time parameter.

Use the existing `--damage-scope encoder|recurrent|decoder|all` choices to select
which matrices to weaken (default `all`). Both biases stay unchanged, recorded as
`biases_scaled=False`. Scales must be between 0 and 1; uniform scaling preserves
recurrent symmetry and a zero diagonal. Noise affects hidden preactivations
regardless of the selected weight scope, including when only the decoder weakens.

Noise is independent, zero-mean additive Gaussian noise in **absolute hidden
preactivation units** (the dimensionless input to the sigmoid, or logit units).
`noise_sd` is its standard deviation, not a fraction of weight RMS or hidden
activation. Initialization uses `sigmoid(encoder_drive + noise[probe, 0, neuron])`.
Each asynchronous update uses `sigmoid(encoder_drive + recurrent_field +
noise[probe, sweep+1, neuron])`, using the current asynchronously updated state.
Initialization noise is not kept in the encoder drive on subsequent sweeps.
Zero-sweep networks receive initialization noise only. Both recurrent and readout
kWTA modes support this evaluation noise.

Noise is pre-generated with shape `[probe, sweeps+1, neuron]` using a separate RNG
keyed by noise seed, checkpoint seed, and noise replicate. The fixed array is
reused for every `retrieval_k` and weight scale. SD settings scale the same underlying
standard-normal samples. No noise is sampled inside settling or training.
The no-noise training path and backward/gradient calculations remain deterministic;
requesting a training cache together with retrieval noise is rejected.

The default grid is `--weight-scales 1 0.9 --noise-sds 0 0.1`, yielding the unchanged
control, weakening-only, noise-only, and combined settings from the same AB endpoint.
Scale 1 with SD 0 reproduces baseline exactly, including reconstructed outputs.

```powershell
uv run python -m src.sweep --conditions baseline decay_noise --targets none --seeds 0 1 2 --sparsities 0.1 0.4 1 --damage-scope all --weight-scales 1 0.9 --noise-sds 0 0.1 --noise-seed 42 --noise-replicates 3 --retrieval-ks 1 4 40 --output results/weakening_noise.csv
```

Raw CSV rows record `weight_scope`, `weight_scale`, `biases_scaled`, `noise_sd`,
`noise_units`, `noise_seed`, `noise_replicate`, training seed, and `c_learned`.
Summaries keep weakening factors and noise SDs separate; replicate observations
are counted separately from unique training seeds. Plot one weakening/noise setting
and retrieval_k at a time. `src.abac --condition decay_noise` runs one combined
setting using `--weight-scale` and `--noise-sd`. Its `run()` API returns the weakened
network and deterministic AB training history; callers supply a fixed array from
`make_retrieval_noise()` explicitly to `forward()`, `recall()`, or
`evaluate_ab_recall()` for noisy evaluation. No persistent noise setting is stored
on the network, so later training cannot inherit evaluation noise.

### Paired retrieval experiment

Run `just retrieval-smoke` to check the exported arithmetic in a temporary
directory. To keep a tiny run, choose a fresh output path.

```sh
just retrieval --output results/retrieval-demo --training-sparsity 0.25 0.5 --retrieval-ks 1 2 4 --n-hidden 4 --n-pairs 3 --epochs-ab 2 --epochs-ac 1 --seeds 2 7 --damage-replicates 2 --noise-replicates 3
```

Each training fraction and seed gets one AB fit. The seed initializes task
generation, model parameters and training shuffles. All four conditions run
by default. Use `--conditions baseline interference` to select a subset.
Retrieval counts share the same weights and noise within a sample.
Dropout is disabled in this model. See `just retrieval --help` for controls.

- `probes.jsonl` contains reconstructed associates, squared candidate distances,
  categories, ranks, margins and B–C line diagnostics.
- `samples.csv` scores each endpoint and retrieval count. Accuracy requires
  a unique correct target. Ambiguity counts as error. Legacy accuracy uses
  the first nearest candidate.
- `networks.csv` averages repeated perturbations or noise draws per seed.
  `summary.csv` gives equally weighted seed means and sample SDs (blank for
  one seed). Each training fraction, retrieval count and damage setting stays separate.
- `run.json` records arguments, timing, versions, Git revision when available
  and source hashes. Checkpoint IDs in the data fingerprint serialized states,
  so identical states can share an ID. No weight files are saved.
