# Operator network

The second network found 75 of 92 deliberately copied operator mistakes. It added zero flags on three datasets with real labels. Keep it optional. The [paired results](checkpoints/operator/paired.json) distinguish a run the model checked from a cell it could never flag.

Try the demonstration with both models from the repository root.

```powershell
python -m miscell serve --model checkpoints/clean-101/model.json --operator-model checkpoints/operator/model.json
```

Open http://127.0.0.1:8765/ and upload [OneError.xlsx](examples/OneError.xlsx), then [RepeatedError.xlsx](examples/RepeatedError.xlsx). The operator section shows zero eligible runs in the first and one run of seven cells in the second. The highlighted copy preserves every formula.

## The question

The base detector misses whole columns that repeat the same wrong operator, because every
copy looks like its neighbours. The operator network predicts which of `+ - * /` fits a
copied formula from its context, with the operator itself hidden. If a uniform run of
three or more copies confidently prefers another operator, the run is flagged.
[RESEARCH.md](RESEARCH.md) explains why.

## Data and split

`collect` ran on the machine with the corpus. Its `data.npz` (sha256
`079eaa67e6612f15a6b5066cace6a1b6976f6496ccc740da3b770cb328285ae8`) and `collect.json`
were copied to the training machine. They hold numeric features only.

- The 10,544 layouts split into 8,398 train, 1,058 validation and 1,088 test. Only 2,837 training layouts supplied eligible simple arithmetic formulas. These counts describe the operator model alone.
- Sampled formula rows: 62,125 train, 8,827 validation, 8,959 test.
- Uniform copied runs: 30,894 train, 4,394 validation, 5,177 test.
- 2,048 generated books gave 15,368 extra training rows. Enron and overlapping external
  layouts stay out of training.
- All 566 masking checks gave identical inputs with the operator hidden.
- The feature hash in `collect.json` is
  `a1b9db43dbd0cbfe8573ac66f7d359455e37a63941265879771b9058fcd67be7`. That is
  `miscell/operator_features.py` at `63edf83` with Windows (CRLF) line endings, which is
  what the collecting checkout held. The training checkout used those same bytes.

## Recipe search (validation only)

Eight recipes (rate 0.05 or 0.1, cap 32 or 128, with or without generated rows), three
seeds each (17, 41, 721), up to 16 epochs. Each was scored by its worst seed's
layout-averaged share of validation runs whose stored operator wins, at a cutoff that
keeps flagged stored runs within 1% and workbooks with any flag within 5%.

Chosen: rate 0.05, cap 32, generated rows on, 11 epochs, seed 17. It scored 0.292. The
other seven scored 0.232 to 0.284.

## Training in LibreOffice Calc

The original training machine used headless LibreOffice Calc 24.2 with the shared template,
`miscell/assets/operator.xlsx`. The template's own formulas did every forward, gradient
and update step. NumPy replayed every update and would have stopped on any difference
above 1e-6.

- 17,248 updates of batch 32 over 11 epochs, 50,171 examples, 19.8 minutes.
- Largest differences between Calc and NumPy: 2.8e-15 (hidden weights), 7.3e-15
  (output weights), 9.4e-16 (loss), 1.6e-15 (live probabilities).
- The packaged [results](checkpoints/operator/results.json) record `"engine": "LibreOffice Calc"`.

## Freeze note (run v2)

The model below is frozen. It was chosen and its cutoff set on validation only. No test
layout, stress case, labeled book or example was scored before this note was committed.

- `model.json` sha256 `47bf0933fc4a007e8efffc6a28a481290ea33f4a429db28578fafa1f80e5fcf0`
- original Calc export before metadata cleanup, sha256
  `3848dae52641c12d12a6f9b173f5742525f50b5582f0747488531a7421797d05`
- `frozen.json` sha256 `254964776f62c7a99eea3d79dcf303b3943b49de26f39a0e6ef620b455827ea1`
- engine LibreOffice Calc; seed 17, rate 0.05, cap 32, synthetic rows on, 11 epochs
- data sha256 `079eaa67e6612f15a6b5066cace6a1b6976f6496ccc740da3b770cb328285ae8`;
  feature hash `a1b9db43dbd0cbfe8573ac66f7d359455e37a63941265879771b9058fcd67be7`
- **cutoff 0.93**, recalibrated on validation with the Calc weights
- validation at that cutoff (293 layouts, 4,394 uniform runs): 39 stored runs flagged
  (0.89%), 14 layouts with any flag (4.8%), 31.3% of 13,182 swapped runs restored to
  their stored operator, 0.292 layout-averaged. Masked-operator accuracy on all
  validation runs was 0.830. These agree with stored operators, which are weak labels.

The packaged [Calc workbook](checkpoints/operator/Miscell.xlsx) omits author and file location metadata and has its own hash in the results. The freeze was committed at `a705621` before scoring the test split.

## Desktop Excel reproduction

Using the archived rows, seed, order, learning rate and cutoff, Windows Excel trained all 4,260 parameters again from the initial weights. The 128 inputs feed 32 tanh units and four softmax outputs. Excel performed 17,248 updates in 216.8 seconds. NumPy replayed the same training steps. The largest absolute difference between the Excel and Calc weights was 7.11e-15. At the frozen cutoff, all 4,394 validation and 5,177 test decisions matched. The replay tolerance was 1e-9 and the largest probability difference was 5.22e-15.

Open the [Excel export](checkpoints/operator/excel/Miscell.xlsx) to inspect the formulas. The [Excel weights](checkpoints/operator/excel/model.json) and [comparison](checkpoints/operator/excel/replay.json) sit separately from the original Calc checkpoint. The paired audit used the original frozen weights throughout.

## Results on test layouts (weak labels)

273 test layouts with uniform runs, 5,177 runs, at the frozen cutoff 0.93.

| Measure | Validation | Test |
|---|---|---|
| Stored runs flagged | 39 of 4,394 (0.89%) | 129 of 5,177 (2.5%) |
| Layouts with any flag | 14 of 293 (4.8%) | 19 of 273 (7.0%) |
| Swapped runs restored to the stored operator | 31.3% | 31.7% (4,920 of 15,531) |
| Same, averaged by layout | 0.292 | 0.330 |
| Masked-operator agreement, all runs | 0.830 | 0.647 |

- The swap figure held up. The flag rates did not: both are above the limits set on
  validation.
- 97 of the 129 flagged test runs store `-`, out of 2,156 `-` runs. Stored `+`, `*` and
  `/` runs were flagged 10, 14 and 8 times.
- A flagged stored run is a disagreement with what the workbook author wrote. Some may be
  real errors and most are probably not. Nobody has checked them by hand.

## Stress cases

328 generated books from `block_faults.generate(27461)`, each with a clean copy, one
isolated fault and the same fault copied down a run.

| Case | Base alone | Operator alone | Either |
|---|---|---|---|
| Clean books, any flag on the target | 0 | 0 of 145 eligible | 0 |
| One isolated fault, target found | 324 of 328 | 0 | 324 |
| Same fault copied down, target found | 41 of 328 | 76 of 143 eligible | 117 |
| Copied wrong operator (`repeated_operator_target`) | 0 of 92 | **75 of 77 eligible** | 75 |

- For the 75 copied operator faults it found, its proposed formula restored the
  original operator every time.
- It found 1 of 23 copied omissions and none of the copied range, constant,
  cross-sheet, anchor or reference faults. It was not built for those.
- Isolated faults never form a uniform run, so the operator network does not look at
  them. The base detector already finds them.

The operator model raised zero flags anywhere in the 328 clean copies. The target was in an eligible run in 145 of them. Of the 92 injected operator errors, 15 fell outside its scope, two were missed and 75 were caught.

## Examples

Audited with `checkpoints/clean-101` plus `--operator-model checkpoints/operator/model.json`:

- **OneError.xlsx:** the operator network flags nothing. The base detector still flags
  H4 and G8 as before.
- **RepeatedError.xlsx:** the operator network flags H2 through H8 at 0.9995 and
  proposes `=F2-G2` through `=F8-G8`, which is the intended formula. The base detector
  flags only G8.
- **Campus.xlsx:** no operator flags.

## What happened on real errors

The [paired evaluation](tools/evaluate_operator_pair.py) verified the model, workbook, feature source, split and training provenance. It reproduced the archived baseline and scored the union of both networks' flags at their existing cutoffs. The original and combined scores were identical.

| Corpus | Labeled cells | Base hits | In a supported operator run | Operator flags |
|---|---:|---:|---:|---:|
| Zhang, 14 workbooks | 1,028 | 842 | 0 | 0 |
| Enron Errors, 29 workbooks | 724 | 29 | 7 | 0 |
| Info1, 80 student submissions | 4,992 | 5 | 0 | 0 |

Zhang had 341 unmatched flags on annotated sheets, giving 71.2% precision and 81.9% recall. This benchmark has informed earlier development. The two independent sources have partial labels. Miscell found at least one affected cell in 15 of 35 Enron incidents and 2 of 127 Info1 blocks. Their precision is unknown. Repeated errors can produce hundreds of labels within one incident.

The second network checked 240, 117 and 38 uniform runs respectively. Just seven labeled cells appeared in those runs. All seven disagreed with the predicted operation below the cutoff. A lower cutoff could draw attention to those cells. Each documented correction changed references while retaining the original operator.

The [repair analysis](checkpoints/operator/edits.json) aligned 638 Enron cells and 1,718 Info1 cells with a corrected version. No single operator substitution in a supported two-reference formula matched a corrected relative template. This check uses aligned cells only. It measures whether this model can express the recorded edit. A different expression might also work. The labels and corrections were used only after freezing.

## A different question for the next model

Can we infer which column a formula should read? An [offline experiment](tools/masked_reference.py) hides the first moving same-row reference throughout a vertical run of at least three copies. It ranks nearby columns using a linear model trained in NumPy. This study leaves the app and both neural networks unchanged.

A candidate must lie within eight columns, hold a number or formula in three sampled rows and remain unused by the visible operands. The original column and at least one rival must qualify. This left 5,546 of 25,796 supported validation runs. A cap of 16 examples per layout yielded 15,542 training examples across 2,629 layouts and 2,194 validation examples across 363 layouts. Each training layout contributes equal weight.

Averaging by layout, distance and direction alone recovered the stored column 60.12% of the time. Adding context such as headings, cell types and other operands reached 62.15%. The paired gain was 2.03 percentage points with a 95% bootstrap interval of 0.32 to 3.73 points over 2,000 resamples of whole layouts. Pooled agreement was 57.61%. The [report](checkpoints/operator/masked-reference.json) contains both denominators. The stored column can itself be wrong. This measures reconstruction under restricted conditions. Only training and validation layouts were read.

Before using this in an audit, group near-duplicate templates into families and check the effect on new families. Then measure how often the system flags correct formulas and finds independently documented reference mistakes. A new external test is needed for any approach developed after this diagnosis.

## Reproduce

Offline checks need the repository and test dependencies.

```powershell
python -m pytest -q tests/test_operator_replay.py tests/test_repair_scope.py tests/test_masked_reference.py tests/test_evaluate_operator_pair.py tests/test_web.py
python -m miscell audit examples/RepeatedError.xlsx --model checkpoints/clean-101/model.json --operator-model checkpoints/operator/model.json --out outputs/operator/example
```

The following commands need the [local corpus caches](RESEARCH.md#reproduction). Use fresh destinations. The Excel replay needs the exact original collected rows. It verifies the archived source hash with either Windows or Unix line endings. Fresh experiments should collect, select and train with the same source file bytes.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:MISCELL_SPREADSHEET = "excel"
python -m tools.replay_operator_excel --source outputs/operator/v2 --out outputs/operator/excel-check
python -m tools.evaluate_operator_pair --out outputs/operator/pair-check.json
python -m tools.repair_scope --out outputs/operator/edits-check.json
python -m tools.masked_reference --out outputs/operator/column-check.json
```

For a fresh run use the following sequence. Excel is the default. The optional Calc controller needs LibreOffice and its Python bridge. Both controllers open a private copy of the trusted training template. User and corpus workbooks are read statically.

```powershell
$run = "outputs/operator/new"
python -m miscell.operator_study collect --out $run --workers 8
python -m miscell.operator_study select --out $run --workers 4
$env:MISCELL_SPREADSHEET = "calc"
python -m miscell.operator_study train --out $run
# Record the frozen model hash and cutoff before evaluation.
python -m miscell.operator_study evaluate --out $run --workers 4
python -m miscell.operator_study package --out $run --dest outputs/operator/new-package
```
