# Operator network

Status: **trained, frozen and evaluated on real data (run v2). The labeled-book check
(Zhang test books, Enron Errors, Info1) has not been run yet.** It needs data that only
the corpus machine has. See "Still to do".

In short: on generated stress books, the operator network finds 75 of 77 columns where
the same wrong operator was copied down, which the base detector misses entirely, and it
raised no flag on 145 clean books. On real test workbooks it flags more stored runs than
the validation target allowed (2.5% against 1%), so the cutoff did not carry over
cleanly. Stored operators are weak labels, so none of the real-data figures below
measure error-detection accuracy.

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

- 10,544 workbook layouts: 8,398 train, 1,058 validation, 1,088 test.
- Sampled formula rows: 62,125 train, 8,827 validation, 8,959 test.
- Uniform copied runs: 30,894 train, 4,394 validation, 5,177 test.
- 2,048 generated books gave 15,368 extra training rows. Enron and overlapping external
  layouts stay out of training.
- All 566 masking checks gave identical inputs with the operator hidden.
- The feature hash in `collect.json` is
  `a1b9db43dbd0cbfe8573ac66f7d359455e37a63941265879771b9058fcd67be7`. That is
  `cellf/operator_features.py` at `63edf83` with Windows (CRLF) line endings, which is
  what the collecting checkout held. The training checkout used those same bytes.

## Recipe search (validation only)

Eight recipes (rate 0.05 or 0.1, cap 32 or 128, with or without generated rows), three
seeds each (17, 41, 721), up to 16 epochs. Each was scored by its worst seed's
layout-averaged share of validation runs whose stored operator wins, at a cutoff that
keeps flagged stored runs within 1% and workbooks with any flag within 5%.

Chosen: rate 0.05, cap 32, generated rows on, 11 epochs, seed 17. It scored 0.292. The
other seven scored 0.232 to 0.284.

## Training in LibreOffice Calc

Desktop Excel was not available, so headless LibreOffice Calc ran the same template,
`cellf/assets/operator.xlsx`. The template's own formulas did every forward, gradient
and update step. NumPy replayed every update and would have stopped on any difference
above 1e-6.

- 17,248 updates of batch 32 over 11 epochs, 50,171 examples, 19.8 minutes.
- Largest differences between Calc and NumPy: 2.8e-15 (hidden weights), 7.3e-15
  (output weights), 9.4e-16 (loss), 1.6e-15 (live probabilities).
- The packaged `results.json` records `"engine": "LibreOffice Calc"`.

## Freeze note (run v2)

The model below is frozen. It was chosen and its cutoff set on validation only. No test
layout, stress case, labeled book or example was scored before this note was committed.

- `model.json` sha256 `47bf0933fc4a007e8efffc6a28a481290ea33f4a429db28578fafa1f80e5fcf0`
- trained workbook `Cellf.xlsx` sha256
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

## Examples

Audited with `checkpoints/clean-101` plus `--operator-model checkpoints/operator/model.json`:

- **OneError.xlsx:** the operator network flags nothing. The base detector still flags
  H4 and G8 as before.
- **RepeatedError.xlsx:** the operator network flags H2 through H8 at 0.9995 and
  proposes `=F2-G2` through `=F8-G8`, which is the intended formula. The base detector
  flags only G8.
- **Campus.xlsx:** no operator flags.

## Negative results

- The cutoff chosen on validation flagged 2.5 times as many stored test runs as it
  allowed for validation, and 7.0% of test workbooks instead of at most 5%.
- Agreement with stored operators fell from 0.830 on validation to 0.647 on test.
  Test layouts may differ more from training than validation layouts do.
- The network adds nothing for copied faults other than a wrong arithmetic operator.

## Assumptions

- **Calc stood in for Excel.** The plan was desktop Excel. This run used
  LibreOffice Calc 24.2 with the same template. NumPy parity is what makes either one
  trustworthy, and it held to 7e-15. Report this checkpoint as trained in LibreOffice
  Calc.
- **Features were computed on two platforms.** Training and validation rows come from
  the Windows collection unchanged. Stress cases and examples were featurized on Linux.
  Regenerating the generated training rows on Linux gave identical labels and inputs
  that differed by at most 1.5e-16 in 5 of 128 columns, which is floating-point noise.
- The feature hash check compares file bytes. On a checkout with LF line endings the
  hash is `d3fe571a…`, not `a1b9db43…`. Re-running `collect` or `train` from such a
  checkout needs a fresh collection.

## Still to do

**Labeled books.** It needs files that exist only on the corpus
machine:

- `outputs/research/`: `zhang-pinned.zip`, `xlsx.mjs` and `locked-split.json` if
  present
- `outputs/external/`: `labels.jsonl`, `incidents.jsonl`, `leakage.json` and the
  archives under `downloads/` (`enron-errors.zip`, `Error_ENRON.zip`, `Info1.zip`)
- `outputs/robust/final/provenance.json`
- `outputs/robust/clean-start/provenance.json`

On that machine, after pulling this branch, it is one plain Python command with no
Excel:

```powershell
python -m tools.evaluate_operator_pair --out outputs/operator/pair.json
```

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
# On the corpus machine (needs no spreadsheet):
python -m cellf.operator_study collect --out outputs/operator/v2 --workers 8
# Anywhere with data.npz, collect.json and the same feature file bytes:
python -m cellf.operator_study select --out outputs/operator/v2 --workers 4
$env:CELLF_SPREADSHEET = "calc"   # leave unset for desktop Excel
python -m cellf.operator_study train --out outputs/operator/v2
# Commit the freeze note here.
python -m cellf.operator_study evaluate --out outputs/operator/v2 --workers 4
python -m cellf.operator_study package --out outputs/operator/v2 --dest checkpoints/operator
python -m cellf audit examples/RepeatedError.xlsx --model checkpoints/clean-101/model.json --operator-model checkpoints/operator/model.json --out RepeatedError-audited.xlsx
```

Checks after packaging: `python -m ruff check cellf tools tests` was clean and
`python -m pytest -q` gave 324 passed and 19 skipped on Linux. The skips are desktop
Excel and browser tests.

## What changed on this branch

- `CELLF_SPREADSHEET=calc` runs the training loop in headless LibreOffice Calc
  ([cellf/assets/train_calc.py](cellf/assets/train_calc.py)). Desktop Excel stays the
  default. Calc opens only a private copy of the template, with macros off.
- `training.json` and `results.json` name the spreadsheet that trained the model.
- A Calc parity test runs where LibreOffice and its Python bridge are installed. A test
  checks that Excel stays the default.
- `checkpoints/operator/` holds the frozen model, its trained workbook and results.
- The default model and app behaviour are unchanged. The operator network runs only with
  `--operator-model`.

## Requests

- `pyproject.toml` packages `assets/*.ps1` but not
  `assets/*.py`. Add `assets/*.py` to package data if the Calc controller should work
  from an installed copy rather than a checkout.
