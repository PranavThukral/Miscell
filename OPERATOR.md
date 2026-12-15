# Operator network

Status: **trained and frozen on real data; evaluation not yet run.** No test,
stress or labeled-book number has been looked at.

## Run v2 progress

- **Collection.** `collect` ran on the machine with the corpus. Its `data.npz`
  (sha256 `079eaa67e6612f15a6b5066cace6a1b6976f6496ccc740da3b770cb328285ae8`) and
  `collect.json` were copied here. 10,544 layouts (8,398 train, 1,058 validation,
  1,088 test). All 566 masking checks gave identical inputs.
- **Feature code.** `collect.json` records feature hash
  `a1b9db43dbd0cbfe8573ac66f7d359455e37a63941265879771b9058fcd67be7`. That is
  `cellf/operator_features.py` at `63edf83` with Windows (CRLF) line endings, the bytes
  of the collecting checkout. The training checkout uses those same bytes locally.
- **Selection** (validation only). Chosen: rate 0.05, cap 32, synthetic rows on,
  11 epochs, seed 17. Its worst-seed layout-averaged share of validation runs whose
  stored operator wins was 0.292 at the calibrated cutoff. The other seven recipes
  scored 0.232 to 0.284. These are weak-label figures, not error-detection accuracy.
- **Training.** LibreOffice Calc trained the chosen recipe: 17,248 updates of batch 32
  over 11 epochs, 50,171 examples, in 19.8 minutes. NumPy replayed every update. The
  largest differences were 2.8e-15 (hidden weights), 7.3e-15 (output weights), 9.4e-16
  (loss) and 1.6e-15 (probabilities).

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

## The question

The base detector misses whole columns that repeat the same wrong operator, because every
copy looks like its neighbours. The operator network predicts which of `+ - * /` fits a
copied formula from its context, with the operator itself hidden. If a uniform run of
three or more copies confidently prefers another operator, the run is flagged.
[RESEARCH.md](RESEARCH.md) explains why.

## What changed on this branch

- **A second spreadsheet for training.** Desktop Excel is still the default.
  `CELLF_SPREADSHEET=calc` runs the same batch loop in headless LibreOffice Calc instead
  ([cellf/assets/train_calc.py](cellf/assets/train_calc.py)). It opens only a private copy
  of `cellf/assets/operator.xlsx`, with macros off, and sends numeric blocks. The
  template's own formulas still do every forward, gradient and update step. NumPy still
  replays every update and stops on any difference above 1e-6.
- **The training log names the spreadsheet.** `training.json` and the packaged
  `results.json` now say `"engine": "Excel"` or `"engine": "LibreOffice Calc"`.
- **Tests.** A Calc parity test runs wherever LibreOffice and its Python bridge are
  installed. A test checks that Excel stays the default.

## What was checked

- On a 3-epoch run of 160 random rows, Calc and NumPy agreed within 5e-15 on weights,
  losses and live probabilities. Calc ran about 15 updates per second.
- `python -m ruff check cellf tools tests` was clean. `python -m pytest -q` gave
  321 passed and 20 skipped on Linux. The skips are desktop Excel, browser and
  checkpoint tests.
- **Pipeline dry run.** `select`, `train` (in Calc), `evaluate` and `package` ran end to
  end on a stand-in collection built from generated books. That stand-in had 768
  training, 256 validation and 256 test books from seeds 70001–70005, which overlap
  neither the optional training seeds nor the stress seed. All 404 masking checks gave
  identical inputs. The checkpoint record test passed on the stand-in package. The
  stand-in model, its numbers and its checkpoint were thrown away. Generated books are
  far easier than real ones, so none of those numbers mean anything.

## What is still needed

Only `collect` needs the corpus. Everything after it reads `data.npz` and `collect.json`
plus files already in the repository. The labeled-book check also needs local data.

1. **On the machine with the corpus**, in a checkout of this branch:

   ```powershell
   $env:OPENBLAS_NUM_THREADS = "1"
   python -m cellf.operator_study collect --out outputs/operator/v2 --workers 8
   ```

   Collection takes about 25 seconds with 16 workers. It needs no Excel. It refuses to run if the feature code
   differs. Use a fresh folder name if `v2` exists.
2. **Copy `outputs/operator/v2/data.npz` and `collect.json`** to the machine that will
   train. They hold numeric features only, with no workbook text.
3. **Select, train, freeze, evaluate and package** there:

   ```powershell
   $env:OPENBLAS_NUM_THREADS = "1"
   python -m cellf.operator_study select --out outputs/operator/v2 --workers 12
   # Leave this unset for desktop Excel. Set it to "calc" for LibreOffice Calc.
   $env:CELLF_SPREADSHEET = "calc"
   python -m cellf.operator_study train --out outputs/operator/v2
   # Commit the freeze note before the next command.
   python -m cellf.operator_study evaluate --out outputs/operator/v2 --workers 8
   python -m cellf.operator_study package --out outputs/operator/v2 --dest checkpoints/operator
   ```

4. **Labeled books**, again on the machine with `outputs/research`, `outputs/external`
   and `outputs/robust`, after pulling the packaged checkpoint:

   ```powershell
   python -m tools.evaluate_operator_pair --out outputs/operator/pair.json
   ```

## Assumptions and limits

- Calc is a stand-in for Excel, not the same program. Parity with NumPy is what makes
  either one trustworthy. A Calc-trained checkpoint should be reported as trained in
  LibreOffice Calc.
- Stored operators are weak labels. Agreement with them is not error-detection accuracy.

## Requests

- `pyproject.toml` packages `assets/*.ps1` but not
  `assets/*.py`. Add `assets/*.py` to package data if the Calc controller should work
  from an installed copy rather than a checkout.
