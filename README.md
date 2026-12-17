# Cellf

Cellf learns to rank suspicious spreadsheet cells. Desktop Excel performs the training math. Python extracts features, runs the training loop, checks the results, and scores other workbooks with the exported weights. The [trained workbook](checkpoints/context-89/Cellf.xlsx) and [round log](checkpoints/context-89/results.json) work offline.

The [architecture study](RESEARCH.md) compares a 101-input model and a shared encoder that also reads peers and formula dependencies. The refined 101-input model reached 71.2% precision and 81.9% recall on the familiar 14-file benchmark. On independent Enron errors it found part of 15 of 35 incidents and only 29 of 724 listed cells. The [aggregate results](checkpoints/architecture.json) include all four frozen comparisons. The default stays unchanged.

For the copied-error demo, run `python -m cellf serve --model checkpoints/clean-101/model.json --operator-model checkpoints/operator/model.json`. Upload [OneError.xlsx](examples/OneError.xlsx), then [RepeatedError.xlsx](examples/RepeatedError.xlsx). The second network highlights the seven repeated additions in H2 through H8 and proposes subtraction.

## Try it locally

From this project's root, install the package with `python -m pip install -e .`. Run `python -m cellf serve --model cellf/assets/context-model.json` and open http://127.0.0.1:8765/ on this computer. Click the sample button or drop an XLSX file, review the ranked cells and download the highlighted copy. Ctrl+C stops the server. Uploads use temporary local files that are removed after each request. Use trusted files only. This is a local demo with a 20 MiB upload limit.

Both `serve` and `audit` prefer existing local runs at `outputs/real/model.json`, then `outputs/demo/model.json`. A fresh checkout uses the bundled 89-input checkpoint. Supply `--model` to pick a specific file. Scoring needs only the Python dependencies and the exported model. For example, run `python -m cellf audit "path/to/your.xlsx" --out outputs/review`. The command refuses to overwrite existing results.

### Experimental comparison with other workbooks

When at least three other authors independently solved the same task with the same inputs, use `python -m cellf peers target.xlsx --peers other-solutions --out outputs/peer-review`. Exclude every version by the target author from that folder. This command compares stored numeric columns, writes a highlighted copy and reports coverage. It found 810 of 4,201 listed errors on the second assignment and failed two of its three evaluation criteria. See the [protocol and results](COHORT.md) before using it. The upload demo and ordinary audit are unchanged.

For one workbook that adds up multiple sheets, `python -m cellf rollups target.xlsx --out outputs/rollup-review` runs a separate experimental rule and writes a highlighted copy. Add `--include-links` to check for gaps and duplicate references in repeated cross-sheet calculations. This extra check found 44 of 469 planted run errors on real layouts and no confirmed errors on the labeled benchmarks. See the [cross-sheet experiments](REFERENCES.md) for the limitations.

### Optional operator network

The [operator study](OPERATOR.md) includes the frozen Calc run and its [desktop Excel reproduction](checkpoints/operator/excel/Cellf.xlsx). Both made the same decisions on 9,571 runs. The model found 75 of 92 generated repeated operator mistakes. Across the three real labeled datasets it added zero flags. Only seven labeled cells were in eligible runs, and all seven required a reference change. The web page, CLI and JSON report now show how many runs were actually checked.

Add `--operator-model checkpoints/operator/model.json` to `audit` or `serve` to run a second network beside the anomaly model. It reads the heading and surroundings of each copied formula run and predicts whether the run should add, subtract, multiply or divide. A run is flagged only when it has at least three copies that all use the same operator and the prediction averaged over the run reaches the model's cutoff while naming a different operator. Every cell in the run is then flagged together, so a mistake repeated down a whole column can still surface.

Operator flags are added to the anomaly flags and never replace them. Both appear in the same highlighted copy. The JSON report and the page keep them apart. `findings` is unchanged, and `operator.findings` lists the operator score, the current and proposed operators, a proposed formula, the reason and that cell's separate anomaly score. Proposed formulas are suggestions only. Cellf never edits the workbook. Without the option, the output is the same as before.

To try the [101-input research checkpoint](checkpoints/patterns-101/Cellf.xlsx), run `python -m cellf serve --model checkpoints/patterns-101/model.json` from the repository root. On the 14 labeled test books it found 612 of 1,028 errors with 311 unmatched flags. The 89-input version found 498 with 142 unmatched flags. The [measurements](checkpoints/patterns-101/results.json) show the tradeoff. Neither version reached 90% precision and recall.

## Train from scratch

Use Python 3.11 or newer, PowerShell and desktop Excel on Windows. Run each training command with a fresh output directory. The first training command builds the synthetic baseline. Only the public benchmark also needs Node.js. It uses the baseline to measure the effect of the changes.

```powershell
python -m pip install -e ".[test]"
python -m cellf train --out outputs/demo
python -m cellf benchmark --fetch --out outputs/real
python -m cellf serve
```

The initial `--fetch` downloads the pinned public archive and SheetJS 0.20.3 reader into `outputs/research`. Both SHA-256 hashes are checked before use. Omit `--fetch` for offline runs once the cache exists. The reader parses legacy XLS files in memory. Excel only opens the Cellf training template. None of the source workbooks or dataset add-ins are launched.

The synthetic and public benchmark runs also audit `cellf/assets/Campus.xlsx`, a separate three-sheet exercise. Open `Campus.review.xlsx` and compare the three edits on Orders with the adjacent rows.

- D9 looks up cost instead of selling price.
- E14 contains a literal 60 that currently agrees with the calculation.
- G11 adds a zero discount. The displayed margin stays the same.

The audit writes a copy with amber fills and a JSON file with scores, neighboring formulas, evidence, dependent counts and unsupported cells. A score measures suspicion. It is not a calibrated probability. Review suggestions before changing a workbook. Existing conditional formatting may obscure a fill.

## Real workbook results

The [Spreadsheet Error Dataset](https://github.com/YakZhang/Spreadsheet-Error-Dataset/tree/1a70116bc68cdb4e5dd8e59927451bd0dd08b0c9) comes from Zhang et al., [Semantic Table Structure Identification in Spreadsheets](https://doi.org/10.1145/3460319.3464812), ISSTA 2021. Its README lists 3,072 errors. The released ground truth contains 3,702 distinct workbook, sheet and cell combinations across 70 files and 291 annotated sheets. We used all 678 formula and 3,024 missing-formula entries. Their two columns reconcile with the ground truth column. We kept labels even where the decoded cell type differed from the annotation. Metrics measure matches to these labels. Unlabeled flags count against precision, and unscored targets count as misses.

Seed 17 grouped the books by normalized formula fingerprint before training. The 41 training files supplied 3,275 examples after sampling up to 64 per class per book. Another 1,508 came from nine synthetic families. The 15 validation files guided development, including the sample limit, epoch count and F0.5 threshold. The 14 test files were kept separate. Identical fingerprints stay together, though this cannot exclude all related layouts.

The network takes 63 features through a single hidden layer. It scores numeric literals, supported formulas and selected blank gaps. New signals include matching totals, repeated ratios and aggregate ranges ending on blanks. Excel performed 2,976 updates on 2,081 parameters in about 24 seconds. The complete cached benchmark took about 40 seconds on the development machine.

On the 14 held-out books the synthetic baseline found 143 of 1,028 labels with 348 unmatched flags. The expanded model found 230 with 120 unmatched flags, giving 65.7% precision and 22.4% recall. It found 35 of 205 formula errors and 195 of 823 missing formulas. It found 29 of the 95 serious errors, down from 32. It flagged cells on six of the 23 sheets with no labels. Every test workbook contained labels, so a false alarm rate for entire clean books is unavailable.

One file accounts for 128 of the 230 hits. The 95% intervals from resampling layouts are wide, about 30–91% for precision and 14–31% for recall. Use this as a review aid. A workbook can have substantial mistakes with no flags.

The real run's `report.json` includes counts by file, interval estimates from 2,000 bootstrap resamples, the original baseline, a validation-retuned baseline and the separate synthetic check. Failure files list exact discrepancies. Run `python -m cellf cross-validate` for a five-fold development check with independent training, threshold selection and evaluation groups within each fold. It reuses the cache, excludes the 14 test books and leaves the main model unchanged.

Across the 56 development books, pooled five-fold precision was 26.5% and recall was 12.7% (339 hits, 942 unmatched flags). The original synthetic baseline achieved 10.3% precision and 3.1% recall on those books. The expanded model raised alarms in four of seven books without labels. Individual folds ranged from 15.6% to 75.0% precision. The development set helped shape the features and training recipe, so this is a stability check. Rerunning the same folds with the 89-input table schema (`python -m cellf cross-validate --table`) pooled 74.2% precision and 45.9% recall (1,228 hits, 428 unmatched flags). Gains came from missing formulas. Hits inside existing formulas fell from 138 to 113. Only the 14-book test was kept separate from development.

## Training on public workbooks

The larger run uses [Enron spreadsheets](https://doi.org/10.6084/m9.figshare.1221767), the [FUSE web corpus](https://doi.org/10.5281/zenodo.581678) and a [Sheetpedia sample](https://huggingface.co/datasets/tianzl66/Sheetpedia_xlsx). These files provide spreadsheet layouts. Cellf injects errors to create training labels. It assumes the original cell and selected neighbors are valid controls, so the labels can be noisy. Keep the public archives, decoded cells and source manifests local. The Git repository excludes them.

First complete the small benchmark above. The source collection commands need several GB of local storage and bandwidth. Skip them if the source folders already exist.

```powershell
python -m pip install "py7zr==1.1.4" "olefile==0.47" "requests==2.34.2"
python -I tools/fetch_large_corpus.py all --fuse-volumes 60 --workers 12
python -I tools/fetch_sheetpedia.py download
python -I tools/fetch_sheetpedia.py index
python -I tools/fetch_sheetpedia.py extract --target 12000 --seed 20261212
```

The importer excludes EUSES, favors the original when FUSE IDs overlap and deduplicates decoded sheet contents. The trainer excludes the 69 benchmark layouts and reserves roughly 10% of remaining layout hashes for evaluation. It samples across layouts before reusing one. Each counted workbook supplies at least one control and one injected fault. Above 400 cells, training uses a neighborhood around the fault. Long dependency chains and distant copies can be undercounted. Audits still use the full workbook.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
python -m cellf.bulk --training-sources --workers 8 --max-cells 200000 --heap-mb 640 --timeout 45
python -m cellf.scale --cache outputs/scale/cache --out outputs/scale/trained --workers 12 --target 14000 --updates 21000 --exercises 768 --rounds 8 --patience 4
python -m tools.compare_scale outputs/scale/trained/model.json
python -m cellf.challenge --cache outputs/scale/cache --run outputs/scale/trained --count 500 --workers 6
```

Use a new output folder for a new run. Add `--prepare-only` to cache features and stop before training. The first round combines annotated examples, generated tables and controlled mutations on real workbooks. NumPy rehearses batch mixes and pass counts on validation. Excel then trains the chosen configuration. Later Excel rounds start from the best weights, prioritize missed and incorrectly flagged training cells, and replay a sample of earlier examples. Predictions affect sampling only. The original labels stay fixed.

The run keeps each checkpoint under `rounds/` and records decisions in `feedback.json`. Four consecutive rounds without a higher validation F0.5 stop this run early. The winner must meet both validation floors before the test step. `provenance.json` records each workbook's contribution. `comparison.json` independently checks the saved weights, training counts and labeled results. `challenge.json` compares both frozen models on one injected error per unseen layout. Extra flags on the unannotated originals need human review.

## What the larger run measured

The two fetchers collected 32,065 workbook files. Excluding 1,966 EUSES files and 1,351 overlapping FUSE identifiers left 28,748 imports. The decoder skipped 166 files and found 1,293 duplicate contents. The resulting 27,289 workbooks represented 18,041 layout hashes.

The selected 14,000 training workbooks each had a distinct layout. They supplied 27,295 injected mistakes and 58,972 control rows. The initial training mix also included the annotated training subset, the original demo exercises and 768 new generated examples, including 150 silent mistakes. Repeating some of those examples produced 122,481 rows before batch balancing.

Excel ran 24,504 updates across five rounds. The four feedback rounds failed to improve on the first round's validation F0.5, so the trainer retained that first checkpoint. On the same 14 annotated test books it found 302 of 1,028 errors, with 244 unmatched flags. Precision fell to 55.3%, recall rose to 29.4% and F1 rose to 38.4%. It detected 272 of 823 missing formulas, 30 of 205 formula errors and 34 of 95 serious errors. On the separate small demo it found 38 of 38 injected faults with zero other flags. The generated exercise result substantially overstates performance on the real labels.

Run `python -m cellf.diagnostics outputs/scale/trained/model.json` to examine class imbalance and indistinguishable cells. Cell accuracy uses all scored candidates plus all unscored labels. On the annotated test split, flagging nothing would score 95.4% and the expanded model scores 95.7%. The working goal is at least 90% precision and 90% recall together.

On validation, 65 labeled errors share all 63 inputs with at least one unlabeled cell. The diagnostic groups identical inputs and calculates an optimistic recall bound at 90% precision. It assumes perfect knowledge of label counts and even permits accepting fractions of tied groups. That bound is 87.6% on this validation split. It applies only to these inputs, labels and split.

## Continuing with table context

The next stage adds 26 inputs to the same trained network. These include arithmetic relationships repeated down a table, subtotals across blank lines, matching column labels, and inconsistent references across similar worksheets. The new weights start at zero, preserving the original scores before the first update. Excel trains all 2,913 parameters. The new examples include 384 generated exercises, 71 of which have unchanged target values.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
python -m cellf.continue_training --out outputs/scale/context-final
python -m tools.compare_scale outputs/scale/context-final/model.json
python -m cellf.diagnostics outputs/scale/context-final/model.json
python -m cellf.challenge --cache outputs/scale/cache --run outputs/scale/context-final --count 500 --workers 6
```

The threshold and checkpoint are selected on 15 validation books by maximizing F0.5 subject to at least 90% precision. The 90% recall target is evaluated separately. The training code freezes the checkpoint before scoring the 14 labeled test books. Their earlier results have already informed project decisions, so treat later measurements as development estimates. An independent set of human-reviewed files is still needed for a general accuracy claim.

The bundled checkpoint comes from round 3 of 7. On validation, 132 of 145 flags matched labels, covering 29.9% of known errors. On the 14 test books, it found 498 of 1,028 errors with 142 unmatched flags. That gives 77.8% precision and 48.4% recall. It caught 472 of 823 missing formulas, 26 of 205 wrong formulas and 58 of 95 serious errors. One workbook accounted for 328 hits. Excluding it gives 54.7% precision and 35.1% recall.

On the same 500 reserved layouts the 89-input model detected 315 injected faults, down from 355 for its 63-input parent. Of the 315, 314 were newly flagged after the edit. The originals are unlabeled. On Campus, this checkpoint catches D9 and G11 and misses E14.

The optional replay experiment revisits small workbooks from the original training layouts. It pairs a formula with an injected change, computes both examples using the complete workbook and excludes pairs whose inputs are identical. `--reference` stops before test scoring unless validation F0.5 improves without a drop in recall.

```powershell
python -m cellf.continue_training --out outputs/scale/replay --replay-books 2048 --workers 8 --reference outputs/scale/context-final
```

The replay experiment used 1,980 pairs from 2,048 books. It skipped 66 indistinguishable pairs and two unscorable cases. The best of eight Excel rounds found only 65 of 441 validation labels. It was rejected before test scoring.

## Compare training strategies

Use fresh output directories. Both searches start from the same 89-input checkpoint and use only training and validation groups. Each accepted round stores the examples, weights, workbook and parity check. `search.json` records the strategies that failed. If no strategy qualifies there is no new model to pass to the selector.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
python -m cellf.improve --source outputs/scale/context-final --out outputs/scale/improve89
python -m cellf.improve --source outputs/scale/context-final --extended patterns --out outputs/scale/patterns101
python -m tools.replay_improvement outputs/scale/improve89 outputs/scale/patterns101
python -m tools.select_checkpoint outputs/scale/improve89 outputs/scale/patterns101 --out outputs/scale/selection
python -m cellf.challenge --cache outputs/scale/cache --run outputs/scale/selection --baseline outputs/scale/context-final/model.json --exclude outputs/scale/context-final/challenge.json --count 500 --workers 6
```

The selector checks the frozen validation scores and workbook weights before applying the [decision rule](tools/select_checkpoint.py). It scores only the winner on the labeled test set. The pattern experiment uses static arithmetic on a limited set of formulas and does not open imported workbooks in Excel.

The replay command uses the original training cache, fixed development split and parent checkpoint. It rebuilds each accepted round's rows, replays the updates in NumPy and checks the saved weights and validation counts. It does not rerun the entire search. The last command excludes the earlier 500 challenge layouts. It requires the earlier challenge report and a selected model.

## Synthetic training and evaluation

The synthetic demo generates 15 workbook families and partitions them before injecting faults. Seed 17 assigns nine to training, three to validation and three to testing. Each trial starts with the original and changes one cell. Faults include operators, reference shifts, range bounds, dollar anchors, numeric literals, sheet references and formulas replaced by their current value.

The original synthetic extractor represents each candidate using 47 measurements of its formula, nearby patterns and dependencies across worksheets. It reads the candidate formula to compare it with independently inferred patterns. It receives no mutation metadata. Numeric and blank cells are candidates only inside repeated runs of formulas.

The network has 32 tanh units and a single sigmoid score. It trains for 12 passes with mini-batch gradient descent and binary cross-entropy. Batches of 32 are drawn from balanced pools with repeated examples from the rarer class. Training uses the original controls and nearby cells from mutated books. Evaluation scores all candidates.

Open `Cellf.xlsx` to inspect the last batch. Change a target in column B of Batch and watch Next recalculate. Training records the history of that run. The script starts from seeded weights, feeds numeric batches through a private Excel instance and copies both updated weight blocks after each calculation. Opening the workbook alone does not restart training.

NumPy independently replays the same updates. Export stops if the maximum absolute difference in either final weight matrix, the recorded losses or the last batch's scores exceeds 0.000001. The saved Excel values supply the exported model.

- `split.json` lists groups and the random seed. The first file per fingerprint represents its group.
- `model.json` contains the feature order, biases in the first position of each weight vector, final weights and threshold.
- `report.json` includes timings, numerical checks, validation and test scores, errors by kind and family, plus a rule that compares each cell with matching neighbors on either side.
- `validation-trials.json` and `test-trials.json` store scores and the injected change. The matching failures files identify misses, extra flags and ranking errors.

Validation chooses a threshold by maximizing F0.5, which weights precision more heavily than recall. Synthetic test scoring includes misses for unscorable targets and fractional credit for ties at a rank cutoff. Coverage measures the share of injected targets scored. The silent subset uses a limited arithmetic interpreter, so unknown results stay out of that subset.

The demo measures injected faults in generated templates. The split changed while the grouping logic was in development. Treat these figures as development results. Assess real-world generalization on separate, independently reviewed workbooks.

## Use a local training collection

```powershell
python -m cellf train --corpus "path/to/workbooks" --out outputs/local --epochs 12
```

Use a small folder of trusted, ordinary XLSX files, outside the output folder. Supply at least five distinct formula layouts. Keep unrelated models and previous copies out of the folder. The loader groups repeated templates by a hash of their normalized formula shapes. A shared fingerprint can merge distinct layouts, and structural changes can separate related versions. Check the split before interpreting scores. Unmodified files are assumed clean. Existing mistakes can distort both training labels and metrics.

Only the bundled numeric template goes through Excel automation. The audit reads source formulas statically. A small parser computes selected values during mutation generation and supports a subset of Excel arithmetic and functions. The interpreter cannot establish full Excel equivalence. Files stay local. Generated reports may contain source formulas and values.

The prototype accepts standard XLSX files with at most 100,000 stored cells, 2,500 ZIP entries and 64 MiB of expanded parts. Large ranges or dense dependency graphs may still be expensive. Dependent counts stop at 1,000. Named ranges, external workbooks, structured references and dynamic references such as INDIRECT are outside the supported static analysis. A clean report doesn't certify correctness.

## Tests and workbook sources

```powershell
python -m pytest -q
$env:CELLF_TEST_EXCEL = "1"
python -m pytest -q
```

The second command sequence includes a real desktop Excel run. To include the local Chrome upload and download test, install `python -m pip install -e ".[browser]"`, train into `outputs/real`, set `$env:CELLF_TEST_BROWSER = "1"` and run pytest with Chrome installed. The macro-free templates and the exercise are bundled under `cellf/assets`.
