# Why a whole column can be wrong

Miscell learns which cells look suspicious. The current model often needs a nearby example of the intended calculation. That makes a single bad copy much easier to find than a consistent error. These experiments tested whether a second view of the workbook can close that gap. The [measurements](checkpoints/architecture.json) include every architecture tested, the two new Excel checkpoints and the failed comparisons.

## See the failure in two minutes

Run `python -m miscell serve --model checkpoints/clean-101/model.json` and open http://127.0.0.1:8765/. This explicitly selects the new research checkpoint. The website still uses one network per upload.

1. Upload [OneError.xlsx](examples/OneError.xlsx). In the Change column, H4 adds last year's sales instead of subtracting them. Last year was zero, so the value looks right. Miscell flags H4. The annual change in H8 is 5,600.
2. Upload [RepeatedError.xlsx](examples/RepeatedError.xlsx). The same addition now appears in H2 through H8. The annual change is reported as 323,600. Miscell misses the entire column. Both files flag G8, a legitimate reported total entered as a number.
3. Look at H2. The intended operation is 36,300 minus 37,000. The repeated error gives 73,300 instead of −700. The year and change headings explain which operation makes sense. Miscell's 101 numbers for H2 are identical for both formulas once all the copies agree. The [regression test](tests/test_architecture_checkpoints.py) checks this for all seven changed cells against the corrected workbook.

These are synthetic examples selected after the study to illustrate the failure. The measured rate comes from the full paired experiment below.

## What previous research suggests

- [Melford](https://www.microsoft.com/en-us/research/publication/melford-using-neural-networks-find-spreadsheet-errors/) learns where a formula should replace a number using surrounding cells. This motivates generating missing-formula examples from real workbooks. It is a narrower problem than checking every calculation.
- [ExceLint](https://arxiv.org/abs/1901.11100) analyzes disruptions to rectangular regions. [TasiError](https://yakzhang.github.io/2021-issta-tasi.pdf) draws on table headers and their relationships. A copy can be spatially consistent while violating the meaning of a column. That distinction motivates the repeated-error test.
- [GraphSAGE](https://arxiv.org/abs/1706.02216) learns from sampled neighborhoods, including for previously unseen nodes. Miscell tests a small adaptation that can train through Excel formulas. It averages the neighbors before encoding them, combines incoming and outgoing references and takes one step through the workbook. This loses direction, distance and individual exceptions.
- [SpreadsheetCoder](https://research.google/blog/predicting-spreadsheet-formulas-from-semi-structured-contexts/) predicts formula structure and then ranges from context including headers. [FORTAP](https://arxiv.org/abs/2109.07323) uses formulas as supervision for reasoning about references and calculations. Together they suggest an auxiliary task that hides repeated copies and predicts the intended calculation. Their formula prediction results do not measure error detection on Miscell's data.

## One network, three views

The control uses 101 inputs, including engineered neighbor and dependency signals. The experiment also builds two 101-number averages. One describes nearby cells along the copy direction. The other describes cells read by the formula or referring to it, including direct cross-sheet references. An empty neighborhood gets the target's own vector so its gap is zero.

The [neighborhood code](miscell/neighborhoods.py) considers up to four peers per side within 16 cells on a selected axis. It samples up to 16 precedents and 16 dependents. Large range scans stop at 256 supported cells. It cannot resolve arbitrary dynamic links. Python constructs the input rows and Excel performs the learning.

```text
h(x)  = tanh(Wx + b)
u,p,d = h(target), h(peer mean), h(reference mean)
score = sigmoid(c + a·u + v·(u−p)² + w·(u−d)²)
```

The squares are elementwise. All three paths use the same 32 hidden units. In the [trained graph workbook](checkpoints/contrast/Miscell.xlsx), Batch holds the three views, Forward computes the representations, Gradients computes all three contributions to the loss derivative and Next adds their contributions to each shared weight update. Weights holds the saved parameters. The controller writes numeric batches and advances Excel. A separate NumPy implementation checks every run.

The encoder has 32 × 102 parameters including biases. The output has 97. That gives 3,361 total, just 64 more than the [control](checkpoints/clean-101/Miscell.xlsx). Across the three supervised stages, Excel made 5,530 updates. The largest absolute discrepancy from NumPy across the graph weights, scores and loss was below 2 × 10⁻¹⁵. This validates the calculation. Prediction quality is a separate question.

## How the comparison was controlled

Earlier 14,000-workbook runs included Enron. For this study a new parent excluded the entire Enron source and matching external layouts, including corrected versions. It used 10,544 distinct workbook fingerprints, 20,419 injected faults and 43,950 controls. No human benchmark labels entered that initial fit. A fingerprint can still miss related versions. The originals used as controls may contain real mistakes.

The labeled split remained 41 training, 15 validation and 14 test workbooks. The training comparison used five layout folds and three seeds. The selection score averages pooled F1, mean per-layout F1 and mean per-layout average precision, then takes the worst seed. Higher is better. This score is not accuracy.

| Inputs | Selection score |
|---|---:|
| Original 101 | 0.574 |
| 110 including role and exception signals, same recipe | 0.565 |
| 101 plus learned peer comparison | 0.541 |
| 101 plus learned reference comparison | 0.494 |
| 101 plus both comparisons | 0.547 |

The original won. Both comparisons together were the best graph variant, so we retained that variant as an experiment. All variants used the same starting weights, target rows, labels, class balancing, replay and batch order. The graph output weights on the two gaps started at zero. Sampling used the narrower matrix to avoid floating-point tie differences. The program reproduced the earlier control folds exactly.

After eight supervised passes, both models replayed the two refinement rounds chosen for the control. The first used examples near its decision boundary and noise on continuous inputs. The second emphasized high-scoring controls and balanced label types. The target features and labels matched the saved training arrays exactly. This design isolates the architecture under a common recipe, which may favor the control. No separate graph hyperparameter search took place.

Each model's threshold maximized validation hits subject to at least 90% validation precision. The control reached 257/441 validation hits and the graph reached 202/441. Thresholds and model hashes were saved before scoring the following sets. Earlier work used the same 14 benchmark files for comparisons. Repeated model selection can overfit a finite evaluation set, as [Cawley and Talbot](https://www.jmlr.org/beta/papers/v11/cawley10a.html) explain.

## Evidence on real workbooks

The 14 [Zhang benchmark](https://github.com/YakZhang/Spreadsheet-Error-Dataset/tree/1a70116bc68cdb4e5dd8e59927451bd0dd08b0c9) files have 1,028 labels. Here unmatched flags count against precision and unscored targets count as misses. Each row below is a frozen checkpoint. No predictions are combined.

| Checkpoint | Hits | Unmatched | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Original before refinement | 728 | 216 | 77.1% | 70.8% | 73.8% |
| Graph before refinement | 695 | 227 | 75.4% | 67.6% | 71.3% |
| Original after refinement | 842 | 341 | 71.2% | 81.9% | 76.2% |
| Graph after refinement | 754 | 273 | 73.4% | 73.3% | 73.4% |

The refined original found 730/823 missing formulas and 112/205 faulty formulas. One workbook supplied 537 of its 842 hits. Excluding it leaves 305 hits and 340 unmatched flags, or 47.3% precision and 62.9% recall. Across 14 resampled layouts the 95% bootstrap intervals were 35.1–92.1% precision and 53.4–94.0% recall. There were no wholly clean test books. It raised flags on 12 of 23 sheets without labels.

An always-silent detector would be right on over 95% of the 22,447 scored cells under these labels. It would find zero mistakes. The project goal is at least 90% precision and 90% recall together on new, independently reviewed workbooks.

### Independent known faults

The external corpora list known errors without certifying the remaining cells. Only recall, incident coverage and review volume are interpretable. A hit on any listed cell counts as finding the incident. A long copied error can dominate cell recall but still count as one incident.

| Corpus | Refined original | Refined graph |
|---|---|---|
| [Enron Errors](https://doi.org/10.1109/VLHCC.2016.7739679), 29 workbooks | 29/724 cells, 15/35 incidents, 839 flags | 26/724 cells, 15/35 incidents, 637 flags |
| [Info1](https://doi.org/10.1109/QRS.2017.21), 80 students | 5/4,992 cells, 2/127 blocks, 179 flags | 1/4,992 cells, 1/127 blocks, 126 flags |

Enron supplied 35 usable incidents. One additional incident lacked its faulty file. Both models scored 543 of 724 labeled cells. They skipped 157 blanks and 24 text cells. That caps recall at 75% on this definition even with perfect classification of supported cells. The original detected 28 of 482 faulty formulas.

Info1 covers two engineering exercises. Four of 119 submitted versions failed decoding. The evaluator retained one workbook per student and inherited 2,294 labels where the same cell was unchanged in a sibling. On only the 2,698 direct labels, hits were 4 and 0 respectively. Other student versions provide inferred fixes with uncertain correctness. These files are evidence about copied calculation errors, with limited relevance to business workbooks.

The [repair diagnostic](tools/repair_coverage.py) explains what goes wrong. Of 482 labeled Enron formulas, 413 matched the local pattern. Among 4,220 scorable Info1 formulas, 4,164 matched. For aligned edits to a different supported formula template, an exact relative template could be found elsewhere in the faulty workbook in only 75/548 Enron and 3/1,712 Info1 pairs. The local suggestion matched in 8 and 0 cases. Different formulas can be mathematically equivalent. This measure only counts exact relative templates.

## A controlled test of the explanation

The [generator](miscell/block_faults.py) attempted 512 synthetic exercises. It kept 328 distinct, computable runs of three or more formulas, preserving intentional exceptions. The seven families also occur in training. These are stress tests. Each clean workbook has a single-error version and a version where the same error is translated throughout the run. Target address and target formula stay fixed between fault versions.

| Model | Single error found | Same target after fill | Any changed cell after fill | Entire run indistinguishable from clean |
|---|---:|---:|---:|---:|
| Refined original | 324 | 41 | 63 | 73 |
| Refined graph | 326 | 28 | 45 | 46 |

Neither model flagged the target on its clean counterpart. All 92 isolated operator changes were detected by the original. After filling, it missed the target in all 92. In 73 of those runs the original produced identical features for every changed cell before and after the edit. No deterministic learner can distinguish two inputs that are identical. The graph reduced the number of such collisions but rarely learned to use the extra distinctions.

## The next architecture

A [masked operator pilot](tools/masked_operator.py) tested whether text above a column gives independent evidence. A simple formula with two cell references supplies a label from addition, subtraction, multiplication or division. The predictor sees only words in the nearest short text cell above the target, up to 256 rows away. Each workbook votes once per unambiguous word. It is completely excluded while predicting its own labels. A prediction requires three supporting layouts and 75% agreement per qualifying word. Conflicting predictions abstain.

Of 988,452 eligible formulas, 441,509 lacked a heading under this rule. Collapsing repeats left 12,272 distinct workbook, heading and operation combinations. The rule answered 1,988 (16.2%) across 1,063 layouts. It reproduced the stored operator 1,309 times (65.8%). The most frequent operator on the other layouts matched 647 times (32.5%) on those same examples. These labels come from existing formulas, including any mistakes they contain. This pilot measures available information. It does not run during uploads.

The next experiment should keep one shared network with a training objective that masks the entire copied calculation.

1. Group relative formula templates into runs. Hide all copies and any features derived from those formulas, including links that reveal the answer. Use header paths, units, input types and the surrounding table to predict the operator and relative operand locations. Learn from ordinary formulas in the training pool.
2. Compare the predicted alternatives against the observed block. Use a shared encoder and a separate output for anomaly scoring. Train with both single edits and repeated mistakes, plus valid overrides. Keep the model free to abstain when intent is ambiguous.
3. Add missing-text and empty-region candidates separately and measure coverage. Where a user supplies expected totals or example outputs, use those constraints to help identify internally consistent but incorrect formulas.
4. Test on new workbook families with human-reviewed errors and clean examples. Freeze the decision rule first. Measure precision, recall, incidents found, flags per workbook and uncertainty grouped by workbook. These external datasets have now informed design, so reserve a new final evaluation set.

The current models are review aids. A file with no warnings can still contain serious errors.

## Follow-up on 16 December

The [operator experiment](OPERATOR.md) implements the masked arithmetic prediction as an optional separate network. It resolves the copied sales example. The [real-label comparison](checkpoints/operator/paired.json) shows no improvement in real detection. The [aligned corrections](checkpoints/operator/edits.json) explain the mismatch between that demonstration and the recorded edits. A [reference experiment](OPERATOR.md#a-different-question-for-the-next-model) then tested whether nearby context helps recover one hidden input column. The result warrants a test across distinct template families before designing another network.

## Reproduction

The two demo files and archived weights work offline. After installing the project and test dependencies as described in [the setup instructions](REPRODUCE.md#train-from-scratch), run these checks from the project root. Pick fresh output paths on reruns.

```powershell
python -m pytest -q tests/test_architecture_checkpoints.py tests/test_fault_structure.py
python -m miscell.block_faults checkpoints/clean-101/model.json checkpoints/contrast/model.json --out blocks-check.json
```

The full experiment needs Windows desktop Excel, the benchmark cache and the 14,000-book row cache in `outputs/scale/trained` from [the bulk training instructions](REPRODUCE.md#training-on-public-workbooks). Keep archives and decoded data local. Skip the external download and preparation commands if the verified files already exist. These runs reject overwrites.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
python -m tools.external_labels fetch
python -m tools.external_labels build
python -m tools.external_labels leakage
$root = "outputs/reproduction"
python -m miscell.pretrain --out "$root/clean-start" --exclude-external outputs/external/leakage.json
python -m miscell.generalize train --source "$root/clean-start" --out "$root/final" --extended roles --workers 4
python -m miscell.graph_study --source "$root/clean-start" --control "$root/final" --out "$root/contrast2"
python -m miscell.graph_refine --control "$root/final" --graph "$root/contrast2" --export-control "$root/control" --out "$root/contrast-refined"
foreach ($run in "control","contrast2","final","contrast-refined") {
    python -m miscell.generalize evaluate --out "$root/$run"
    python -m tools.evaluate_external "$root/$run" --workers 4
}
python -m tools.repair_coverage --out "$root/repair-coverage.json"
python -m tools.masked_operator --source "$root/clean-start" --out "$root/masked-operator.json"
```

The paired study checks that the control selects the original recipe and refinement path. It stops if the inputs differ. Checkpoint names in [the archive](checkpoints/architecture.json) are `cell` and `both` before refinement, then `clean-101` and `contrast`. The local directories are `control`, `contrast2`, `final` and `contrast-refined`, respectively. The original Excel exports and their portable copies have the same weights. The portable workbooks omit local path and author metadata, and Git stores JSON with normalized line endings.
