# Comparing independently authored workbooks

## Protocol fixed before the first experiment

The original 90% goal means both cell precision and recall on ordinary unseen workbooks. A separate experiment asks whether multiple independent solutions to the same task can reveal mistakes repeated across a whole computation. Its results cannot establish the original goal.

Use the two Info1 assignments separately. WS1314 is development. Hold WS1011 out of method selection. Both were previously scored by the single-workbook detector, so neither is a fresh external benchmark. Prior studies examined aggregate labels and some workbook structures. The comparison is conditional on a common task and matching input scenario. It is unsuitable for unrelated books.

- Use one author at a time as the target. Match the previous benchmark's target version and count every merged label, including unsupported cells. For peers take the earliest successfully decoded version of each other author, selected by version alone. Exclude every version of the target author and exact duplicates. No corrected versions, published expected answers, annotations, file names or grades go into the detector. Read only workbook content and numeric results already saved in the files. No evaluation of untrusted formulas.
- Freeze the algorithm, thresholds and any learned parameters in Git before computing the WS1011 detection results. Do not tune on WS1011. Compare to the archived clean-101 model at its published threshold. Report each detector alone. Count the share of listed cells found, the average of that share over authors, blocks with any hit, total flags, and flags absent from the lists. The fraction of flags with listed errors is a conservative measure of confirmation. True precision is unknown.
- For a meaningful advance on this narrower task, require at least 50% listed-cell recall on WS1011, an improvement of at least 10 percentage points in mean author recall over clean-101, and at least half of flagged cells confirmed. This guards against flagging every row of one large table. Report all three even if the experiment fails. For any extra experiment inspired by WS1011 outcomes, treat both groups as development data.
- Check for false alarms using matched clean controls and for target leakage with invariance tests. Report behavior when saved results are absent. The independent submissions can share mistakes. A stored result can be stale. A disagreement is evidence for review, never an automatic edit.

## Decision on 17 December

Keep peer review experimental. The [frozen run](checkpoints/cohort/frozen.json) passed one of three criteria on WS1011. The labels cover only known mistakes. They cannot tell us whether every other flagged cell was correct.

On [development](checkpoints/cohort/development.json), the checker found 497 of 791 labeled cells. Those hits came from only five of 40 authors and six of 60 error blocks. Each flagged run spanned 71 cells, so a few decisions dominated the score. Of 710 flags, 497 were listed. The comparable single-workbook run found no listed cells.

On [confirmation](checkpoints/cohort/confirmation.json), the checker found 810 of 4,201 listed cells across six of 40 authors and ten of 67 error blocks. Mean recall per author rose from 2.01% for clean-101 to 13.72%, clearing the ten-point gain criterion. Pooled recall was 19.28% and 30.85% of 2,626 flags were listed. Both fell below 50%. The 95% interval from resampling authors for pooled recall was 3.6% to 44.2%, conditional on the same peer predictions. The authors shared one task and peer pool.

Of 3,391 missed cells, 767 were outside aligned runs and 2,624 were in runs the checker declined to flag. Even perfect decisions within those runs could cover only 81.7% of labels. Comparing task-specific series leaves short calculations, blanks, horizontal tables and missing cached results unresolved.

The network alone found 1,315 listed cells but raised 31,007 flags on WS1011. Removing the learned filter from the rules gave exactly the same 810 hits and 2,626 flags as the complete method. On development the filter removed 71 unlisted flags. There is no demonstrated incremental neural benefit on this confirmation task.

## What changed

The [Excel workbook](checkpoints/cohort/Miscell.xlsx) has 20 inputs, 12 tanh units and one sigmoid output. The hidden layer has 252 weights and biases. The output has 13. Training used seed 17, batches of 32, a learning rate of 0.15, six passes and a score cutoff of 0.50. The final [training log](checkpoints/cohort/training.json) records 5,297 series from 256 synthetic tasks, including 256 planted errors. Balancing the classes by sampling positives increased the number of updates to 1,896. Excel's weights agreed with NumPy to within 1.4 × 10⁻¹⁵. No student data went into weight updates.

The first 192-task pilot and a longer 384-task run led to a 256-task trial with 5,290 examples. Stress tests exposed false mismatches around inserted columns, ambiguous duplicate caches, nonnumeric inputs, equivalent expressions, decimal conversions and propagated errors. The final training run used corrected matching and randomized where peers make mistakes independently. All 265 fitted values changed. The hidden size, rate and cutoff stayed fixed between the last two runs.

Matching uses at least two shared varying numeric profiles, three distinct peer files and at least 12 consecutive stored numbers per vertical series. Uniqueness uses cell addresses and contents independently of sheet order. Exact target copies and groups of copies with conflicting caches are excluded. Formula votes require the same column spacing and three other distinct matching calculations. The network filters shape and typed-value disagreements. Separate rules check scale and formula differences. Series can share a wrong answer, and mathematically equivalent answers can use different units.

In the final development controls, 55 of 96 injected changes were flagged and one clean book raised an alarm. On 512 fresh pairs, 291 changed series were flagged, 285 newly relative to the clean copy. Eighteen clean books raised an alarm. Rules alone flagged 291 changed series and raised alarms in 24 clean books. Removing the formula comparison reduced detections to 75. These generated tasks have a different distribution from the submissions.

## Reproduce

Use independent solutions to the same problem with the same input values. Put one file per other author in a folder and keep every version by the target author out of it. The local command cannot infer authorship. Use workbooks with saved calculation results. Miscell does not recalculate them.

```
python -m miscell peers target.xlsx --peers other-solutions --out outputs/peer-review
```

The command writes a highlighted copy and a JSON report with coverage. No supported comparison means no conclusion. Missing formulas or saved results can leave whole runs unchecked. Inspect the reason and the original workbook before considering an edit.

The following commands run from the repository root. The first needs desktop Excel on Windows. The two reports use the [frozen checkpoint](checkpoints/cohort/model.json) and require Node.js, the pinned parser from the [benchmark setup](REPRODUCE.md#train-from-scratch) in `outputs/research/xlsx.mjs`, and the local Info1 cache prepared by `python -m tools.external_labels fetch` and `python -m tools.external_labels build`. Use new output paths. The study validates hashes before scoring WS1011. Use commit `7cd5e8d` to reproduce it if subsequent code changes affect the hashes.

```
python -m tools.cohort_training --out outputs/cohort/replay --count 256 --epochs 6
python -m tools.study_cohort --out outputs/cohort/replay-dev.json
python -m tools.study_cohort --confirm --out outputs/cohort/replay-confirm.json
```

Any future iteration that uses these results needs a new task and new authors for confirmation. The original target for ordinary single-workbook uploads remains open.
