# When a whole row points to the wrong sheet

A formula can be copied perfectly and still read the wrong cells. A local checker may give the wrong run a low score because all its neighbours agree. These experiments ask if other evidence inside the same workbook can locate the mistake. They leave the default audit and web model unchanged.

## Checking totals

The [first check](miscell/reconcile.py) compares row totals, column totals and the corner of a table. One axis must independently match the data. It needs trustworthy numeric results. On development seeds 50021 and 50022 it flagged none of the 659 original synthetic workbooks and found 106 repeated errors. The [study](checkpoints/reconciliation.json) shows zero recoveries among 513 cases missed by clean-101. Errors earlier in the calculation often affect both axes identically.

## Comparing parallel runs

The [broader check](miscell/consolidation.py) compares runs across the other axis. It looks for a missing or duplicated source sheet and for one reference that no longer lines up. The detector and the [generator](tools/consolidation_cases.py) were written separately. The detector then gained checks for mixed anchors, duplicated terms and blank sources, based on what the generator could produce. The test cases were generated after both were frozen at `120e809`. They represent a targeted synthetic task.

- In the [256 generated cases](checkpoints/consolidation.json), there were 192 mutated copies with 557 changed cells. The checker located 446 of those cells across 151 copies and flagged no unchanged cells. It detected 192 of 192 wrong addresses, 161 of 179 duplicated members and 93 of 186 omissions. A partial sum near a boundary can be intentional.
- On a separate mixed set of 305 repeated errors, it found 48 cases previously missed by clean-101, with no flags on those 305 clean originals. The combined check newly identified 119 of 305, up from 71. Neither caught a new repeated operator error in this exercise.
- Scoring the 14 familiar Zhang test books and all 109 external books added three unlisted flags on Zhang, 303 on Info1 and none on Enron Errors. There were no new listed hits. Inspection traced these 306 flags to five decisions on simple references. Three 101-cell runs came from one sheet with no annotations. Their references moved at regular intervals, which suggests deliberate layout. There were no verified corrections for these flags.

## Measuring transfer

The [first public-layout study](checkpoints/public-references.json) screened 1,500 distinct layouts reserved by the earlier split. It required at least three copies and a reference that could be shifted by one cell onto an existing number or formula across the run. There were 92 eligible layouts. The test shifted the same reference once in a single formula and once throughout its run. Selection used only the original workbook. Neither the original nor the resulting values were executed.

The main model newly detected 84 of 92 isolated edits and none of the 92 repeated edits. The broader check found 68 isolated and 17 repeated edits, with 1,092 pre-existing flags on 20 originals. Combining them detected 87 isolated edits and 17 repeated edits. The 87/92 result is conditional on an injected edit and comparison with an original. It does not measure precision. The combined detector already flagged 7,002 cells in the originals.

## Trying the narrower command

```
python -m miscell rollups target.xlsx --out outputs/rollup-review
```

The command writes a report and highlighted copy. It only considers unweighted additions of individual cells from at least two other sheets. It uses static rules, reads no cached results and changes no formulas. Eligible formulas still need comparable calculations elsewhere. A silent report provides no assurance that the workbook is correct.

This restriction was chosen after examining the unlisted flags. In the [retrospective comparison](checkpoints/rollups.json), the narrower check retained all 446 detections in the targeted generated set. It removed all 306 unlisted flags on the labeled books. On the 92 public layouts, it flagged no originals but detected just two isolated edits and zero repeated edits. The restriction excludes many common references. Keep it for investigating multi-sheet sums only.

## Looking at the source cells

Suppose a report usually reads each cell of a data sheet once. One copied column accidentally reads the next column instead. The formulas agree down the whole column, but a source column now has two readers and another has none. The [mapping check](miscell/mapping.py) looks for that gap and overlap, or a reference extending past the aligned rows. It needs a regular pattern on the same pair of sheets. Repeated offsets, small tables and deliberate many-to-one lookups can leave too little evidence.

Use `python -m miscell rollups target.xlsx --include-links --out outputs/link-review` to include this rule. The review shows which check raised each flag. Link findings can appear when the count of eligible sums is zero. Neither check changes any formulas.

The first 92 public layouts were available during development. The mapping rule found nine repeated edits there without flagging any original. For a second test, we chose one eligible original on each of 469 other layouts before scoring. We screened 4,479 layouts outside the first reserve, the clean-101 training layouts, the benchmark splits and known external exclusions. The single-cell edit and the whole-run edit shift the same cross-sheet reference onto another occupied cell. This is deliberately narrow. A layout fingerprint cannot exclude every near-duplicate.

The [transfer report](checkpoints/reference-transfer.json) preserves the results from `5a832fa` and includes every selected book, even when no check could compare it.

- The broad rule detected 92 of 469 repeated changes and had 2,364 flags in 82 original books.
- The mapping rule detected 44 of 469 repeated changes. It caught every edited cell in each of those 44 runs and flagged no other cells. Across the entire sample this was only 392 of 7,810 edited cells. It raised no flags on the 469 originals, on the isolated edits or on the 123 previously labeled workbooks. The original workbooks do not have complete labels, and zero flags on a labeled book also means zero detected faults.
- The optional combination of sums and mappings found 45 repeated changes, with four pre-existing flags in two originals. Seven of the eight cases found by the sum rule were also found by the mapping rule.
- The sample was concentrated in one source. Mapping recovered 43 of 422 Enron cases, one of 25 FUSE cases and none of 22 Sheetpedia cases. This is insufficient evidence for a reliable cross-domain claim.

The principal gap is a run that is the only calculation of its kind. The next experiment should give the checker independent evidence about which input belongs there. One option is to use a known-good version supplied by the workbook owner. Measure alerts on intentional changes as well as recovery on documented repairs, splitting whole workbook histories before tuning.

## Reproduce the studies

The commands below require the local research, external labels, decoded workbook cache and clean-101 training provenance. The first study uses generated data only. Use fresh output paths. The second and third use the frozen algorithm and paired inputs. The last two commands select and score the other public layouts. The selection stays local. Only aggregate reports enter Git.

```
python -m tools.study_reconcile --out outputs/recheck/totals
python -m tools.study_consolidation --out outputs/recheck/consolidation.json
python -m tools.real_reference_study --out outputs/recheck/public.json
python -m tools.study_rollups --out outputs/recheck/rollups.json
python -m tools.reference_transfer --prepare --selection outputs/recheck/selection.json
python -m tools.reference_transfer --selection outputs/recheck/selection.json --out outputs/recheck/transfer.json
```
