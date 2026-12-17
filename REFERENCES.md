# When a whole row points to the wrong sheet

A formula can be copied perfectly and still read the wrong cells. A local checker may give the wrong run a low score because all its neighbours agree. These experiments ask if other evidence inside the same workbook can locate the mistake. They leave the default audit and web model unchanged.

## Checking totals

The [first check](cellf/reconcile.py) compares row totals, column totals and the corner of a table. One axis must independently match the data. It needs trustworthy numeric results. On development seeds 50021 and 50022 it flagged none of the 659 original synthetic workbooks and found 106 repeated errors. The [study](checkpoints/reconciliation.json) shows zero recoveries among 513 cases missed by clean-101. Errors earlier in the calculation often affect both axes identically.

## Comparing parallel runs

The [broader check](cellf/consolidation.py) compares runs across the other axis. It looks for a missing or duplicated source sheet and for one reference that no longer lines up. The detector and the [generator](tools/consolidation_cases.py) were written separately. The detector then gained checks for mixed anchors, duplicated terms and blank sources, based on what the generator could produce. The test cases were generated after both were frozen at `120e809`. They represent a targeted synthetic task.

- In the [256 generated cases](checkpoints/consolidation.json), there were 192 mutated copies with 557 changed cells. The checker located 446 of those cells across 151 copies and flagged no unchanged cells. It detected 192 of 192 wrong addresses, 161 of 179 duplicated members and 93 of 186 omissions. A partial sum near a boundary can be intentional.
- On a separate mixed set of 305 repeated errors, it found 48 cases previously missed by clean-101, with no flags on those 305 clean originals. The combined check newly identified 119 of 305, up from 71. Neither caught a new repeated operator error in this exercise.
- Scoring the 14 familiar Zhang test books and all 109 external books added three unlisted flags on Zhang, 303 on Info1 and none on Enron Errors. There were no new listed hits. Inspection traced these 306 flags to five decisions on simple references. Three 101-cell runs came from one sheet with no annotations. Their references moved at regular intervals, which suggests deliberate layout. There were no verified corrections for these flags.

## Measuring transfer

The [first public-layout study](checkpoints/public-references.json) screened 1,500 distinct layouts reserved by the earlier split. It required at least three copies and a reference that could be shifted by one cell onto an existing number or formula across the run. There were 92 eligible layouts. The test shifted the same reference once in a single formula and once throughout its run. Selection used only the original workbook. Neither the original nor the resulting values were executed.

The main model newly detected 84 of 92 isolated edits and none of the 92 repeated edits. The broader check found 68 isolated and 17 repeated edits, with 1,092 pre-existing flags on 20 originals. Combining them detected 87 isolated edits and 17 repeated edits. The 87/92 result is conditional on an injected edit and comparison with an original. It does not measure precision. The combined detector already flagged 7,002 cells in the originals.

## Trying the narrower command

```
python -m cellf rollups target.xlsx --out outputs/rollup-review
```

The command writes a report and highlighted copy. It only considers unweighted additions of individual cells from at least two other sheets. It uses static rules, reads no cached results and changes no formulas. Eligible formulas still need comparable calculations elsewhere. A silent report provides no assurance that the workbook is correct.

This restriction was chosen after examining the unlisted flags. In the [retrospective comparison](checkpoints/rollups.json), the narrower check retained all 446 detections in the targeted generated set. It removed all 306 unlisted flags on the labeled books. On the 92 public layouts, it flagged no originals but detected just two isolated edits and zero repeated edits. The restriction excludes many common references. Keep it for investigating multi-sheet sums only.
