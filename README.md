# Miscell

Miscell checks one Excel workbook for suspicious formulas and typed values. You get a ranked list of cells to review, the evidence for each flag and a highlighted copy. The original stays untouched. Excel calculated the training updates. Python reads your workbook and scores it locally using the saved weights.

## Start with one wrong sign

Open the [interactive lesson](miscell/web_assets/learn.html) in a browser. It works offline without an install. Try changing one formula, training a tiny neuron and moving a cutoff. Then follow an actual weight update in Excel. The lesson ends with a short reading list.

To run the reviewer from this repository, use Python 3.11 or newer.

```powershell
python -m pip install -e .
python -m miscell serve
```

Open [the local reviewer](http://127.0.0.1:8765/). Choose **One wrong sign**. H4 adds zero instead of subtracting it. Miscell finds H4 and also flags a legitimate total, G8. Choose **A whole column**. H4 now looks like its neighbors and slips through. Switch to **Cell patterns + operator prediction** and inspect H2 through H8. Open the highlighted copy and check that the formulas still add.

Use trusted `.xlsx` files up to 20 MiB. The web app removes temporary files after each request. It reads formulas without executing them. A high score is a reason to investigate. A blank report cannot certify correctness.

## Three questions, three trained networks

- [Cell patterns](checkpoints/clean-101/Miscell.xlsx) asks whether one cell looks unusual. This is the default. It learns how to combine 101 clues about formulas, numbers and layout.
- [Graph comparison](checkpoints/contrast/Miscell.xlsx) asks whether the cell fits its neighbors and the cells connected by formulas. It shows how sharing weights can add context, and why context alone may fail.
- [Operator prediction](checkpoints/operator/excel/Miscell.xlsx) hides the sign and asks which operation fits a copied calculation. It runs alongside Cell patterns. Its suggestions are listed separately.

On 14 familiar labeled workbooks the default found 842 of 1,028 errors and raised 341 other flags. That is 71.2% precision and 81.9% recall. One file supplied 537 hits. On independent Enron workbooks it found only 29 of 724 listed cells. The operator model added no flags on the three real labeled datasets. The [cell and graph study](RESEARCH.md) and [operator study](OPERATOR.md) explain the limits. The project has not demonstrated 90% real-world accuracy.

## Run from the terminal

```powershell
python -m miscell audit examples/OneError.xlsx --out outputs/one
python -m miscell audit examples/RepeatedError.xlsx --profile graph --out outputs/graph
python -m miscell audit examples/RepeatedError.xlsx --profile operator --out outputs/operator-review
```

Each audit writes a JSON report and a highlighted workbook. Choose fresh output paths for reruns. Both commands ignore old training outputs unless you explicitly pass a custom `--model` or `--operator-model`. Custom models pin the web reviewer to that selection.

## Package and research

Run `python -m tools.package_showcase` to build `dist/Miscell.zip`. Extract the folder and open **Start here.html**. The package includes just the local reviewer, the lesson, three sample files and the three trained networks with their Excel workbooks. The first installation of Python dependencies requires internet access. The [research archive](REPRODUCE.md) keeps the other checkpoints, data sources, experiments and reproduction commands. For tests, install `python -m pip install -e ".[test]"` and run `python -m pytest -q`.
