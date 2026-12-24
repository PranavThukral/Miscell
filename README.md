# Miscell

![All 3,264 connections in the network, green for positive and red for negative](docs/cover.jpg)

Miscell is a small neural network trained inside Excel to catch small calculation mistakes in other spreadsheets. Excel formulas actually run the network, then work out the error and calculate every one of its 3,297 parameter updates.

Python then uses the saved weights to score the cells in your workbook, and you get a ranked list of the suspicious ones.

The [project page](https://www.pranavthukral.com/projects/miscell) has a video and walks through the architecture.

## Try it

You can check a spreadsheet in your browser on the [project page](https://www.pranavthukral.com/projects/miscell), without installing anything. It runs this same Python there, so the file never leaves your computer.

To run it yourself, you'll need Python 3.11 or newer.

```
git clone https://github.com/PranavThukral/Miscell.git
cd Miscell
python -m pip install -e .
python -m miscell serve
```

The last command starts the app on your own computer. While it's running, open [http://127.0.0.1:8765](http://127.0.0.1:8765/) and upload your own `.xlsx` file, up to 20 MB.

Miscell reads formulas without running them. A high score means a cell is worth checking, not that it's definitely wrong.

## How it works

Miscell has two parts. Python reads each cell and describes it with 101 numbers, like whether it matches its neighbors, whether a total stops early, or whether someone typed a number where a formula should be. A neural network then turns those numbers into a score from 0 to 1. Anything above 0.483 gets flagged.

The network has 101 inputs, 32 neurons and one output:

```text
h = tanh(Wx + b)
p = sigmoid(v·h + c)
```

It learned inside a workbook, where each step of training is its own sheet. `Forward` runs the neurons, `Gradients` works out the error, and `Next` calculates the new weights. A script copies those back in and loads the next batch. One neuron is one formula:

```text
=TANH(SUMPRODUCT(Batch!C5:CZ5,Weights!B5:CY5))
```

It practiced with 10,544 spreadsheets that had injected mistakes, and then 41 with real ones.

There are two more networks to compare it with, and you can open all three in Excel:

| Network | What it asks |
|---|---|
| [Cell patterns](checkpoints/clean-101/Miscell.xlsx) (default) | Does this cell look unusual? |
| [Connected cells](checkpoints/contrast/Miscell.xlsx) | Does it fit its neighbors and the cells its formula connects to? |
| [Signs](checkpoints/operator/excel/Miscell.xlsx) | With the sign hidden, which one belongs here? |

## Results

I tested Miscell on real spreadsheets where people had already found the mistakes.

| Test set | Mistakes found | Cells it flagged |
|---|---:|---:|
| 14 spreadsheets checked by [researchers](https://github.com/YakZhang/Spreadsheet-Error-Dataset) | 842 of 1,028 (82%) | 1,183 |
| 29 spreadsheets from [Enron](https://doi.org/10.1109/VLHCC.2016.7739679) | 29 of 724 (4%) | 839 |

Most of the mistakes in the first set were numbers typed where a formula should be, and Miscell is good at those.

The Enron mistakes were found by its own employees. Most of the wrong formulas had been copied across whole blocks of cells, so they matched their neighbors and looked normal. A third set, from engineering students, had the same problem: Miscell found 5 of 4,992.

[RESEARCH.md](RESEARCH.md) has the full numbers.

## Command line

```
python -m miscell audit examples/OneError.xlsx --out outputs/one
```

This writes a JSON report and a highlighted copy of the workbook. Add `--profile graph` for Connected cells or `--profile operator` for Signs, and use a new output folder each time.

## More

- [REPRODUCE.md](REPRODUCE.md) has the data sources and training commands.
- To run the tests: `python -m pip install -e ".[test]"`, then `python -m pytest -q`.
- To build the ZIP: `python -m tools.package_showcase`.
- To build the version the project page runs: `python -m tools.package_browser checker.zip`.

## License

[MIT](LICENSE). The fonts have [their own license](miscell/web_assets/fonts/OFL.txt).
