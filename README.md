# MFE411TC Case 2: which grinding records should be reviewed first?

Each row in the course CSV contains process measurements and a label, Y. The experiment uses the given labels to check a review list. The precise operational definition of Y=1 is undocumented in the CSV. See [中文版](README.zh-CN.md) for a Chinese guide.

## Run in PyCharm

Open the extracted **Case2_Lab_源码包** folder as a project. Under **Settings → Python → Interpreter**, select an interpreter with the packages in requirements.txt installed. The authorised CSV should be available as data/Cut.csv. Select **Case 2 - Reproduce results** in the run menu and press Run. The console prints the counts, and the CSV and JSON appear in results_local/.

If the shared run configuration does not appear, create a Python configuration with script src/run_analysis.py, working directory set to the project folder, and parameters --input data/Cut.csv --output results_local.

## Run this experiment

Tested with Python 3.14.6 and the packages in requirements.txt. Obtain the authorised course CSV and put it in a local `data/` folder as `Cut.csv`.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python src/run_analysis.py --input data/Cut.csv --output results_local
python src/plot_results.py --results results_local/results.json --output figures_local
```

To render the Chinese figures, append `--language zh --fontfile /path/to/chinese-font.ttf` to the plot command.

## What the code does

1. Keep the first copy of each complete row. The cross-set overlap check compares the raw and deduplicated data using the same random split procedure.
2. Use logistic regression to rank records using all process variables, only the four disc counters, or all variables except those counters. Training data alone determine scaling and fitted weights.
3. For each test, review the highest-scoring quarter. Both tests have 512 rows, so the list always contains 128 rows. Count how many actual labels are 1. Uniform random selection gives a comparison value equal to the review budget times test prevalence.
4. Compare the random test with a separate refit on the first 80% of unique rows and a test on the final 20%. A secondary 0.50 cutoff shows how a fixed score boundary changes list size. File order is not an observed production timeline.

The random test finds 121, 117 and 76 records labelled 1 with all inputs, counts only and without counts, respectively. Among the file-end rows it finds 120, 128 and 128. The JSON records splits, model weights and aggregate results. The CSV is a compact comparison table. The scripts store neither the input CSV nor any row-level predictions. Keep the course data and scenario files in authorised local storage.
