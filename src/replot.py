"""Redraw sweep plots from saved summary CSV files, without rerunning the sweep."""

import argparse
import csv
from pathlib import Path

from src.sweep_plot import plot_conditions, plot_summary


def parse_value(text):
    """Convert one CSV cell back to the type the sweep originally wrote."""
    if text == "":
        return None  # An empty hidden_target means no activity penalty.
    for convert in (int, float):
        try:
            return convert(text)
        except ValueError:
            pass
    return text  # Names such as the condition stay as text.


def read_summary(path):
    """Read a summary CSV into the list of dictionaries the plot functions expect."""
    with path.open(newline="", encoding="utf-8") as handle:
        return [{key: parse_value(value) for key, value in row.items()}
                for row in csv.DictReader(handle)]


def plot_path(csv_path):
    """Name the plot after the sweep, so x_summary.csv becomes x.png."""
    stem = csv_path.stem.removesuffix("_summary")
    return csv_path.with_name(stem + ".png")


def main():
    """Plot each summary CSV given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", type=Path, nargs="+",
                        help="summary CSV files written by src.sweep")
    args = parser.parse_args()
    for csv_path in args.summaries:
        summary = read_summary(csv_path)
        # Named-condition sweeps have a condition column and their own plot layout.
        if "condition" in summary[0]:
            plot_conditions(summary, plot_path(csv_path))
        else:
            plot_summary(summary, plot_path(csv_path))


if __name__ == "__main__":
    main()
