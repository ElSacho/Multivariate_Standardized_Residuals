"""LaTeX tables of the paper, written to experiments/output/tables/ from the result files.

Each file is the tabular environment of a table; the paper includes it with \\input, and keeps
the caption and the label. Run: python reproduce.py tables
"""

import math
from pathlib import Path

import numpy as np

from . import config
from .aggregate import load_runs, stat

# (key in the results, row label, decimals, scale, best: "min", "target" or None)
ROWS = [
    ("ert", "ERT [\\%]", 2, 100, "min"),
    ("wsc", "WSC", 2, 1, "target"),
    ("volume", "Volume", 2, 1, "min"),
    ("coverage", "Coverage", 2, 1, None),
    ("time_per_1000", "Time [s]", 2, 1, "min"),
]


def fmt(s, decimals, scale=1, style=""):
    """$mean_{se}$, N/A for a method without results, $\\infty$ for infinite volumes."""
    if s.missing:
        return "N/A"
    mean, se = s.mean * scale, s.se * scale
    if math.isinf(mean):
        return "$\\infty$"
    body = f"{mean:.{decimals}f}_{{{se:.{decimals}f}}}" if math.isfinite(se) else f"{mean:.{decimals}f}"
    if s.partial:
        body += "^{\\dagger}"
    if style == "best":
        body = f"\\mathbf{{{body}}}"
    elif style == "second":
        body = f"\\underline{{{body}}}"
    return f"${body}$"


def rank_styles(stats, best, target):
    """'best' and 'second' for the two best methods of a row."""
    if best is None:
        return {}
    keyed = {}
    for name, s in stats.items():
        if s.missing or not math.isfinite(s.mean):
            continue
        keyed[name] = abs(s.mean - target) if best == "target" else s.mean
    order = sorted(keyed, key=keyed.get)
    return {name: style for name, style in zip(order, ["best", "second"])}


def write(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    print(f"wrote {path}")


def method_table(runs, alpha, setting, methods, rows=ROWS, with_dim=True):
    """Rows of metrics per dataset, one column per method."""
    cols = "l l " + "c " * len(methods)
    head = "{\\begin{tabular}{c} Dataset \\\\ {\\small [output dim]} \\end{tabular}}" if with_dim else "Dataset"
    lines = [f"\\begin{{tabular}}{{{cols.strip()}}}", "\\hline",
             f"{head} & Metric & " + " & ".join(config.LABELS[m] for m in methods) + " \\\\", "\\hline"]
    for dataset in config.DATASETS:
        if dataset not in runs:
            continue
        r = runs[dataset]
        k = next(iter(r.values()))["output_dim"]
        label = config.DATASETS[dataset]["label"] + (f" [{k}]" if with_dim else "")
        for i, (key, name, decimals, scale, best) in enumerate(rows):
            stats = {m: stat(r, *([alpha, setting, m, key] if setting else [alpha, m, key])) for m in methods}
            styles = rank_styles(stats, best, 1 - alpha)
            first = f"\\multirow{{{len(rows)}}}{{*}}{{{{{label}}}}}" if i == 0 else ""
            cells = [fmt(stats[m], decimals, scale, styles.get(m, "")) for m in methods]
            lines.append(f"{first} & {name} & " + " & ".join(cells) + " \\\\")
        lines.append("\\hline")
    lines.append("\\end{tabular}")
    return lines


def missing_table(runs, alpha):
    lines = ["\\begin{tabular}{lcccc}", "\\hline",
             "Dataset & \\multicolumn{2}{c}{Missing completely at random} & \\multicolumn{2}{c}{10\\% extreme removed} \\\\",
             " & With missing & Full output & With missing & Full output \\\\ \\hline"]
    for dataset in config.DATASETS:
        if dataset not in runs:
            continue
        cells = []
        for mechanism in ("random", "extreme"):
            for key in ("coverage_missing", "coverage_full"):
                s = stat(runs[dataset], alpha, mechanism, key)
                cells.append("N/A" if s.missing else f"${100 * s.mean:.1f} \\pm {100 * s.se:.1f}$")
        lines.append(f"{config.DATASETS[dataset]['label']} & " + " & ".join(cells) + " \\\\ \\hline")
    lines.append("\\end{tabular}")
    return lines


def dataset_table():
    from .data import load

    lines = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule",
             "Dataset & \\shortstack{Number of \\\\ samples} & \\shortstack{Dimension \\\\ of feature} & "
             "\\shortstack{Dimension \\\\ of response} & \\shortstack{Number of \\\\ revealed outputs} \\\\",
             "\\midrule"]
    cites = {"bias": "cho2020comparative", "casp": "rana2013physicochemical", "house": "harlfoxem2016house",
             "taxi": "wang2023probabilistic"}
    for dataset, info in config.DATASETS.items():
        X, Y = load(dataset)
        cite = cites.get(dataset, "tsoumakas2011mulan")
        lines.append(f"{info['label']} \\citep{{{cite}}} & {len(X)} & {X.shape[1]} & {Y.shape[1]} & "
                     f"{len(info['revealed'])} \\\\ \\hline")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return lines


def hyperparameter_table():
    """The defaults of mvsr.StandardizedResiduals, read from its signature."""
    import inspect

    from mvsr import StandardizedResiduals

    d = {k: v.default for k, v in inspect.signature(StandardizedResiduals).parameters.items()}
    dropout = "none" if not d["dropout"] else str(d["dropout"])
    rows = [
        ("Width $h$", d["hidden_dim"]),
        ("Number of residual blocks $B$", d["n_blocks"]),
        ("Dropout", dropout),
        ("Optimizer", f"AdamW, learning rate ${latex_number(d['lr'])}$, weight decay ${latex_number(d['weight_decay'])}$"),
        ("Batch size", d["batch_size"]),
        ("Epochs", f"early stopping (patience {d['patience']}, at most {d['max_epochs']}), best validation epoch kept"),
        ("Covariance parameterization", "Cholesky if $k \\le 10$, low rank with $r = \\lceil\\sqrt{k}\\,\\rceil$ otherwise"),
    ]
    return (["\\begin{tabular}{@{}ll@{}}", "\\toprule", "Hyperparameter & Value \\\\", "\\midrule"]
            + [f"{a} & {b} \\\\" for a, b in rows] + ["\\bottomrule", "\\end{tabular}"])


def latex_number(x):
    exponent = int(math.floor(math.log10(abs(x))))
    mantissa = x / 10**exponent
    return f"10^{{{exponent}}}" if np.isclose(mantissa, 1) else f"{mantissa:g} \\times 10^{{{exponent}}}"


def main(results_dir=None, output_dir=None):
    out = Path(output_dir or config.OUTPUT_DIR) / "tables"
    full = load_runs("full_revealed", results_dir)
    projection = load_runs("projection", results_dir)
    missing = load_runs("missing", results_dir)
    for alpha in config.ALPHAS:
        if full:
            write(out / f"full_alpha{alpha}.tex", method_table(full, alpha, "full", config.METHODS))
            write(out / f"revealed_alpha{alpha}.tex", method_table(full, alpha, "revealed", config.METHODS))
        if projection:
            write(out / f"projection_alpha{alpha}.tex",
                  method_table(projection, alpha, None, ["ours", "ecm", "ot"], rows=ROWS[:4], with_dim=False))
        if missing:
            write(out / f"missing_alpha{alpha}.tex", missing_table(missing, alpha))
    write(out / "datasets.tex", dataset_table())
    write(out / "hyperparameters.tex", hyperparameter_table())


if __name__ == "__main__":
    main()
