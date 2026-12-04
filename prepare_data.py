"""Download the real datasets used in the paper and build the preprocessed files.

    python prepare_data.py                 # downloads into data/raw, writes data/processed_data*
    python prepare_data.py --check DIR     # also compares the arrays with a reference data folder

Every raw file is downloaded from its public source and checked against a SHA-256 checksum.
The preprocessing reproduces exactly the files used for the experiments of the paper:

* data/processed_data/<name>.npz       full and revealed outputs (experiments/run.py full_revealed)
* data/processed_data_3Dmin/<name>.npz missing outputs and projections (same data, but datasets
  with 2 outputs get a 3rd output column, see TARGETS below)

Each .npz file contains two arrays, X (features) and Y (outputs). Non-numeric columns are
dropped. Rows with a missing output (27 rows of Bias) are dropped. Missing features (Bias, rf1,
rf2) are kept as NaN: the experiments replace them by their mean on the training split. (The
first version of the paper imputed both with the mean over the whole dataset; --check compares
with its files outside the missing values.)
"""

import argparse
import hashlib
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff

# ----------------------------------------------------------------------------------------------
# Sources. "member" is the file to extract when the download is a zip archive.
# The checksum is that of the raw file used for the paper (or of the extracted member).
# ----------------------------------------------------------------------------------------------
SOURCES = {
    "Bias_correction_ucl.csv": dict(
        url="https://archive.ics.uci.edu/static/public/514/"
            "bias+correction+of+numerical+prediction+model+temperature+forecast.zip",
        member="Bias_correction_ucl.csv",
        sha256="c60150c3e0c80b7bbb9e96eed7458404e1745327899d4b351462987109cbf5ea",
        info="UCI Machine Learning Repository, dataset 514 (Cho et al., 2020). CC BY 4.0.",
    ),
    "CASP.csv": dict(
        url="https://archive.ics.uci.edu/static/public/265/"
            "physicochemical+properties+of+protein+tertiary+structure.zip",
        member="CASP.csv",
        sha256="4277cfcb4e91a181746cbc654f001b57951c9e6a80f4f795fdb5c807e0848f40",
        info="UCI Machine Learning Repository, dataset 265 (Rana, 2013). CC BY 4.0.",
    ),
    "house_sales.arff": dict(
        url="https://openml.org/data/v1/download/21578898/house_sales.arff",
        sha256="25817379c3f06c584ca61eb2413a8368af72fc5548848a0ceb9bb4a885e90401",
        info="King County house sales (Kaggle: harlfoxem/housesalesprediction), "
             "OpenML dataset 42092. CC0 public domain.",
    ),
    "rf1.arff": dict(
        url="https://openml.org/data/v1/download/21230440/rf1.arff",
        sha256="994f9e334811e040d2002e46d3ce06504e5d441249bf65448f53d6ea24b33cf0",
        info="Mulan multi-target regression (Spyromitros-Xioufis et al., 2016), OpenML 41483.",
    ),
    "rf2.arff": dict(
        url="https://openml.org/data/v1/download/21230441/rf2.arff",
        sha256="b2d841515a70bbfdd212bd8bd6d138280caa4b7fc2ab16d0e3f28cb6fc2b7145",
        info="Mulan multi-target regression (Spyromitros-Xioufis et al., 2016), OpenML 41484.",
    ),
    "scm1d.arff": dict(
        url="https://openml.org/data/v1/download/21230442/scm1d.arff",
        sha256="4def7af4a1da3e20b719513d6d7e581f8b743c3d5094f7def925d53ba8a86268",
        info="Mulan multi-target regression (Spyromitros-Xioufis et al., 2016), OpenML 41485.",
    ),
    "scm20d.arff": dict(
        url="https://openml.org/data/v1/download/21230443/scm20d.arff",
        sha256="2261a94bff5cfb617dbd2e7fd2c17d15d45135103a081917d1358c2ad13a4bd2",
        info="Mulan multi-target regression (Spyromitros-Xioufis et al., 2016), OpenML 41486.",
    ),
    "taxi.csv": dict(
        url="https://raw.githubusercontent.com/Vekteur/multi-output-conformal-regression/"
            "6d40a669492ef1c7860568315796a99a895d9548/data/wang/taxi.csv",
        sha256="7045c7f835fdf978a2f0e677ed2029ac17001b548c34ad95242ffacd9b101917",
        info="NYC taxi trips from Wang et al. (2023), as distributed with the benchmark of "
             "Dheur et al. (2025).",
    ),
}

# Outputs (Y) of each dataset. For processed_data_3Dmin, the datasets with 2 outputs get one
# more output column (the last numeric column before the targets, or "lat" for house).
TARGETS = {
    #  name     raw file                    2D targets                       3Dmin targets
    "biais":  ("Bias_correction_ucl.csv",  "Next_Tmax, Next_Tmin",          "+ Solar radiation"),
    "CASP":   ("CASP.csv",                 "F8, F9",                        "+ F7"),
    "house":  ("house_sales.arff",         "price, long",                   "+ lat"),
    "taxi":   ("taxi.csv",                 "dropoff_loc_lat, dropoff_loc_lonor (sic)", "+ pickup_time_of_day_cos"),
    "rf1":    ("rf1.arff",                 "last 8 columns",                "same"),
    "rf2":    ("rf2.arff",                 "last 8 columns",                "same"),
    "scm1d":  ("scm1d.arff",               "last 16 columns",               "same"),
    "scm20d": ("scm20d.arff",              "last 16 columns",               "same"),
}


# ----------------------------------------------------------------------------------------------
# Download
# ----------------------------------------------------------------------------------------------
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name, raw_dir, force=False):
    src = SOURCES[name]
    path = raw_dir / name
    if path.exists() and not force and sha256(path) == src["sha256"]:
        return path
    print(f"  downloading {name} ...")
    request = urllib.request.Request(src["url"], headers={"User-Agent": "prepare_data.py"})
    with urllib.request.urlopen(request) as response:
        payload = response.read()
    if "member" in src:
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            payload = z.read(src["member"])
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(payload)
    digest = sha256(tmp)
    if digest != src["sha256"]:
        tmp.unlink()
        sys.exit(f"Checksum mismatch for {name} downloaded from {src['url']}:\n"
                 f"  expected {src['sha256']}\n  got      {digest}\n"
                 "The source file has changed; the processed data would differ from the paper.")
    shutil.move(tmp, path)
    return path


# ----------------------------------------------------------------------------------------------
# Reading raw files
# ----------------------------------------------------------------------------------------------
def read_arff_numeric(path):
    data, _ = arff.loadarff(path)
    return pd.DataFrame(data)


def read_house(path):
    """OpenML's house_sales.arff has a STRING attribute (date), which scipy cannot read.
    Parse the @DATA section as CSV; the result equals the original Kaggle kc_house_data.csv."""
    text = Path(path).read_text()
    header, body = text.split("@DATA", 1)
    names = [line.split()[1] for line in header.splitlines() if line.upper().startswith("@ATTRIBUTE")]
    return pd.read_csv(io.StringIO(body.strip()), header=None, names=names,
                       quotechar="'", na_values="?")


# ----------------------------------------------------------------------------------------------
# Preprocessing (identical to the notebooks used to prepare the data of the paper)
# ----------------------------------------------------------------------------------------------
def drop_missing_outputs(X, Y):
    """Rows with a complete output, and the mask of these rows."""
    complete = ~np.isnan(Y.astype(np.float64)).any(axis=1)
    return X[complete], Y[complete], complete


def last_columns(df, n_targets, float32):
    df = df.select_dtypes(include=[np.number]) if float32 else df
    X, Y = df.iloc[:, :-n_targets].values, df.iloc[:, -n_targets:].values
    if float32:
        X, Y = X.astype(np.float32), Y.astype(np.float32)
    return X, Y


def build(name, raw_dir, three_outputs):
    k = 3 if three_outputs else 2
    if name in ("rf1", "rf2", "scm1d", "scm20d"):
        n_targets = 8 if name.startswith("rf") else 16
        X, Y = last_columns(read_arff_numeric(raw_dir / f"{name}.arff"), n_targets, float32=False)
    elif name == "house":
        df = read_house(raw_dir / "house_sales.arff").select_dtypes(include=[np.number])
        df = df.drop(columns=df.columns[0])  # id
        targets = ["price", "long", "lat"][:k]
        X = df.drop(columns=targets).values.astype(np.float32)
        Y = df[targets].values.astype(np.float32)
    else:
        X, Y = last_columns(pd.read_csv(raw_dir / TARGETS[name][0]), k, float32=True)
    return drop_missing_outputs(X, Y)


def compare(name, folder, X, Y, kept, ref_dir):
    ref_file = ref_dir / folder / f"{name}.npz"
    if not ref_file.exists():
        return f"no reference file {ref_file}"
    ref = np.load(ref_file)
    Xr, Yr = ref["X"], ref["Y"]
    note = ""
    if len(Yr) != len(kept):
        return "DIFFERENT from reference"
    if not kept.all():  # rows with missing outputs, now dropped
        Xr, Yr = Xr[kept], Yr[kept]
        note = f", {(~kept).sum()} rows with missing outputs dropped"
    observed = ~np.isnan(X)  # missing features are no longer imputed here
    same = (X.dtype == Xr.dtype and Y.dtype == Yr.dtype and np.array_equal(Y, Yr)
            and np.array_equal(X[observed], Xr[observed]))
    if not observed.all():
        note += f", {(~observed).sum()} missing features kept as NaN"
    return ("identical to reference" + note) if same else "DIFFERENT from reference"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=Path(__file__).resolve().parent / "data", type=Path,
                        help="output folder (default: data/ next to this script)")
    parser.add_argument("--check", type=Path, metavar="REF_DIR",
                        help="folder containing processed_data/ and processed_data_3Dmin/ to compare with")
    parser.add_argument("--force", action="store_true", help="download the raw files again")
    args = parser.parse_args()

    raw_dir = args.data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"Raw files -> {raw_dir}")
    for name in SOURCES:
        download(name, raw_dir, args.force)

    failures = 0
    for folder, three_outputs in (("processed_data", False), ("processed_data_3Dmin", True)):
        out_dir = args.data_dir / folder
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"Processed files -> {out_dir}")
        for name in TARGETS:
            X, Y, kept = build(name, raw_dir, three_outputs)
            np.savez(out_dir / f"{name}.npz", X=X, Y=Y)
            line = f"  {name:7s} X {str(X.shape):12s} Y {str(Y.shape):10s}"
            if args.check:
                result = compare(name, folder, X, Y, kept, args.check)
                failures += result.startswith("DIFFERENT")
                line += f"  {result}"
            print(line)
    if failures:
        sys.exit(f"{failures} file(s) differ from the reference data.")


if __name__ == "__main__":
    main()
