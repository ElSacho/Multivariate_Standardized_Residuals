"""Reproduce the experiments, tables and figures of the paper.

    python prepare_data.py                                  # download and preprocess the data
    python reproduce.py smoke                               # check the whole pipeline (a few minutes)
    python reproduce.py run full_revealed casp 0            # one run (experiment, dataset, seed)
    python reproduce.py run-all --jobs 4                    # every run, 4 in parallel
    python reproduce.py slurm --cpus 8 --time 12:00:00      # or: a SLURM job array with every run
    python reproduce.py tables figures                      # outputs of the paper

Each run writes experiments/results/EXPERIMENT/DATASET/seed_SEED.json, and is skipped if this file
exists (use --force to run it again). Tables and figures are written to experiments/output/.
"""

import argparse
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from experiments import config  # noqa: E402

ENV = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")]))}
EXPERIMENT_NAMES = ["full_revealed", "missing", "projection", "synthetic"]


def jobs(experiments):
    out = []
    for experiment in experiments:
        datasets = config.SYNTHETIC["noises"] if experiment == "synthetic" else list(config.DATASETS)
        out += [(experiment, d, s) for d in datasets for s in config.SEEDS]
    return out


def command(job, threads=None, force=False):
    cmd = [sys.executable, "-m", "experiments.run", *map(str, job)]
    if threads:
        cmd += ["--threads", str(threads)]
    if force:
        cmd.append("--force")
    return cmd


def run_all(args):
    from experiments.run import result_path

    todo = [j for j in jobs(args.experiments) if args.force or not result_path(*j).exists()]
    print(f"{len(todo)} runs to do")
    logs = ROOT / "experiments" / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    def work(job):
        log = logs / f"{'_'.join(map(str, job))}.log"
        with open(log, "w") as f:
            code = subprocess.call(command(job, args.threads, args.force), cwd=ROOT, stdout=f,
                                   stderr=subprocess.STDOUT, env=ENV)
        print(f"{'done' if code == 0 else 'FAILED'}: {' '.join(map(str, job))} (log: {log})", flush=True)
        return code

    with ThreadPoolExecutor(args.jobs) as pool:
        failed = sum(code != 0 for code in pool.map(work, todo))
    if failed:
        sys.exit(f"{failed} runs failed")


def slurm(args):
    """Writes a job array: one task per run."""
    folder = ROOT / "experiments" / "slurm"
    folder.mkdir(parents=True, exist_ok=True)
    job_list = jobs(args.experiments)
    (folder / "jobs.txt").write_text("\n".join(" ".join(map(str, j)) for j in job_list) + "\n")
    script = folder / "array.sh"
    partition = f"#SBATCH --partition={args.partition}\n" if args.partition else ""
    script.write_text(f"""#!/bin/bash
#SBATCH --job-name=mvsr
#SBATCH --array=1-{len(job_list)}
#SBATCH --cpus-per-task={args.cpus}
#SBATCH --mem={args.mem}
#SBATCH --time={args.time}
#SBATCH --output={folder}/logs/%A_%a.out
{partition}
# One run of the experiments per task: line $SLURM_ARRAY_TASK_ID of jobs.txt.
# Activate the Python environment of the experiments before submitting (or here).
cd {shlex.quote(str(ROOT))}
export PYTHONPATH={shlex.quote(str(ROOT / 'src'))}${{PYTHONPATH:+:$PYTHONPATH}}
JOB=$(sed -n "${{SLURM_ARRAY_TASK_ID}}p" {shlex.quote(str(folder / 'jobs.txt'))})
{shlex.quote(sys.executable)} -m experiments.run $JOB --threads {args.cpus}
""")
    (folder / "logs").mkdir(exist_ok=True)
    print(f"wrote {script} ({len(job_list)} tasks); submit with: sbatch {script}")


def smoke(args):
    """Every experiment on small data with a few epochs, then the tables and figures."""
    config.enable_smoke()
    from experiments import figures, illustrations, run, tables

    for job in [("full_revealed", "rf1", 0), ("full_revealed", "casp", 0), ("full_revealed", "casp", 1),
                ("missing", "casp", 0), ("projection", "house", 0), ("synthetic", "gaussian", 0)]:
        run.run(*job, force=True)
    smoke_dir = ROOT / "experiments" / "smoke"
    tables.main(results_dir=smoke_dir, output_dir=smoke_dir / "output")
    figures.main(results_dir=smoke_dir, output_dir=smoke_dir / "output")
    illustrations.main(output_dir=smoke_dir / "output")
    print(f"Smoke test passed: outputs in {smoke_dir / 'output'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="one run")
    p.add_argument("experiment", choices=EXPERIMENT_NAMES)
    p.add_argument("dataset")
    p.add_argument("seed", type=int)
    p.add_argument("--force", action="store_true")
    p.add_argument("--threads", type=int)
    for name, helptext in (("run-all", "every run, locally"), ("slurm", "write a SLURM job array")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--experiments", nargs="+", default=EXPERIMENT_NAMES, choices=EXPERIMENT_NAMES)
        if name == "run-all":
            p.add_argument("--jobs", type=int, default=1, help="runs in parallel")
            p.add_argument("--threads", type=int, help="CPU threads per run")
            p.add_argument("--force", action="store_true")
        else:
            p.add_argument("--cpus", type=int, default=8)
            p.add_argument("--mem", default="16G")
            p.add_argument("--time", default="24:00:00")
            p.add_argument("--partition")
    sub.add_parser("smoke", help="check the pipeline end to end on tiny settings")
    sub.add_parser("tables", help="write the tables of the paper")
    sub.add_parser("figures", help="write the figures of the paper")
    args, rest = parser.parse_known_args()

    commands = [args.command] + [c for c in rest if c in ("tables", "figures")]
    for c in commands:
        if c == "run":
            from experiments.run import run
            import torch

            if args.threads:
                torch.set_num_threads(args.threads)
            run(args.experiment, args.dataset, args.seed, force=args.force)
        elif c == "run-all":
            run_all(args)
        elif c == "slurm":
            slurm(args)
        elif c == "smoke":
            smoke(args)
        elif c == "tables":
            from experiments import tables

            tables.main()
        elif c == "figures":
            from experiments import figures, illustrations

            figures.main()
            illustrations.main()


if __name__ == "__main__":
    main()
