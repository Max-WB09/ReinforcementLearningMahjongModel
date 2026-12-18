"""Run two matched CPU PPO arms and check the saved policies in a paired hanchan."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
UPDATE_COUNT = 6
CHECKPOINT = f"no_red_4p_{UPDATE_COUNT}.msgpack"
ARMS = ("baseline", "risk")


def train_arm(arm_dir, threshold, severe_penalty, fourth_penalty, env):
    arm_dir.mkdir()
    command = [
        sys.executable, str(HERE / "train.py"),
        "env=no_red_4p", "round_mode=half",
        f"severe_loss_threshold={threshold}", f"severe_penalty={severe_penalty}",
        f"fourth_penalty={fourth_penalty}",
        "seed=0", "num_envs=2", "num_steps=256", "minibatch_size=128",
        f"num_updates={UPDATE_COUNT}", "log_interval=1",
    ]
    totals = {"terminals": 0, "hands": 0, "severe_events": 0}
    updates = 0
    with (arm_dir / "training.log").open("w") as log:
        process = subprocess.Popen(
            command, cwd=arm_dir, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True,
        )
        with process:
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    if line.startswith("update "):
                        fields = line.split(" h  ", 1)[1].split()
                        metrics = dict(zip(fields[::2], map(float, fields[1::2])))
                        for name in totals:
                            totals[name] += int(metrics[name])
                        updates += 1
                        if not all(math.isfinite(v) for v in metrics.values()):
                            raise RuntimeError(f"Non-finite training metrics: {metrics}")
            except BaseException:
                process.kill()
                raise
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)
    if updates != UPDATE_COUNT or totals["terminals"] == 0 or not (arm_dir / CHECKPOINT).is_file():
        raise RuntimeError(f"Incomplete training, missing checkpoint or no terminal: {arm_dir.name}")
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the run.")
    parser.add_argument("--severe-loss-threshold", type=int, default=-80,
                        help="Negative threshold in hundreds of points (inclusive).")
    parser.add_argument("--severe-penalty", type=int, default=20)
    parser.add_argument("--fourth-penalty", type=int, default=100)
    args = parser.parse_args()
    if args.severe_loss_threshold >= 0 or min(args.severe_penalty, args.fourth_penalty) <= 0:
        parser.error("the threshold must be negative and both risk penalties positive")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = {
        **os.environ, "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2", "PYTHONUNBUFFERED": "1",
    }
    env.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
    summaries = {}
    for arm in ARMS:
        print(f"Training {arm}", flush=True)
        severe, fourth = (args.severe_penalty, args.fourth_penalty) if arm == "risk" else (0, 0)
        totals = train_arm(out / arm, args.severe_loss_threshold, severe, fourth, env)
        summaries[arm] = {
            **totals, "severe_loss_threshold": args.severe_loss_threshold,
            "severe_penalty": severe, "fourth_penalty": fourth,
        }
    (out / "training_summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    subprocess.run(
        [sys.executable, str(HERE / "evaluate.py"), str(out)],
        env=env, check=True,
    )


if __name__ == "__main__":
    main()
