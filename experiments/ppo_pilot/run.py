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
PENALTIES = {"control": 0, "fourth_penalty": -100}


def train_arm(arm_dir, penalty, env):
    arm_dir.mkdir()
    command = [
        sys.executable, str(HERE / "train.py"),
        "env=no_red_4p", "round_mode=half", f"order_points=[0,0,0,{penalty}]",
        "seed=0", "num_envs=2", "num_steps=256", "minibatch_size=128",
        f"num_updates={UPDATE_COUNT}", "log_interval=1",
    ]
    terminals = 0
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
                        terminals += int(metrics["terminals"])
                        updates += 1
                        if not all(math.isfinite(v) for v in metrics.values()):
                            raise RuntimeError(f"Non-finite training metrics: {metrics}")
            except BaseException:
                process.kill()
                raise
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)
    if updates != UPDATE_COUNT or terminals == 0 or not (arm_dir / CHECKPOINT).is_file():
        raise RuntimeError(f"Incomplete training, missing checkpoint or no terminal: {arm_dir.name}")
    return terminals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the run.")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = {
        **os.environ, "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2", "PYTHONUNBUFFERED": "1",
    }
    env.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
    terminals = {}
    for arm, penalty in PENALTIES.items():
        print(f"Training {arm}", flush=True)
        terminals[arm] = train_arm(out / arm, penalty, env)
    subprocess.run(
        [sys.executable, str(HERE / "evaluate.py"), str(out)],
        env=env, check=True,
    )
    (out / "training_summary.json").write_text(json.dumps(terminals, indent=2) + "\n")


if __name__ == "__main__":
    main()
