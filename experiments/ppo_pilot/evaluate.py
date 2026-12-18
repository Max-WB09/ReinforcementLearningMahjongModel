"""Reload two frozen PPO policies and compare them on a held-out opening seed."""

import argparse
import json
from pathlib import Path

from flax import serialization
import jax
import jax.numpy as jnp
import mahjax
import numpy as np

from feature import features
from network import ActorCritic
from run import CHECKPOINT, PENALTIES

SEED = 1729
FOCAL = 0
MAX_ACTIONS = 3000


def evaluate(run_dir):
    control_env, penalty_env = (
        mahjax.make("no_red_4p", round_mode="half", order_points=[0, 0, 0, penalty])
        for penalty in PENALTIES.values()
    )
    network = ActorCritic(control_env.num_actions)
    key = jax.random.PRNGKey(SEED)
    initial = control_env.init(key)
    template = network.init(key, features(control_env.observe(initial))[None])
    control, penalty = (
        serialization.from_bytes(template, (run_dir / arm / CHECKPOINT).read_bytes())
        for arm in PENALTIES
    )
    for policy in (control, penalty):
        if not all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(policy)):
            raise RuntimeError("Non-finite checkpoint")
    if all(np.array_equal(x, y) for x, y in zip(jax.tree.leaves(control), jax.tree.leaves(penalty))):
        raise RuntimeError("Pilot checkpoints are identical")

    @jax.jit
    def decide(params, state, choice_key):
        logits, _ = network.apply(params, features(control_env.observe(state))[None])
        return jax.random.categorical(
            choice_key, jnp.where(state.legal_action_mask, logits[0], -1e9)
        ).astype(jnp.int32)

    step = jax.jit(control_env.step)
    step_penalty = jax.jit(penalty_env.step)
    results = {}
    terminal_delta = None
    for arm, focal_policy in zip(PENALTIES, (control, penalty)):
        state = initial
        replay = penalty_env.init(key) if arm == "control" else None
        seat_actions = [0] * 4
        for actions in range(1, MAX_ACTIONS + 1):
            seat = int(state.current_player)
            choice_key = jax.random.fold_in(jax.random.fold_in(key, seat), seat_actions[seat])
            seat_actions[seat] += 1
            step_key = jax.random.fold_in(jax.random.fold_in(key, 4), actions)
            action = decide(focal_policy if seat == FOCAL else control, state, choice_key)
            if not bool(state.legal_action_mask[action]):
                raise RuntimeError("Policy selected an illegal action")
            state = step(state, action, step_key)
            ended = bool(state.terminated)
            if bool(state.truncated):
                raise RuntimeError("Truncated match cannot be ranked")
            if replay is not None:
                replay = step_penalty(replay, action, step_key)
                if bool(replay.terminated) != ended:
                    raise RuntimeError("Placement penalty changed when the game ended")
                delta = np.asarray(replay.rewards - state.rewards)
                if not ended:
                    np.testing.assert_array_equal(delta, np.zeros(4))
            if ended:
                score = np.asarray(state.round_state.score)
                winds = np.asarray(state.round_state.init_wind)
                order = np.lexsort((winds, -score))
                ranks = np.argsort(order) + 1
                if replay is not None:
                    expected = np.zeros(4)
                    expected[order[-1]] = PENALTIES["fourth_penalty"]
                    np.testing.assert_array_equal(delta, expected)
                    terminal_delta = delta.astype(int).tolist()
                results[arm] = {
                    "actions": actions, "scores_in_hundreds": score.tolist(),
                    "initial_winds": winds.tolist(), "ranks_by_seat": ranks.tolist(),
                }
                break
        else:
            raise RuntimeError(f"{arm} did not finish within the action cap")
    return {
        "seed": SEED, "focal_seat": FOCAL, "matches": results,
        "control_replay_terminal_delta_in_hundreds": terminal_delta,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    directory = parser.parse_args().run_dir
    report = json.dumps(evaluate(directory), indent=2) + "\n"
    (directory / "evaluation.json").write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
