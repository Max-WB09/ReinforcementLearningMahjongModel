"""Evaluate frozen no-red PPO policies with raw hand outcomes and paired openings."""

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
from risk import ZERO_UMA, cvar_5_percent, hand_event
from run import ARMS, CHECKPOINT

MAX_ACTIONS = 3000


def evaluate(run_dir, seeds=(1729,), focal_seats=(0,)):
    env = mahjax.make("no_red_4p", round_mode="half", order_points=list(ZERO_UMA))
    network = ActorCritic(env.num_actions)
    template_key = jax.random.PRNGKey(0)
    template = network.init(template_key, features(env.observe(env.init(template_key)))[None])
    policies = {
        arm: serialization.from_bytes(template, (run_dir / arm / CHECKPOINT).read_bytes())
        for arm in ARMS
    }
    for params in policies.values():
        if not all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(params)):
            raise RuntimeError("Non-finite checkpoint")
    baseline = policies["baseline"]

    @jax.jit
    def decide(params, state, choice_key):
        logits, _ = network.apply(params, features(env.observe(state))[None])
        return jax.random.categorical(
            choice_key, jnp.where(state.legal_action_mask, logits[0], -1e9)
        ).astype(jnp.int32)

    @jax.jit
    def step(state, action, step_key, opening_score):
        new = env.step(state, action, step_key)
        return new, hand_event(state, new, opening_score)

    results = {}
    for arm, focal_policy in policies.items():
        matches = []
        deltas = []
        for seed in seeds:
            key = jax.random.PRNGKey(seed)
            initial = env.init(key)
            for focal in focal_seats:
                state = initial
                opening_score = initial.round_state.score
                seat_actions = [0] * 4
                match_deltas = []
                for actions in range(1, MAX_ACTIONS + 1):
                    seat = int(state.current_player)
                    choice_key = jax.random.fold_in(jax.random.fold_in(key, seat), seat_actions[seat])
                    seat_actions[seat] += 1
                    step_key = jax.random.fold_in(jax.random.fold_in(key, 4), actions)
                    action = decide(focal_policy if seat == focal else baseline, state, choice_key)
                    if not bool(state.legal_action_mask[action]):
                        raise RuntimeError("Policy selected an illegal action")
                    state, event = step(state, action, step_key, opening_score)
                    if bool(event.completed):
                        match_deltas.append(int(event.delta[focal]))
                        opening_score = state.round_state.score
                    if bool(event.terminal) or bool(state.terminated) or bool(state.truncated):
                        break
                match = {
                    "seed": seed, "focal_seat": focal, "actions": actions, "completed": bool(event.terminal),
                    "initial_winds": np.asarray(state.round_state.init_wind).tolist(),
                    "raw_hand_deltas_in_hundreds": match_deltas,
                }
                if match["completed"]:
                    scores = np.asarray(state.round_state.score)
                    order = np.lexsort((match["initial_winds"], -scores))
                    match["scores_in_hundreds"] = scores.tolist()
                    match["ranks_by_seat"] = (np.argsort(order) + 1).tolist()
                matches.append(match)
                deltas.extend(match_deltas)
        results[arm] = {
            "completed_hands": len(deltas),
            "completed_matches": sum(m["completed"] for m in matches),
            "cvar_5pct_in_hundreds": cvar_5_percent(deltas),
            "matches": matches,
        }
    return {"tail_fraction": 0.05, "opponents": "three frozen baselines", "arms": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1729])
    parser.add_argument("--focal-seats", type=int, nargs="+", choices=range(4), default=[0])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.focal_seats)) != len(args.focal_seats):
        parser.error("seeds and focal seats must not contain duplicates")
    if not all(1 <= seed <= 2**32 - 1 for seed in args.seeds):
        parser.error("evaluation seeds must be nonzero unsigned 32-bit integers (training uses 0)")
    report = json.dumps(evaluate(args.run_dir, args.seeds, args.focal_seats), indent=2) + "\n"
    (args.run_dir / "evaluation.json").write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
