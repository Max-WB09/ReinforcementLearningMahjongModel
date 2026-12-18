# Derived from MahJax v0.4.1; see LICENSE and README.md. Modified for this pilot.
"""Train a no-red hanchan agent from scratch with PPO. One network plays all four seats.

    python train.py                                     # baseline with the original reward
    python train.py severe_penalty=20 fourth_penalty=100  # illustrative pilot penalties
"""

import time
from functools import partial
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax import serialization
from flax.training.train_state import TrainState
from omegaconf import OmegaConf
from pydantic import BaseModel, Field

import mahjax

from feature import features
from network import ActorCritic
from risk import ZERO_UMA, hand_event, shape_reward


class Config(BaseModel, extra="forbid"):
    env: Literal["no_red_4p"] = "no_red_4p"
    round_mode: Literal["half"] = "half"
    # Hundreds of points, as in MahJax. Both penalties are zero in the baseline.
    severe_loss_threshold: int = Field(default=-80, lt=0)
    severe_penalty: int = Field(default=0, ge=0)
    fourth_penalty: int = Field(default=0, ge=0)
    # Data of one update, on all GPUs together
    num_envs: int = 8192
    num_steps: int = 256
    minibatch_size: int = 8192
    # The learning rate and the entropy bonus change once, after update `switch_at`
    num_updates: int = 6000
    switch_at: int = 5000
    lr: float = 2e-4
    lr_final: float = 2e-5
    ent_coef: float = 0.05
    ent_coef_final: float = 0.01
    # PPO
    clip_eps: float = 0.2
    gae_lambda: float = 0.5  # for the advantages
    value_lambda: float = 0.8  # for the targets of the value
    value_coef: float = 0.5
    # Run
    seed: int = 0
    log_interval: int = 10
    save_interval: int = 500


cfg = Config(**OmegaConf.to_object(OmegaConf.from_cli())) if __name__ == "__main__" else Config()
env = mahjax.make(cfg.env, round_mode=cfg.round_mode, order_points=list(ZERO_UMA))
network = ActorCritic(env.num_actions)

NUM_GPUS = jax.local_device_count()
NUM_ENVS = cfg.num_envs // NUM_GPUS  # on each GPU
NUM_MINIBATCHES = cfg.num_envs * cfg.num_steps // cfg.minibatch_size
REWARD_SCALE = 320  # MahJax counts in hundreds of points: 1.0 is 32,000 points
BINS = jnp.linspace(-3, 3, network.num_bins)  # the value head is a distribution over these values


class RolloutState(NamedTuple):
    table: object
    opening_score: jax.Array


def step_table(previous, action, key):
    # Same split as upstream auto_reset. Read events before replacing terminal state.
    step_key, reset_key = jax.random.split(key)
    current = env.step(previous.table, action, step_key)
    event = hand_event(previous.table, current, previous.opening_score)
    reward, severe = shape_reward(
        current.rewards, event, threshold=cfg.severe_loss_threshold,
        severe_penalty=cfg.severe_penalty, fourth_penalty=cfg.fourth_penalty,
    )
    done = current.terminated | current.truncated
    reset = env.init(reset_key)
    opening_score = jnp.where(event.completed, current.round_state.score, previous.opening_score)
    table = jax.lax.cond(done, lambda: reset, lambda: current)
    opening_score = jnp.where(done, reset.round_state.score, opening_score)
    return RolloutState(table, opening_score), reward, done, event, severe


class Transition(NamedTuple):
    obs: dict  # from MahJax. features(obs) is 60 times larger, so we make it just before the network
    legal: jax.Array  # the legal actions
    player: jax.Array
    action: jax.Array
    log_prob: jax.Array
    value: jax.Array
    reward: jax.Array  # of all four players
    done: jax.Array  # terminal or truncated: do not bootstrap across a reset
    match_ended: jax.Array
    completed_hand: jax.Array
    severe_events: jax.Array


def log_policy(logits, legal):
    return jax.nn.log_softmax(jnp.where(legal, logits, -1e9))


def select(x, action):
    return jnp.take_along_axis(x, action[:, None], axis=1)[:, 0]


def rollout(params, state, key):
    """Plays num_steps actions in every game. Returns arrays of shape (num_steps, NUM_ENVS, ...)."""

    def step(state, key):
        action_key, env_key = jax.random.split(key)
        table = state.table
        obs = jax.vmap(env.observe)(table)
        logits, value_logits = network.apply(params, jax.vmap(features)(obs))
        log_probs = log_policy(logits, table.legal_action_mask)
        action = jax.random.categorical(action_key, log_probs)
        next_state, reward, done, event, severe = jax.vmap(step_table)(
            state, action, jax.random.split(env_key, NUM_ENVS)
        )
        return next_state, Transition(
            obs=obs,
            legal=table.legal_action_mask,
            player=table.current_player,
            action=action,
            log_prob=select(log_probs, action),
            value=(jax.nn.softmax(value_logits) * BINS).sum(axis=1),
            reward=reward / REWARD_SCALE,
            done=done,
            match_ended=event.terminal,
            completed_hand=event.completed,
            severe_events=severe.sum(axis=-1),
        )

    return jax.lax.scan(step, state, jax.random.split(key, cfg.num_steps))


def gae(t, gae_lambda):
    """The advantages of the actions in one game sequence, each player on its own. There is no discount.

    The second output is False for the last action of a player if its game goes on after the rollout:
    the result of this action is not known."""

    def step(carry, t):
        advantage, next_value, rewards, known = carry  # one entry per player
        advantage, next_value, rewards = [jnp.where(t.done, 0.0, x) for x in (advantage, next_value, rewards)]
        known = known | t.done
        rewards = rewards + t.reward
        delta = rewards[t.player] + next_value[t.player] - t.value
        new = jnp.where(known[t.player], delta + gae_lambda * advantage[t.player], 0.0)
        carry = (
            advantage.at[t.player].set(new),
            next_value.at[t.player].set(t.value),
            rewards.at[t.player].set(0.0),
            known.at[t.player].set(True),
        )
        return carry, (new, known[t.player])

    init = (jnp.zeros(4), jnp.zeros(4), jnp.zeros(4), jnp.zeros(4, bool))
    return jax.lax.scan(step, init, t, reverse=True)[1]


def value_loss_fn(value_logits, target):
    """Cross-entropy to a normal distribution around the target (HL-Gauss, Farebrother et al. 2024)."""
    width = BINS[1] - BINS[0]
    edges = jnp.append(BINS - width / 2, BINS[-1] + width / 2)
    target = jnp.clip(target, BINS[0], BINS[-1])
    probs = jnp.diff(jax.scipy.stats.norm.cdf(edges, target[:, None], 0.75 * width))
    probs = probs / probs.sum(axis=1, keepdims=True)
    return -(probs * jax.nn.log_softmax(value_logits)).sum(axis=1)


def loss_fn(params, minibatch, ent_coef):
    t, advantage, target, known = minibatch
    logits, value_logits = network.apply(params, jax.vmap(features)(t.obs))
    log_probs = log_policy(logits, t.legal)
    log_ratio = select(log_probs, t.action) - t.log_prob
    ratio = jnp.exp(log_ratio)
    clipped_ratio = jnp.clip(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps)
    metrics = {
        "policy_loss": -jnp.minimum(ratio * advantage, clipped_ratio * advantage),
        "value_loss": value_loss_fn(value_logits, target),
        "entropy": -(jnp.exp(log_probs) * log_probs).sum(axis=1),
        "kl": ratio - 1 - log_ratio,
    }
    metrics = {name: jnp.average(x, weights=known) for name, x in metrics.items()}
    loss = metrics["policy_loss"] - ent_coef * metrics["entropy"] + cfg.value_coef * metrics["value_loss"]
    return loss, metrics


def switch(first, final):
    return lambda step: jnp.where(step < cfg.switch_at * NUM_MINIBATCHES, first, final)


def update(train_state, t, key):
    """One pass over the data of a rollout, in random minibatches."""
    advantage, known = jax.vmap(gae, in_axes=(1, None), out_axes=1)(t, cfg.gae_lambda)
    target = t.value + jax.vmap(gae, in_axes=(1, None), out_axes=1)(t, cfg.value_lambda)[0]

    def mean(x):  # over the data of all GPUs
        return jax.lax.psum((x * known).sum(), "gpu") / jax.lax.psum(known.sum(), "gpu")

    explained_variance = 1 - mean((target - t.value) ** 2) / mean((target - mean(target)) ** 2)
    advantage = advantage - mean(advantage)
    advantage = advantage / (jnp.sqrt(mean(advantage**2)) + 1e-8)
    data = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), (t, advantage, target, known))

    def sgd_step(train_state, rows):
        minibatch = jax.tree.map(lambda x: x[rows], data)
        ent_coef = switch(cfg.ent_coef, cfg.ent_coef_final)(train_state.step)
        grads, metrics = jax.grad(loss_fn, has_aux=True)(train_state.params, minibatch, ent_coef)
        return train_state.apply_gradients(grads=jax.lax.pmean(grads, "gpu")), metrics

    rows = jax.random.permutation(key, cfg.num_steps * NUM_ENVS).reshape(NUM_MINIBATCHES, -1)
    train_state, metrics = jax.lax.scan(sgd_step, train_state, rows)
    metrics = jax.lax.pmean(jax.tree.map(jnp.mean, metrics), "gpu")
    return train_state, {**metrics, "explained_variance": explained_variance}


@partial(jax.pmap, axis_name="gpu")
def train_step(train_state, env_state, key):
    rollout_key, update_key = jax.random.split(key)
    env_state, t = rollout(train_state.params, env_state, rollout_key)
    train_state, metrics = update(train_state, t, update_key)
    metrics = {
        **metrics,
        "terminals": jax.lax.psum(t.match_ended.sum(), "gpu"),
        "hands": jax.lax.psum(t.completed_hand.sum(), "gpu"),
        "severe_events": jax.lax.psum(t.severe_events.sum(), "gpu"),
    }
    return train_state, env_state, metrics


def main():
    print(cfg)
    key, network_key, env_key = jax.random.split(jax.random.PRNGKey(cfg.seed), 3)
    table = jax.pmap(jax.vmap(env.init))(jax.random.split(env_key, (NUM_GPUS, NUM_ENVS)))
    env_state = RolloutState(table, table.round_state.score)
    params = network.init(network_key, features(env.observe(env.init(env_key)))[None])
    optimizer = optax.adamw(switch(cfg.lr, cfg.lr_final), eps=1e-5)
    train_state = TrainState.create(apply_fn=network.apply, params=params, tx=optimizer)
    train_state = jax.tree.map(lambda x: jnp.stack([x] * NUM_GPUS), train_state)  # a copy for each GPU

    start = time.time()
    for i in range(1, cfg.num_updates + 1):
        key, step_key = jax.random.split(key)
        train_state, env_state, metrics = train_step(train_state, env_state, jax.random.split(step_key, NUM_GPUS))
        if i % cfg.log_interval == 0:
            metrics = "  ".join(f"{name} {x[0]:.4f}" for name, x in metrics.items())
            print(f"update {i}  {(time.time() - start) / 3600:.2f} h  {metrics}", flush=True)
        if i % cfg.save_interval == 0 or i == cfg.num_updates:
            params = jax.device_get(jax.tree.map(lambda x: x[0], train_state.params))
            with open(f"{cfg.env}_{i}.msgpack", "wb") as f:
                f.write(serialization.to_bytes(params))


if __name__ == "__main__":
    main()
