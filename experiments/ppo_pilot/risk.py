"""Read unshaped kyoku outcomes and shape PPO rewards for MahJax 0.4.1."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

ZERO_UMA = (0, 0, 0, 0)


class HandEvent(NamedTuple):
    completed: jax.Array
    terminal: jax.Array
    delta: jax.Array
    fourth: jax.Array


def hand_event(previous, current, opening_score):
    """Called on a legal step of auto-mode hanchan, before resetting the table.

    On mid-match endings v0.4.1 immediately deals the next hand, carrying the
    closing score and advancing either round number or honba (dealer repeat).
    Terminal scores include settlement of leftover riichi deposits, which is
    a match adjustment, not part of the final hand. Uma must be zero.
    """
    old, new = previous.round_state, current.round_state
    terminal = current.terminated & new.terminated_round & ~current.truncated
    advanced = (old.round != new.round) | (old.honba != new.honba)
    completed = terminal | (advanced & ~current.terminated & ~current.truncated)
    order = jnp.lexsort((new.init_wind, -new.score))
    carried_deposits = current.constants.RIICHI_BET_SCORE * new.kyotaku.astype(jnp.int32)
    hand_score = new.score.at[order[0]].add(jnp.where(terminal, -carried_deposits, 0))
    return HandEvent(completed, terminal, jnp.where(completed, hand_score - opening_score, 0), order[-1])


def shape_reward(raw, event, *, threshold, severe_penalty, fourth_penalty):
    severe = event.completed & (event.delta <= threshold)
    last = event.terminal & (jnp.arange(raw.size) == event.fourth)
    return raw - severe_penalty * severe - fourth_penalty * last, severe


def cvar_5_percent(deltas):
    """Lower empirical CVaR; only the needed weight of the cutoff hand counts."""
    ordered = sorted(deltas)
    if not ordered:
        return None
    whole, remainder = divmod(len(ordered), 20)
    weighted_sum = 20 * sum(ordered[:whole])
    if remainder:
        weighted_sum += remainder * ordered[whole]
    return weighted_sum / len(ordered)
