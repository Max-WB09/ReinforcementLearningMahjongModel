import unittest
from types import SimpleNamespace as S

import jax
import jax.numpy as jnp
import mahjax
import numpy as np

from risk import ZERO_UMA, cvar_5_percent, hand_event, shape_reward


def state(score, *, round=0, honba=0, ended=False, hand_over=False, truncated=False, sticks=0):
    return S(
        terminated=jnp.array(ended), truncated=jnp.array(truncated),
        constants=S(RIICHI_BET_SCORE=10),
        round_state=S(
            score=jnp.array(score), round=round, honba=honba,
            terminated_round=hand_over, kyotaku=jnp.array(sticks),
            init_wind=jnp.array([3, 0, 1, 2]),
        ),
    )


class RewardTest(unittest.TestCase):
    def test_severe_loss_is_inclusive_and_applied_only_when_hand_ends(self):
        opening = jnp.array([250] * 4)
        before = state([170, 280, 280, 270])
        unended = hand_event(state(opening), before, opening)
        ending = hand_event(before, state([170, 280, 280, 270], honba=1), opening)
        raw = jnp.array([0., 0., 0., 0.])
        unchanged, _ = shape_reward(raw, unended, threshold=-80, severe_penalty=20, fourth_penalty=100)
        shaped, severe = shape_reward(raw, ending, threshold=-80, severe_penalty=20, fourth_penalty=100)
        baseline, _ = shape_reward(raw, ending, threshold=-80, severe_penalty=0, fourth_penalty=0)
        np.testing.assert_array_equal(unchanged, raw)
        np.testing.assert_array_equal(baseline, raw)
        np.testing.assert_array_equal(shaped, [-20, 0, 0, 0])
        np.testing.assert_array_equal(severe, [True, False, False, False])

    def test_final_hand_excludes_pool_and_uses_winds_for_fourth(self):
        opening = jnp.array([330, 330, 329, 330])
        # Seat 2 has 350 before settlement; seats 0, 1 and 3 tie at 310.
        final = state([310, 310, 360, 310], ended=True, hand_over=True, sticks=1)
        event = hand_event(state(opening), final, opening)
        self.assertTrue(event.terminal)
        np.testing.assert_array_equal(event.delta, [-20, -20, 21, -20])
        self.assertEqual(int(event.fourth), 0)
        shaped, _ = shape_reward(jnp.zeros(4), event, threshold=-20, severe_penalty=7, fourth_penalty=100)
        np.testing.assert_array_equal(shaped, [-107, -7, 0, -7])

    def test_truncation_and_abnormal_terminal_do_not_create_hand_or_placement(self):
        opening = jnp.array([250] * 4)
        before = state(opening, round=2)
        for after in (state([1, 300, 300, 399], round=3, truncated=True),
                      state([1, 300, 300, 399], round=2, ended=True)):
            event = hand_event(before, after, opening)
            self.assertFalse(event.terminal)
            self.assertFalse(event.completed)
            shaped, _ = shape_reward(jnp.zeros(4), event, threshold=-10, severe_penalty=10, fourth_penalty=100)
            np.testing.assert_array_equal(shaped, np.zeros(4))

    def test_cvar5_handles_small_samples_ties_and_fractional_cutoffs(self):
        self.assertIsNone(cvar_5_percent([]))
        self.assertEqual(cvar_5_percent([1, -50, 2]), -50)
        self.assertEqual(cvar_5_percent([-100] + [-20] * 20 + [30] * 9), -220 / 3)
        self.assertEqual(cvar_5_percent([-100, -20, -20, *([30] * 37)]), -60)


class MahJaxHandBoundaryTest(unittest.TestCase):
    def test_auto_hand_deltas_match_confirm_mode_before_terminal_settlement(self):
        kw = dict(round_mode="half", order_points=list(ZERO_UMA))
        auto = mahjax.make("no_red_4p", **kw)
        confirm = mahjax.make("no_red_4p", round_end="confirm", **kw)
        key = jax.random.PRNGKey(1729)
        current = auto.init(key)
        opening = current.round_state.score

        @jax.jit
        def step(before, opening, key):
            a_key, s_key = jax.random.split(key)
            action = jax.random.categorical(a_key, jnp.where(before.legal_action_mask, 0., -1e9))
            after = auto.step(before, action, s_key)
            raw = confirm.step(before, action, s_key)
            event = hand_event(before, after, opening)
            raw_hand = raw.round_state
            old = before.round_state
            ended = raw_hand.terminated_round | (raw_hand.round != old.round) | (raw_hand.honba != old.honba)
            return after, event, ended, raw_hand.score - opening

        hands = repeated = 0
        for i in range(3000):
            previous = current
            current, event, ended, expected = step(previous, opening, jax.random.fold_in(key, i))
            self.assertEqual(bool(event.completed), bool(ended))
            if event.completed:
                np.testing.assert_array_equal(event.delta, expected)
                hands += 1
                repeated += int(
                    current.round_state.round == previous.round_state.round and not event.terminal
                )
                opening = current.round_state.score
            if event.terminal:
                break
        else:
            self.fail("reference match did not reach a true terminal")
        self.assertGreater(hands, 1)
        self.assertGreater(repeated, 0)


if __name__ == "__main__":
    unittest.main()
