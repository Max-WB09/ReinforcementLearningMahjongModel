from typing import NamedTuple
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from train import gae


class Samples(NamedTuple):
    done: jax.Array
    reward: jax.Array
    player: jax.Array
    value: jax.Array


class CreditTest(unittest.TestCase):
    def test_terminal_reward_goes_to_each_seat_without_crossing_reset(self):
        samples = Samples(
            jnp.array([False, True, False]),
            jnp.array([[0., 0., 0., 0.], [-.5, 1., 0., -.5], [0., 0., 0., 0.]]),
            jnp.array([0, 1, 0]),
            jnp.array([0., 0., .9]),
        )
        advantage, known = jax.jit(gae)(samples, .5)
        np.testing.assert_allclose(advantage, [-.5, 1., 0.])
        np.testing.assert_array_equal(known, [True, True, False])


if __name__ == "__main__":
    unittest.main()
