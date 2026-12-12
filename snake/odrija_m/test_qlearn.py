import unittest
from dataclasses import replace

from qlearn import QLearner, state_key
from snake_env import SnakeEnv, basic_features


class QLearningTests(unittest.TestCase):
    def test_basic_key_uses_eleven_environment_features(self):
        view = SnakeEnv("karte_1", seed=42).view()
        self.assertEqual(len(basic_features(view)), 11)
        self.assertEqual(state_key(view, "basic"), "".join(map(str, basic_features(view))))

    def test_q_update_uses_bootstrap_only_for_nonterminal_step(self):
        env = SnakeEnv("karte_1", seed=42)
        current = env.view()
        next_view = replace(current, direction=(current.direction + 1) % 4)
        learner = QLearner(mode="basic", alpha=0.5, gamma=0.9, epsilon=0, seed=42)
        learner.values(current)[:] = [1.0, 2.0, 3.0]
        learner.values(next_view)[:] = [4.0, 5.0, 6.0]

        learner.update(current, 0, reward=2.0, next_view=next_view, done=False)
        self.assertAlmostEqual(learner.values(current)[0], 4.2)

        learner.values(current)[0] = 1.0
        learner.update(current, 0, reward=-10.0, next_view=next_view, done=True)
        self.assertAlmostEqual(learner.values(current)[0], -4.5)


if __name__ == "__main__":
    unittest.main()
