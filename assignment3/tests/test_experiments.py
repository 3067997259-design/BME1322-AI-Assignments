"""Check metric definitions and the reset-to-B1 edge case on a tiny fake env."""
import unittest
from unittest.mock import patch
from assignment3.main import evaluate


class TinyEnv:
    actions = ['w']

    def __init__(self, seed):
        self.seed = seed
        self.steps = 0

    def reset(self):
        return 'B1' if self.seed % 2 == 0 else 'B3'

    def step(self, action):
        assert action == 'w'
        self.steps += 1
        if self.seed % 2 == 0:
            return 'B3', 1., True, {}
        if self.steps == 1:
            return 'B3', 1., False, {}
        return 'B1', -10., True, {}


class EvaluationTests(unittest.TestCase):
    def test_metrics_use_steps_and_episodes_with_correct_denominators(self):
        selected_states = []

        def policy(state):
            selected_states.append(state)
            return 'w'

        with patch('assignment3.main.environment_class', return_value=TinyEnv):
            result = evaluate(policy, 2, 10)
        self.assertEqual(result['episode_returns'], [1., -9.])
        self.assertEqual(result['mean_return'], -4.)
        self.assertEqual(result['total_steps'], 3)
        self.assertEqual(result['target_fraction'], 2/3)
        self.assertEqual(result['b1_termination_rate'], .5)
        self.assertEqual(result['mean_length'], 1.5)
        self.assertEqual(result['initial_b1_episodes'], 1)
        self.assertEqual(selected_states, ['B1', 'B3', 'B3'])


if __name__ == '__main__':
    unittest.main()
