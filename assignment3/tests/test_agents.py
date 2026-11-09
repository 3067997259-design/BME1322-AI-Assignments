"""Small analytic counterexamples, independent of the glucose simulator."""

import copy
import unittest

from assignment3.model_based import ModelBasedAgent
from assignment3.q_learning import QLearningAgent


class ModelTests(unittest.TestCase):
    def test_counts_reward_means_and_unseen_default(self):
        data = [[('x', 'a', 2., 'x', False), ('x', 'a', 4., 'y', True),
                 ('x', 'a', 6., 'y', True)]]
        original = copy.deepcopy(data)
        ag = ModelBasedAgent(['x', 'y'], ['a', 'b'])
        ag.learn_model(data)
        self.assertEqual(ag.get_transition('x', 'a'), {'x': 1/3, 'y': 2/3})
        self.assertEqual(ag.get_reward('x', 'a'), 4.)
        self.assertEqual(ag.get_transition('y', 'b'), {'x': .5, 'y': .5})
        self.assertEqual(ag.get_reward('y', 'b'), 0.)
        view = ag.get_transition('x', 'a')
        view['x'] = 99
        self.assertEqual(ag.get_transition('x', 'a')['x'], 1/3)
        self.assertEqual(data, original)

    def test_synchronous_scan_not_in_place(self):
        # y has reward 1; x only benefits on the SECOND scan.
        ag = ModelBasedAgent(['y', 'x'], ['a'], gamma=.5)
        ag.learn_model([[('y', 'a', 1., 'y', False), ('x', 'a', 0., 'y', False)]])
        ag.run_value_iteration(max_iterations=1)
        self.assertEqual((ag.get_value('y'), ag.get_value('x')), (1., 0.))
        ag.run_value_iteration(max_iterations=2)
        self.assertEqual((ag.get_value('y'), ag.get_value('x')), (1.5, .5))

    def test_fixed_point_and_literal_terminal_convention(self):
        ag = ModelBasedAgent(['x'], ['a'], gamma=.5)
        ag.learn_model([[('x', 'a', 1., 'x', True)]])
        ag.run_value_iteration(theta=1e-10)
        self.assertAlmostEqual(ag.get_value('x'), 2., places=8)
        self.assertTrue(ag.converged)
        self.assertLess(ag.deltas[-1], 1e-10)

    def test_fit_replaces_previous_dataset(self):
        ag = ModelBasedAgent(['x'], ['a'])
        ag.learn_model([[('x', 'a', 3., 'x', False)]])
        ag.learn_model([[('x', 'a', 7., 'x', False)]])
        self.assertEqual(ag.get_reward('x', 'a'), 7.)
        self.assertEqual(ag.counts[('x', 'a')], 1)

    def test_course_tie_order(self):
        ag = ModelBasedAgent(['x'], ['i2', 'g', 'w', 'i1'])
        self.assertEqual(ag.get_policy('x'), 'w')


class QTests(unittest.TestCase):
    def test_nonterminal_then_terminal_update(self):
        ag = QLearningAgent(['x', 'y'], ['a', 'b'], gamma=.9, alpha=.5)
        ag.update('y', 'b', 4., 'x', True)  # Q(y,b)=2
        ag.update('x', 'a', 1., 'y', False)  # .5*(1+.9*2)=1.4
        self.assertAlmostEqual(ag.get_q_value('x', 'a'), 1.4)
        ag.update('x', 'a', -10., 'y', True)  # no bootstrap from y
        self.assertAlmostEqual(ag.get_q_value('x', 'a'), -4.3)

    def test_offline_order_one_pass_no_action_selection(self):
        data = [[('x', 'a', 2., 'x', True)], [('x', 'a', 4., 'x', True)]]
        ag = QLearningAgent(['x'], ['a'], seed=7)
        before = ag.rng.getstate()
        ag.select_action = lambda *_: self.fail('offline learn sampled an action')
        ag.learn(data, mode='decay')
        self.assertEqual(ag.get_q_value('x', 'a'), 2.5)
        self.assertEqual(ag.update_count, 2)
        self.assertEqual(ag.epsilon, .3)
        self.assertEqual(ag.rng.getstate(), before)

    def test_done_does_not_read_next_state(self):
        ag = QLearningAgent(['x'], ['a'])
        ag.update('x', 'a', 6., 'unlisted-terminal', True)
        self.assertEqual(ag.get_q_value('x', 'a'), 3.)

    def test_ties_and_episode_decay_floor(self):
        ag = QLearningAgent(['x'], ['i2', 'g', 'w', 'i1'])
        self.assertEqual(ag.get_policy('x'), 'w')
        ag.decay_exploration()
        self.assertEqual(ag.epsilon, .3 * .995)
        for _ in range(2000):
            ag.decay_exploration()
        self.assertEqual(ag.epsilon, .05)


if __name__ == '__main__':
    unittest.main()
