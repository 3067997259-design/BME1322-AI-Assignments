"""Part A: empirical model and synchronous value iteration (standard library).

The Bellman backup follows assignment section 3.1 literally: R + gamma P V.
In particular, it does not silently impose V(B1)=0 or mask terminal samples.
See report.md for the distinction from the episodic Q-Learning target.
"""

import math


class ModelBasedAgent:
    def __init__(self, states, actions, gamma: float = 0.9, seed=None):
        self.states = list(states)
        self.actions = list(actions)
        if not self.states or len(set(self.states)) != len(self.states):
            raise ValueError("states must be nonempty and unique")
        if not self.actions or len(set(self.actions)) != len(self.actions):
            raise ValueError("actions must be nonempty and unique")
        if not 0.0 <= gamma < 1.0:
            raise ValueError("gamma must be in [0, 1)")
        self.gamma = float(gamma)
        self.seed = seed
        # Course tie order, followed by any generic actions in caller order.
        self._action_order = [a for a in ("w", "g", "i1", "i2") if a in self.actions]
        self._action_order += [a for a in self.actions if a not in self._action_order]
        self._reset_model()

    def _reset_model(self):
        self.counts = {(s, a): 0 for s in self.states for a in self.actions}
        self.transition_counts = {
            (s, a): {ns: 0 for ns in self.states}
            for s in self.states for a in self.actions
        }
        self.reward_sums = dict.fromkeys(self.counts, 0.0)
        uniform = 1.0 / len(self.states)
        self.transitions = {
            key: dict.fromkeys(self.states, uniform) for key in self.counts
        }
        self.rewards = dict.fromkeys(self.counts, 0.0)
        self.values = dict.fromkeys(self.states, 0.0)
        self.iterations = 0
        self.deltas = []
        self.converged = False

    def learn_model(self, episodes: list):
        """Fit counts/means from this dataset, replacing any previous model."""
        self._reset_model()
        for episode in episodes:
            for state, action, reward, next_state, done in episode:
                key = (state, action)
                self.counts[key] += 1
                self.transition_counts[key][next_state] += 1
                self.reward_sums[key] += float(reward)
        for key, count in self.counts.items():
            if count:
                self.transitions[key] = {
                    ns: n / count for ns, n in self.transition_counts[key].items()
                }
                self.rewards[key] = self.reward_sums[key] / count

    def _q_value(self, state, action, values):
        key = (state, action)
        future = sum(p * values[ns] for ns, p in self.transitions[key].items())
        return self.rewards[key] + self.gamma * future

    def run_value_iteration(self, theta: float = 1e-4, max_iterations: int = 1000):
        if not math.isfinite(theta) or theta <= 0:
            raise ValueError("theta must be positive and finite")
        if not isinstance(max_iterations, int) or max_iterations < 0:
            raise ValueError("max_iterations must be a nonnegative integer")
        self.values = dict.fromkeys(self.states, 0.0)
        self.iterations = 0
        self.deltas = []
        self.converged = False
        for iteration in range(max_iterations):
            old_values = self.values
            # Build a separate table: every state reads the SAME old scan.
            new_values = {
                s: max(self._q_value(s, a, old_values) for a in self.actions)
                for s in self.states
            }
            delta = max(abs(new_values[s] - old_values[s]) for s in self.states)
            self.values = new_values
            self.iterations = iteration + 1
            self.deltas.append(delta)
            if delta < theta:
                self.converged = True
                break

    def get_transition(self, state, action) -> dict:
        return dict(self.transitions[(state, action)])

    def get_reward(self, state, action) -> float:
        return float(self.rewards[(state, action)])

    def get_value(self, state) -> float:
        return float(self.values[state])

    def get_policy(self, state):
        # Python max preserves the first action on exact ties.
        return max(self._action_order, key=lambda a: self._q_value(state, a, self.values))
