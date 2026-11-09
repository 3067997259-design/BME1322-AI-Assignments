"""Part B: tabular Q-Learning; offline learn() never selects an action."""

import random


class QLearningAgent:
    def __init__(self, states, actions, gamma: float = 0.9, alpha: float = 0.5,
                 epsilon: float = 0.3, epsilon_decay: float = 0.995,
                 epsilon_min: float = 0.05, seed=None):
        self.states = list(states)
        self.actions = list(actions)
        if not self.states or len(set(self.states)) != len(self.states):
            raise ValueError("states must be nonempty and unique")
        if not self.actions or len(set(self.actions)) != len(self.actions):
            raise ValueError("actions must be nonempty and unique")
        if not 0 <= gamma < 1 or not 0 < alpha <= 1:
            raise ValueError("require 0 <= gamma < 1 and 0 < alpha <= 1")
        if not 0 <= epsilon_min <= epsilon <= 1 or not 0 < epsilon_decay <= 1:
            raise ValueError("invalid exploration parameters")
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.epsilon_min = float(epsilon_min)
        self.rng = random.Random(seed)
        self.q = {s: dict.fromkeys(self.actions, 0.0) for s in self.states}
        self.update_count = 0
        self._action_order = [a for a in ("w", "g", "i1", "i2") if a in self.actions]
        self._action_order += [a for a in self.actions if a not in self._action_order]

    def learn(self, episodes: list, mode: str = "fixed"):
        # mode is deliberately unused, as required for the offline interface.
        for episode in episodes:
            for transition in episode:
                self.update(*transition)

    def update(self, state, action, reward, next_state, done: bool):
        target = float(reward)
        if not done:
            target += self.gamma * max(self.q[next_state].values())
        old = self.q[state][action]
        self.q[state][action] = (1.0 - self.alpha) * old + self.alpha * target
        self.update_count += 1

    def get_q_value(self, state, action) -> float:
        return float(self.q[state][action])

    def get_policy(self, state):
        return max(self._action_order, key=lambda a: self.q[state][a])

    def select_action(self, state):
        """Used ONLY by the separate online exploration experiment."""
        if self.rng.random() < self.epsilon:
            return self.rng.choice(self.actions)
        return self.get_policy(state)

    def decay_exploration(self):
        """Call once AFTER an online training episode, never in learn()."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
