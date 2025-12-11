import numpy as np

# ----------------------------
# Environment: Stochastic Linear Bandit
# ----------------------------
class StochasticBandit:
    def __init__(self, d, n_arms=30):
        self.d = d
        self.n_arms = n_arms
        self.beta = np.linspace(-1.0, 1.0, d)

    def generate_contexts(self):
        return np.random.uniform(-1.0, 1.0, size=(self.n_arms, self.d))

    def pull(self, arm):
        mean = float(np.dot(arm, self.beta))
        reward = mean + np.random.normal(0.0, 1.0)
        return reward


# ----------------------------
# Environment: Adversarial Contextual Bandit
# ----------------------------
class AdversarialBandit:
    def __init__(self, d, horizon=1000, n_arms=30):
        self.d = d
        self.n_arms = n_arms
        self.horizon = horizon

        self.beta = []
        for i in range(horizon):
            np.random.seed(i)
            self.beta.append(
                np.random.uniform(-1.0 / np.sqrt(d),
                                  1.0 / np.sqrt(d),
                                  size=d)
            )
        self.beta = np.array(self.beta)  # shape: (horizon, d)

        self.contexts = np.random.uniform(
            -1.0 / np.sqrt(d),
            1.0 / np.sqrt(d),
            size=(self.n_arms, self.d)
        )

        self.t = 0

    def pull(self, arm):
        if self.t >= self.horizon:
            self.t = self.horizon - 1
        beta_t = self.beta[self.t]
        reward = float(np.dot(arm, beta_t))
        self.t += 1
        return reward
