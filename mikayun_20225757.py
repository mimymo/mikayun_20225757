# 이름_학번.py
import numpy as np
import matplotlib.pyplot as plt
import time

from co_ import StochasticBandit, AdversarialBandit


# Part 1: Sherman–Morrison vs np.linalg.inv (Linear UCB)

def run_linear_ucb_time(d, T=50, n_runs=200, alpha=1.0,
                        use_sherman_morrison=False):
    elapsed_list = []

    for run in range(n_runs):
        # 毎回独立にバンディット環境を生成
        bandit = StochasticBandit(d)
        K = bandit.n_arms

        lam = 1.0
        A = lam * np.eye(d)
        b = np.zeros(d)

        if use_sherman_morrison:
            A_inv = np.linalg.inv(A)

        start = time.perf_counter()

        for t in range(T):
            X = bandit.generate_contexts()  # shape: (K, d)

            if use_sherman_morrison:
                theta_hat = A_inv @ b
            else:
                A_inv = np.linalg.inv(A)
                theta_hat = A_inv @ b

            best_score = -1e18
            best_idx = 0

            for i in range(K):
                x = X[i]
                est = float(x @ theta_hat)
                s = float(np.sqrt(x @ (A_inv @ x)))
                score = est + alpha * s
                if score > best_score:
                    best_score = score
                    best_idx = i

            x_t = X[best_idx]
            r_t = bandit.pull(x_t)

            if use_sherman_morrison:
                u = x_t
                Au = A_inv @ u
                denom = 1.0 + u @ Au
                A_inv = A_inv - np.outer(Au, Au) / denom

            A += np.outer(x_t, x_t)
            b += r_t * x_t

        end = time.perf_counter()
        elapsed_list.append(end - start)

    return float(np.mean(elapsed_list))


def experiment_time_ratio():
    ds = [10, 20, 30, 40, 50, 60, 70]
    ratios = []

    for d in ds:
        print(f"[Part1] d={d}")
        avg_naive = run_linear_ucb_time(d=d, T=50, n_runs=200,
                                        alpha=1.0,
                                        use_sherman_morrison=False)
        avg_sm = run_linear_ucb_time(d=d, T=50, n_runs=200,
                                     alpha=1.0,
                                     use_sherman_morrison=True)
        ratio = avg_naive / avg_sm
        print(f"  naive={avg_naive:.6f}, SM={avg_sm:.6f}, ratio={ratio:.3f}")
        ratios.append(ratio)

    plt.figure()
    plt.plot(ds, ratios, marker="o")
    plt.xlabel("d")
    plt.ylabel("Elapsed time ratio (naive / SM)")
    plt.title("Sherman–Morrison speed-up (Linear UCB)")
    plt.grid(True)
    plt.savefig("./time.png", bbox_inches="tight")
    plt.close()


# Part 2: TS vs UCB (Stochastic Linear Bandit, d=20, T=1000)


def run_ucb_regret(d, T, seed, alpha=0.01):

    np.random.seed(seed)
    bandit = StochasticBandit(d)
    K = bandit.n_arms

    lam = 1.0
    A = lam * np.eye(d)
    b = np.zeros(d)

    cum_regret = np.zeros(T)

    for t in range(T):
        X = bandit.generate_contexts()  # (K, d)

        means = X @ bandit.beta
        best_mean = float(np.max(means))

        A_inv = np.linalg.inv(A)
        theta_hat = A_inv @ b

        best_score = -1e18
        best_idx = 0
        for i in range(K):
            x = X[i]
            est = float(x @ theta_hat)
            s = float(np.sqrt(x @ (A_inv @ x)))
            score = est + alpha * s
            if score > best_score:
                best_score = score
                best_idx = i

        x_t = X[best_idx]
        r_t = bandit.pull(x_t)

        inst_regret = best_mean - float(means[best_idx])
        cum_regret[t] = inst_regret if t == 0 else cum_regret[t-1] + inst_regret

        A += np.outer(x_t, x_t)
        b += r_t * x_t

    return cum_regret


def run_ts_regret(d, T, seed, v=0.01):
    np.random.seed(seed)
    bandit = StochasticBandit(d)
    K = bandit.n_arms

    B = np.eye(d)
    f = np.zeros(d)

    cum_regret = np.zeros(T)

    for t in range(T):
        X = bandit.generate_contexts()  # (K, d)

        means = X @ bandit.beta
        best_mean = float(np.max(means))

        B_inv = np.linalg.inv(B)
        mu = B_inv @ f

        try:
            L = np.linalg.cholesky(B_inv)
        except np.linalg.LinAlgError:
            eigvals, eigvecs = np.linalg.eigh(B_inv)
            eigvals = np.clip(eigvals, 1e-10, None)
            L = eigvecs @ np.diag(np.sqrt(eigvals))
        z = np.random.normal(0.0, 1.0, size=d)
        theta_t = mu + v * (L @ z)

        scores = X @ theta_t
        a_t = int(np.argmax(scores))
        x_t = X[a_t]
        r_t = bandit.pull(x_t)

        inst_regret = best_mean - float(means[a_t])
        cum_regret[t] = inst_regret if t == 0 else cum_regret[t-1] + inst_regret

        B += np.outer(x_t, x_t)
        f += r_t * x_t

    return cum_regret


def experiment_ucb_vs_ts():
    d = 20
    T = 1000
    n_runs = 100
    alpha = 0.01
    v = 0.01

    avg_regret_ucb = np.zeros(T)
    avg_regret_ts = np.zeros(T)

    for seed in range(1, n_runs + 1):
        print(f"[Part2] seed={seed}")
        reg_ucb = run_ucb_regret(d, T, seed, alpha)
        reg_ts = run_ts_regret(d, T, seed, v)
        avg_regret_ucb += reg_ucb
        avg_regret_ts += reg_ts

    avg_regret_ucb /= n_runs
    avg_regret_ts /= n_runs

    t_grid = np.arange(1, T + 1)

    plt.figure()
    plt.plot(t_grid, avg_regret_ucb, label="UCB (alpha=0.01)")
    plt.plot(t_grid, avg_regret_ts, label="TS (v=0.01)")
    plt.xlabel("t")
    plt.ylabel("Average Cumulative Regret")
    plt.title("Linear UCB vs TS (d=20, T=1000)")
    plt.grid(True)
    plt.legend()
    plt.savefig("./UCB_TS.png", bbox_inches="tight")
    plt.close()


# Part 3: EXP3 + G-optimal exploration distribution (π)

def compute_g_optimal_pi(contexts, num_iter=3000):
    """
    G-optimal design を簡易フランク–ウルフで近似的に求める
    - contexts: shape (K, d)
    - 返り値: π (shape (K,))，sum π = 1
    """
    K, d = contexts.shape
    pi = np.ones(K) / K  # 初期値: 一様分布

    for it in range(num_iter):
        V = np.zeros((d, d))
        for i in range(K):
            V += pi[i] * np.outer(contexts[i], contexts[i])
        V_inv = np.linalg.inv(V)

        # g_i = x_i^T V^{-1} x_i
        g = np.zeros(K)
        XVinv = contexts @ V_inv
        g = np.sum(XVinv * contexts, axis=1)

        i_max = int(np.argmax(g))
        e = np.zeros(K)
        e[i_max] = 1.0

        step = 1.0 / (it + 2.0)  # だんだん小さくなるステップサイズ
        pi = (1.0 - step) * pi + step * e

    pi = pi / np.sum(pi)
    return pi


def exp3_once(rewards, pi, gamma=0.1):
    T, K = rewards.shape
    w = np.ones(K)
    eta = np.sqrt(2.0 * np.log(K) / (T * K))

    # best fixed arm in hindsight (prefix)
    # 累積和を取ってから，時刻ごとに最大値
    cum_rewards = np.cumsum(rewards, axis=0)  # (T, K)
    best_prefix = np.max(cum_rewards, axis=1)  # (T,)

    cum_regret = np.zeros(T)
    alg_cum = 0.0

    for t in range(T):
        p_unnorm = w / np.sum(w)
        p = (1.0 - gamma) * p_unnorm + gamma * pi

        a_t = int(np.random.choice(K, p=p))
        r_t = rewards[t, a_t]
        alg_cum += r_t

        r_hat = np.zeros(K)
        r_hat[a_t] = r_t / p[a_t]

        w *= np.exp(eta * r_hat / K)

        best_so_far = best_prefix[t]
        cum_regret[t] = best_so_far - alg_cum

    return cum_regret


def experiment_exp3():
    d = 10
    T = 1000
    n_runs = 100

    # まず1回だけ環境を作り，contexts と beta_t から真の報酬行列を作る
    base_env = AdversarialBandit(d, horizon=T)
    X = base_env.contexts          # (K, d)
    betas = base_env.beta          # (T, d)
    K = X.shape[0]

    rewards = np.zeros((T, K))
    for t in range(T):
        rewards[t] = X @ betas[t]

    pi = compute_g_optimal_pi(X)

    avg_regret = np.zeros(T)
    for seed in range(1, n_runs + 1):
        print(f"[Part3] seed={seed}")
        np.random.seed(seed)
        reg = exp3_once(rewards, pi, gamma=0.1)
        avg_regret += reg

    avg_regret /= n_runs
    t_grid = np.arange(1, T + 1)

    plt.figure()
    plt.plot(t_grid, avg_regret, label="EXP3 + G-optimal π")
    plt.xlabel("t")
    plt.ylabel("Average Cumulative Regret")
    plt.title("EXP3 with G-optimal exploration (d=10, T=1000)")
    plt.grid(True)
    plt.legend()
    plt.savefig("./EXP3.png", bbox_inches="tight")
    plt.close()


# main
if __name__ == "__main__":
    # 1
    experiment_time_ratio()
    # 2
    experiment_ucb_vs_ts()
    # 3
    experiment_exp3()
    print("Finished. Saved time.png, UCB_TS.png, EXP3.png")
