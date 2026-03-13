import csv
import math
from functools import reduce
import numpy as np
import random


def load_returns(file_path):

    with open(file_path) as f:
        reader = csv.DictReader(f)

        assets = [c for c in reader.fieldnames if c != "date"]

        rows = [
            [float(row[a]) for a in assets]
            for row in reader
        ]

    return assets, rows


def validate_weights(weights):

    if not math.isclose(sum(weights), 1.0, rel_tol=1e-6):
        raise ValueError("Weights must sum to 1")


def portfolio_returns(weights, returns):

    return [
        sum(map(lambda x: x[0]*x[1], zip(weights, r)))
        for r in returns
    ]


def mean(xs):
    return sum(xs)/len(xs)


def variance(xs):

    m = mean(xs)

    return sum(map(lambda x: (x-m)**2, xs))/(len(xs)-1)


def std(xs):
    return math.sqrt(variance(xs))


def covariance_matrix(returns):

    arr = np.array(returns)

    return np.cov(arr, rowvar=False)


def portfolio_variance(weights, cov_matrix):

    w = np.array(weights)

    return float(w.T @ cov_matrix @ w)


def sharpe_ratio(returns, risk_free=0):

    excess = [r - risk_free for r in returns]

    volatility = std(excess)

    if volatility == 0:
        return 0

    return mean(excess) / volatility


def cumulative_returns(returns):

    return reduce(
        lambda acc, r: acc + [acc[-1]*(1+r)],
        returns,
        [1]
    )[1:]


def max_drawdown(returns):

    cumulative = cumulative_returns(returns)

    peaks = reduce(
        lambda acc, x: acc + [max(acc[-1], x)],
        cumulative,
        [cumulative[0]]
    )[1:]

    drawdowns = [
        (c-p)/p
        for c,p in zip(cumulative,peaks)
    ]

    return min(drawdowns)


def random_weights(n):

    ws = [random.random() for _ in range(n)]

    total = sum(ws)

    return [w/total for w in ws]


def simulate_portfolios(returns, num_portfolios=5000):

    cov = covariance_matrix(returns)

    num_assets = len(returns[0])

    portfolios = []

    for _ in range(num_portfolios):

        w = random_weights(num_assets)

        p_returns = portfolio_returns(w, returns)

        ret = mean(p_returns)*252
        risk = math.sqrt(portfolio_variance(w, cov))*math.sqrt(252)
        sharpe = ret/risk

        portfolios.append({
            "weights": w,
            "return": ret,
            "risk": risk,
            "sharpe": sharpe
        })

    return portfolios