import argparse
import json

from portfolio import (
    load_returns,
    portfolio_returns,
    sharpe_ratio,
    max_drawdown,
    covariance_matrix,
    portfolio_variance,
    validate_weights
)


def parse_weights(s):

    return list(map(float, s.split(",")))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--file", required=True)
    parser.add_argument(
        "--weights",
        required=True,
        help="Comma-separated weights (must sum to 1)"
    )

    args = parser.parse_args()

    weights = parse_weights(args.weights)

    try:
        validate_weights(weights)
    except ValueError as e:
        print(f"Weight Error: {e}")
        return


    assets, returns = load_returns(args.file)

    # Optional: check weight length matches assets
    if len(weights) != len(assets):
        print(f"Error: Expected {len(assets)} weights but got {len(weights)}")
        return

    p_returns = portfolio_returns(weights, returns)

    cov = covariance_matrix(returns)

    result = {

        "variance": portfolio_variance(weights, cov),

        "sharpe_ratio": sharpe_ratio(p_returns),

        "max_drawdown": max_drawdown(p_returns)
    }

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()