import csv
import random
from datetime import datetime, timedelta


def generate_returns(days=504, assets=6):
    start = datetime(2023, 1, 1)

    dates = [
        start + timedelta(days=i)
        for i in range(days)
    ]

    data = [
        [round(random.gauss(0.0005, 0.01), 5) for _ in range(assets)]
        for _ in dates
    ]

    return dates, data


def save_csv(file="sample_returns.csv"):
    assets = ["asset_" + str(i+1) for i in range(6)]

    dates, data = generate_returns()

    with open(file, "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow(["date"] + assets)

        for d, row in zip(dates, data):
            writer.writerow([d.strftime("%Y-%m-%d")] + row)


if __name__ == "__main__":
    save_csv()