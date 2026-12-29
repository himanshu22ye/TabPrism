"""Prepare the two example CSVs without replacing existing files."""

from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from sklearn.datasets import load_digits

DATA = Path(__file__).resolve().parent / "data"
TITANIC_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"


def main():
    DATA.mkdir(exist_ok=True)
    digits = DATA / "digits.csv"
    if digits.exists():
        print("Keeping existing", digits)
    else:
        load_digits(as_frame=True).frame.to_csv(digits, index=False, mode="x")
        print("Created", digits)

    titanic = DATA / "titanic.csv"
    if titanic.exists():
        print("Keeping existing", titanic)
        return

    # Select predictors explicitly because 'alive' reveals the survival label.
    columns = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked", "survived"]
    try:
        with urlopen(TITANIC_URL, timeout=30) as response:
            passengers = pd.read_csv(response, usecols=columns)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Titanic download failed. Retry python demo_data.py. {error}") from error
    passengers[columns].to_csv(titanic, index=False, mode="x")
    print("Created", titanic)


if __name__ == "__main__":
    main()
