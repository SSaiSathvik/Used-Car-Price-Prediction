"""Estimate a historical suggested retail price with the exported OLS coefficients."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def estimate(model, make, body, cylinders, mileage, cruise, sound, leather):
    key = f"{make}/{body}/{cylinders}"
    if key not in model["configuration_usd"]:
        raise ValueError("Unsupported configuration. See results/model.json for available combinations.")
    if mileage < 0:
        raise ValueError("Mileage must be nonnegative.")
    if any(v not in (0, 1) for v in (cruise, sound, leather)):
        raise ValueError("Options must be 0 or 1.")
    w = model["coefficients"]
    return (model["configuration_usd"][key] + w["miles_10k"] * (mileage / 10000)
            + w["cruise"] * cruise + w["sound"] * sound + w["leather"] * leather)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("make")
    cli.add_argument("body")
    cli.add_argument("cylinders", type=int)
    cli.add_argument("mileage", type=int)
    for flag in ["cruise", "sound", "leather"]:
        cli.add_argument("--" + flag, action="store_true")
    args = cli.parse_args()
    model = json.loads((ROOT / "results/model.json").read_text())
    if not model["min_miles"] <= args.mileage <= model["max_miles"]:
        cli.error("Mileage outside training range.")
    try:
        price = estimate(model, **vars(args))
    except ValueError as error:
        cli.error(str(error))
    print(f"Historical suggested retail price: USD {price:,.2f}")
