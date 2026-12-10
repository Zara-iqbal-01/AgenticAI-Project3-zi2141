"""Offline build step: sample simulation residents from Census PUMS microdata.

Every resident is a real (anonymized) 2023 ACS respondent from one of four NYC PUMAs,
drawn with probability proportional to their person weight (PWGTP), so the sample
mirrors each neighborhood's actual population.

Run once:  uv run python build_population.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/population.json")
PER_NEIGHBORHOOD = 12  # 4 neighborhoods x 12 = 48 residents
SEED = 42  # fixed so the same population comes out every time

# 2020 PUMA codes (the CSV stores them without the leading zero)
NEIGHBORHOODS = {
    4221: "Mott Haven",
    4403: "Jackson Heights",
    4310: "Bay Ridge",
    4107: "Upper West Side",
}

# PUMS code books -> readable labels
COMMUTE_MODE = {1: "car", 2: "bus", 3: "subway", 4: "commuter rail", 5: "light rail",
                6: "ferry", 7: "taxi", 8: "motorcycle", 9: "bike", 10: "walk",
                11: "works from home", 12: "other"}
EMPLOYMENT = {1: "employed", 2: "employed", 3: "unemployed", 4: "armed forces",
              5: "armed forces", 6: "not in labor force"}


def education(schl) -> str:
    if pd.isna(schl):
        return "unknown"
    schl = int(schl)
    if schl <= 15:
        return "no high school diploma"
    if schl <= 17:
        return "high school or GED"
    if schl <= 20:
        return "some college or associate degree"
    if schl == 21:
        return "bachelor's degree"
    return "graduate degree"


def load() -> pd.DataFrame:
    person_cols = ["SERIALNO", "PUMA", "AGEP", "SEX", "ESR", "JWTRNS", "JWMNP",
                   "PINCP", "SCHL", "PWGTP", "ADJINC"]
    house_cols = ["SERIALNO", "VEH", "HINCP", "NP"]
    p = pd.read_csv(RAW / "psam_p36.csv", usecols=person_cols, dtype={"SERIALNO": str})
    h = pd.read_csv(RAW / "psam_h36.csv", usecols=house_cols, dtype={"SERIALNO": str})
    p = p[p["PUMA"].isin(NEIGHBORHOODS) & (p["AGEP"] >= 18)]
    return p.merge(h, on="SERIALNO", how="left")


def to_resident(row, idx: int) -> dict:
    adj = row["ADJINC"] / 1_000_000  # Census inflation adjustment for income fields
    money = lambda v: None if pd.isna(v) else int(round(v * adj, -2))
    return {
        "id": f"{NEIGHBORHOODS[row['PUMA']].lower().replace(' ', '-')}-{idx:02d}",
        "neighborhood": NEIGHBORHOODS[row["PUMA"]],
        "age": int(row["AGEP"]),
        "sex": "male" if row["SEX"] == 1 else "female",
        "employment": EMPLOYMENT.get(row["ESR"], "unknown"),
        "commute_mode": COMMUTE_MODE.get(row["JWTRNS"]),  # None = doesn't commute
        "commute_minutes": None if pd.isna(row["JWMNP"]) else int(row["JWMNP"]),
        "personal_income": money(row["PINCP"]),
        "household_income": money(row["HINCP"]),
        "household_size": None if pd.isna(row["NP"]) else int(row["NP"]),
        "vehicles": None if pd.isna(row["VEH"]) else int(row["VEH"]),
        "education": education(row["SCHL"]),
    }


def stratified_pick(pool: pd.DataFrame, n: int, rng) -> list[int]:
    """Pick n residents spread across household-income quartiles, and within each quartile
    match the real share of bus/subway commuters.

    Plain weighted sampling at n=12 is noisy: one run drew an Upper West Side poorer than
    Mott Haven, another a Mott Haven with no transit commuters. A fare policy hits exactly
    those two dimensions, so both are controlled.
    """
    pool = pool.sort_values("HINCP")
    cum_share = pool["PWGTP"].cumsum() / pool["PWGTP"].sum()
    quartile = np.minimum((cum_share * 4).astype(int), 3)
    is_transit = pool["JWTRNS"].isin([2, 3])  # bus or subway commuter
    per_band = n // 4
    picks = []
    for q in range(4):
        band = quartile == q
        transit_share = pool.loc[band & is_transit, "PWGTP"].sum() / pool.loc[band, "PWGTP"].sum()
        k = int(round(transit_share * per_band))
        for mask, size in [(band & is_transit, k), (band & ~is_transit, per_band - k)]:
            group = pool[mask]
            if size:
                w = group["PWGTP"] / group["PWGTP"].sum()
                picks += list(rng.choice(group.index, size=size, replace=False, p=w))
    return picks


def weighted_median(values: pd.Series, weights: pd.Series) -> float:
    order = values.argsort()
    v, w = values.iloc[order], weights.iloc[order]
    return float(v[(w.cumsum() >= w.sum() / 2).values].iloc[0])


def main():
    df = load()
    df = df[df["HINCP"].notna()]  # drops group quarters (dorms, nursing homes): no household income
    rng = np.random.default_rng(SEED)
    residents, check = [], []
    for puma, name in NEIGHBORHOODS.items():
        pool = df[df["PUMA"] == puma].reset_index(drop=True)
        picks = stratified_pick(pool, PER_NEIGHBORHOOD, rng)
        residents += [to_resident(pool.loc[i], n + 1) for n, i in enumerate(picks)]
        adj = pool["ADJINC"] / 1_000_000
        check.append({
            "neighborhood": name,
            "census_median_hh_income": round(weighted_median(pool["HINCP"] * adj, pool["PWGTP"]), -2),
            "sample_median_hh_income": float(pd.Series([r["household_income"] for r in residents[-PER_NEIGHBORHOOD:]]).median()),
            "census_transit_commuters_%": round(100 * pool.loc[pool["JWTRNS"].isin([2, 3]), "PWGTP"].sum() / pool["PWGTP"].sum()),
            "sample_transit_commuters_%": round(100 * sum(r["commute_mode"] in ("subway", "bus") for r in residents[-PER_NEIGHBORHOOD:]) / PER_NEIGHBORHOOD),
        })

    OUT.write_text(json.dumps(residents, indent=2))
    print(f"Wrote {len(residents)} residents to {OUT}\n")

    pd.set_option("display.width", 200)
    print("Does the sample match the real neighborhood?")
    print(pd.DataFrame(check).to_string(index=False))

    summary = pd.DataFrame(residents)
    print("\nHow residents get around:")
    print(summary.groupby("neighborhood").agg(
        transit_commuters=("commute_mode", lambda m: m.isin(["subway", "bus"]).sum()),
        car_commuters=("commute_mode", lambda m: (m == "car").sum()),
        no_car_households=("vehicles", lambda v: (v == 0).sum()),
    ).to_string())


if __name__ == "__main__":
    main()