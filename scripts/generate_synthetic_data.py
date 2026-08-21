"""Generate synthetic demo data for the EquiShift artifact repository.

The original electricity price, water/carbon-intensity, and workload
measurements used in the paper are proprietary/licensed and are not
redistributed in this repository. This script produces placeholder data
with the exact same file layout, column schema, and array shapes the
notebooks expect, populated with randomly generated (clearly synthetic)
values, so the pipeline can be run end-to-end for demonstration purposes.

Running this script regenerates everything under data/ (excluding the
files this repo does not ship, e.g. large precomputed sweep outputs).
Numbers produced here will NOT reproduce the paper's reported results —
see README.md for how to point the notebooks at your own real data.
"""

import os

import numpy as np
import pandas as pd
import scipy.io as sio

RNG_SEED = 42
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

LOCATIONS_MAIN = [
    "Texas", "Virginia", "Georgia", "Nevada", "Germany",
    "Belgium", "Netherlands", "Denmark", "Japan", "Singapore",
]
# Extended-experiment Price_2020 folder uses "Netherland" (singular) —
# matches the naming already used by Extended-Experiment/*.ipynb.
LOCATIONS_2020 = [
    "Texas", "Virginia", "Georgia", "Nevada", "Belgium",
    "Germany", "Denmark", "Netherland", "Japan", "Singapore",
]

MAIN_HOURS = 482          # covers the 18-day main-experiment window with margin
PRICE_2020_HOURS = 1513   # covers the extended-experiment window with margin
WORKLOAD_2020_HOURS = 1646


def rng_for(name: str) -> np.random.Generator:
    """A per-file RNG so every generated file is deterministic but distinct."""
    return np.random.default_rng(abs(hash((RNG_SEED, name))) % (2**32))


def write_csv(path: str, df: pd.DataFrame, index: bool) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=index)


def generate_price_main():
    for loc in LOCATIONS_MAIN:
        rng = rng_for(f"price_main_{loc}")
        times = pd.date_range("2022-09-22", periods=MAIN_HOURS, freq="h").strftime("%Y-%m-%d %H")
        price = rng.uniform(20, 150, size=MAIN_HOURS)
        df = pd.DataFrame({"Time (UTC)": times, "Price (USD/MWh)": price})
        write_csv(os.path.join(DATA_DIR, "price", f"{loc}_Price.csv"), df, index=False)


def generate_water_main():
    for loc in LOCATIONS_MAIN:
        rng = rng_for(f"water_main_{loc}")
        times = pd.date_range("2022-09-22", periods=MAIN_HOURS, freq="h").strftime("%Y-%m-%d %H")
        wue = rng.uniform(0.5, 8.0, size=MAIN_HOURS)
        df = pd.DataFrame({"Time (UTC)": times, " WUE (L/kWh)": wue})
        write_csv(os.path.join(DATA_DIR, "water", f"{loc}_water.csv"), df, index=False)


def generate_carbon_main():
    for loc in LOCATIONS_MAIN:
        rng = rng_for(f"carbon_main_{loc}")
        times = pd.date_range("2022-09-22", periods=MAIN_HOURS, freq="h").strftime("%Y-%m-%d %H")
        carbon = rng.uniform(0.10, 0.90, size=MAIN_HOURS)
        df = pd.DataFrame({"Time (UTC)": times, "Carbon (kg/kWh)": carbon})
        write_csv(os.path.join(DATA_DIR, "carbon", f"{loc}_carbon.csv"), df, index=False)


def generate_carbon_new():
    for loc in LOCATIONS_MAIN:
        rng = rng_for(f"carbon_new_{loc}")
        times = pd.date_range("2022-09-22", periods=MAIN_HOURS, freq="h")
        direct = rng.uniform(50, 800, size=MAIN_HOURS)
        lca = direct * rng.uniform(1.05, 1.25, size=MAIN_HOURS)
        df = pd.DataFrame({
            "Datetime (UTC)": times,
            "Country": loc,
            "Zone Name": f"{loc} Synthetic Zone",
            "Zone Id": f"SYN-{loc[:3].upper()}",
            "Carbon Intensity gCO₂eq/kWh (direct)": direct,
            "Carbon Intensity gCO₂eq/kWh (LCA)": lca,
            "Low Carbon Percentage": rng.uniform(0, 100, size=MAIN_HOURS),
            "Renewable Percentage": rng.uniform(0, 100, size=MAIN_HOURS),
            "Data Source": "synthetic",
            "Data Estimated": True,
            "Data Estimation Method": "synthetic-random",
        })
        write_csv(os.path.join(DATA_DIR, "carbon_new", f"{loc}_carbon.csv"), df, index=True)


def generate_price_2020():
    for loc in LOCATIONS_2020:
        rng = rng_for(f"price_2020_{loc}")
        times = pd.date_range("2020-07-01", periods=PRICE_2020_HOURS, freq="h")
        # Matches the original "M/D/YYYY h:mm:ss AM/PM" style (no zero-padding).
        formatted = [
            f"{t.month}/{t.day}/{t.year} {t.strftime('%I:%M:%S %p').lstrip('0') or '12:00:00 AM'}"
            for t in times
        ]
        price = rng.uniform(10, 60, size=PRICE_2020_HOURS)
        df = pd.DataFrame({"Time (UTC)": formatted, "Price (USD/MWh)": price})
        write_csv(os.path.join(DATA_DIR, "Price_2020", f"{loc}_price_2020.csv"), df, index=True)


def generate_workload_main():
    # The MPC/*.ipynb and Offline_solver/offline_cc.ipynb notebooks all
    # hardcode `workload_trace / 2708.0` to normalize this trace (2708 was
    # the real trace's max wattage). Keeping our synthetic max comfortably
    # below that keeps the per-timestep normalized demand under the solver's
    # capacity (num_loc x max_cap = 10) so the notebooks stay feasible as-is.
    rng = rng_for("workload_main")
    times = pd.date_range("2022-09-22", periods=MAIN_HOURS, freq="h").strftime("%Y-%m-%d %H")
    power = rng.uniform(800, 2600, size=MAIN_HOURS)
    df = pd.DataFrame({"Time (UTC)": times, "Power (Watt)": power})
    write_csv(os.path.join(DATA_DIR, "AI_workload.csv"), df, index=False)


def generate_workload_2020():
    rng = rng_for("workload_2020")
    times = pd.date_range("2020-01-01", periods=WORKLOAD_2020_HOURS, freq="h", tz="+08:00")
    power = rng.uniform(1e7, 6e7, size=WORKLOAD_2020_HOURS)
    df = pd.DataFrame({
        "Time": times.strftime("%Y-%m-%d %H:%M:%S%z"),
        "Power (Watt)": power,
        "normalized": power / power.max(),
    })
    write_csv(os.path.join(DATA_DIR, "AI_workload_2020.csv"), df, index=False)


def generate_water_carbon_2020_mats():
    rng = rng_for("water_carbon_2020_loc10")
    sio.savemat(
        os.path.join(DATA_DIR, "Water_carbon_2020", "CUE_2020_m(7,8)_loc_10_u.mat"),
        {"carbon_array": rng.uniform(0.10, 0.90, size=(10, 1464))},
    )
    sio.savemat(
        os.path.join(DATA_DIR, "Water_carbon_2020", "WUE_2020_m(7,8)_loc_10_u.mat"),
        {
            "directWue_array": rng.uniform(0.5, 8.0, size=(10, 1464)),
            "indirectWue_array": rng.uniform(0.5, 8.0, size=(10, 1464)),
        },
    )

    rng4 = rng_for("water_carbon_2020_loc4")
    sio.savemat(
        os.path.join(DATA_DIR, "Water_carbon_2020", "CUE_2020_m(7,8).mat"),
        {"carbon_array": rng4.uniform(0.10, 0.90, size=(4, 1487))},
    )
    sio.savemat(
        os.path.join(DATA_DIR, "Water_carbon_2020", "WUE_2020_m(7,8).mat"),
        {
            "directWue_array": rng4.uniform(0.5, 8.0, size=(4, 1464)),
            "indirectWue_array": rng4.uniform(0.5, 8.0, size=(4, 1488)),
        },
    )


if __name__ == "__main__":
    generate_price_main()
    generate_water_main()
    generate_carbon_main()
    generate_carbon_new()
    generate_price_2020()
    generate_workload_main()
    generate_workload_2020()
    generate_water_carbon_2020_mats()
    print(f"Synthetic demo data written to {DATA_DIR}")
