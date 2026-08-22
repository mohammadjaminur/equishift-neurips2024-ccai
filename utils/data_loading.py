"""Shared data loaders for the main (2022) and extended (2020) experiments.

Both functions replicate exactly the CSV/mat reading, unit conversion, and
workload normalization that used to be copy-pasted inline near-verbatim in
every MPC/ and Extended-Experiment/ notebook.
"""
import numpy as np
import pandas as pd
import scipy.io as sio

from utils.config import LOCATIONS_EXTENDED, LOCATIONS_MAIN


def load_main_experiment_data(si=0, ei=457):
    """Load price/water/carbon/workload for the main (2022, 18-day) experiment.

    Returns (price_all_loc, water_all_loc, carbon_all_loc, workload_trace),
    each already sliced to [si:ei] (workload_trace has shape [1, ei-si]).
    """
    price_all_loc, water_all_loc, carbon_all_loc = [], [], []
    for country in LOCATIONS_MAIN:
        price_all_loc.append(
            pd.read_csv(f"data/price/{country}_Price.csv")["Price (USD/MWh)"].to_numpy()[:457]
        )
        carbon_all_loc.append(
            pd.read_csv(f"data/carbon_new/{country}_carbon.csv")[
                "Carbon Intensity gCO₂eq/kWh (direct)"
            ].to_numpy() / 1000  # gCO2/kWh -> kg/kWh
        )
        water_all_loc.append(
            pd.read_csv(f"data/water/{country}_water.csv")[" WUE (L/kWh)"].to_numpy()
        )

    price_all_loc = np.stack(price_all_loc, axis=0)
    carbon_all_loc = np.stack(carbon_all_loc, axis=0)
    water_all_loc = np.stack(water_all_loc, axis=0)

    workload_trace = pd.read_csv("data/AI_workload.csv")["Power (Watt)"].to_numpy()
    workload_trace = (workload_trace / 2708.0) * 10  # 2708 = real trace's max wattage
    workload_trace = workload_trace.reshape([1, -1])

    price_all_loc = price_all_loc[:, si:ei]
    carbon_all_loc = carbon_all_loc[:, si:ei]
    water_all_loc = water_all_loc[:, si:ei]
    workload_trace = workload_trace[:, si:ei]
    price_all_loc[price_all_loc < 0] *= -1

    return price_all_loc, water_all_loc, carbon_all_loc, workload_trace


def load_extended_experiment_data(offset=181):
    """Load price/water/carbon/workload for the extended (2020 Alibaba PAI) experiment.

    Returns (price_all_loc, water_all_loc, carbon_all_loc, workload_trace),
    with workload_trace already sliced by `offset` (shape [1, N-offset]).
    """
    water_all_loc = sio.loadmat("./data/Water_carbon_2020/WUE_2020_m(7,8)_loc_10_u.mat")[
        "directWue_array"
    ]
    carbon_all_loc = sio.loadmat("./data/Water_carbon_2020/CUE_2020_m(7,8)_loc_10_u.mat")[
        "carbon_array"
    ]

    price_all_loc = []
    for country in LOCATIONS_EXTENDED:
        price_all_loc.append(
            pd.read_csv(f"data/Price_2020/{country}_price_2020.csv")["Price (USD/MWh)"]
            .to_numpy()[:1464]
        )
    price_all_loc = np.stack(price_all_loc, axis=0)

    workload_trace_full = pd.read_csv("data/AI_workload_2020.csv")["Power (Watt)"].to_numpy()
    workload_trace_full = (workload_trace_full / np.max(workload_trace_full)) * 10
    workload_trace_full = workload_trace_full.reshape([1, -1])
    workload_trace = workload_trace_full[:, offset:]

    return price_all_loc, water_all_loc, carbon_all_loc, workload_trace
