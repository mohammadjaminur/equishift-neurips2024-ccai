"""Single source of truth for the parameters and baseline definitions used
across the EquiShift notebooks.

Every value here was extracted from, and verified against, the notebooks'
actual solver-call arguments (not assumed) -- see README.md's "Baseline
weight conventions" section for how each table maps to specific notebooks,
including two genuine, pre-existing inconsistencies documented below rather
than silently normalized away.
"""

# --- Locations ---------------------------------------------------------

NUM_LOCATIONS = 10

# Main experiment (MPC/, September-October 2022 window).
LOCATIONS_MAIN = [
    "Texas", "Virginia", "Georgia", "Nevada", "Germany",
    "Belgium", "Netherlands", "Denmark", "Japan", "Singapore",
]

# Extended experiment (Extended-Experiment/, 2020 Alibaba PAI trace window).
# Same 10 locations, different array order/spelling ("Netherland", singular)
# -- mirrors the notebooks as shipped; do not assume index alignment with
# LOCATIONS_MAIN.
LOCATIONS_EXTENDED = [
    "Texas", "Virginia", "Georgia", "Nevada", "Belgium",
    "Germany", "Denmark", "Netherland", "Japan", "Singapore",
]

# --- Equity weights (kappa_w, kappa_c in the paper; l_1, l_2 in code) ---

KAPPA_MAIN = {"water": 60, "carbon": 1500}  # matches Table 1 / Figure 1

# Paper Appendix C.2 states kappa_w=15, kappa_c=100 for the extended
# experiment; this is what GLB_Offline.ipynb, GLB_MPC_Exact.ipynb, and
# Plot_exteneded_F.ipynb use (the most-recently-dated notebooks).
KAPPA_EXTENDED = {"water": 15, "carbon": 100}

# CAVEAT: GLB_MPC_Zero.ipynb and GLB_MPC_Error.ipynb instead hardcode
# l_1=50, l_2=350 -- an earlier draft convention (these two notebooks also
# predate GLB_Offline/GLB_MPC_Exact by several months) that does not match
# the paper's stated Appendix C.2 values. Preserved as shipped rather than
# silently corrected; pair this only with EXTENDED_BASELINE_WEIGHTS_DRAFT
# below, never with KAPPA_EXTENDED.
KAPPA_EXTENDED_DRAFT = {"water": 50, "carbon": 350}

# --- Sweep grids ---------------------------------------------------------

KAPPA_WATER_SWEEP = list(range(40, 161, 20))       # 40..160 step 20
KAPPA_CARBON_SWEEP = list(range(500, 2501, 250))   # 500..2500 step 250
PREDICTION_WINDOW_SWEEP = list(range(2, 25, 2))    # 2..24 step 2
PREDICTION_ERROR_MAIN = [0.2, 0.4, 0.6, 0.8]
PREDICTION_ERROR_MAIN_VARIED_PARAM_SUBSET = [0.2, 0.4]
PREDICTION_ERROR_EXTENDED = [0.2, 0.4, 0.6]

# --- Baseline weight tables ----------------------------------------------
#
# name -> (l0, kappa_water_multiplier, kappa_carbon_multiplier, f_type)
#
# The actual solver call is:
#   l_0=l0, l_1=kappa_water_multiplier*kappa_water,
#   l_2=kappa_carbon_multiplier*kappa_carbon, f_type=f_type
# f_type="MAX" is the minimax-equitable objective (EquiShift); every named
# baseline below uses "AVG" (summed/averaged across locations) instead.

# MPC_Exact_Offline(.ipynb & _Varied_Param), MPC_Error(.ipynb & _Varied_Param),
# MPC_Zero.ipynb:
MAIN_BASELINE_WEIGHTS = {
    "EquiShift": (1, 1, 1, "MAX"),
    "ToShift":   (1, 5, 2, "AVG"),
    "EWShift":   (1, 10, 0, "AVG"),
    "ECShift":   (1, 0, 4, "AVG"),
    "EnShift":   (1, 0, 0, "AVG"),
    "WaShift":   (0, 1, 0, "AVG"),
    "CaShift":   (0, 0, 1, "AVG"),
}

# MPC_Exact_Offline_Varied_Param.ipynb only recomputes these 4 under the
# kappa sweep (EnShift/WaShift/CaShift aren't re-swept in that notebook, as
# shipped).
MAIN_BASELINE_WEIGHTS_SWEEP_SUBSET = {
    k: MAIN_BASELINE_WEIGHTS[k] for k in ["EquiShift", "ToShift", "EWShift", "ECShift"]
}

# GLB_Offline.ipynb, GLB_MPC_Exact.ipynb -- final/current extended-experiment
# convention (dated Oct 2024, matches paper Appendix C.2). Pair with
# KAPPA_EXTENDED.
EXTENDED_BASELINE_WEIGHTS = {
    "EquiShift": (1, 1, 1, "MAX"),
    "ToShift":   (1, 2, 4, "AVG"),
    "EWShift":   (1, 4, 0, "AVG"),
    "ECShift":   (1, 0, 8, "AVG"),
    "EnShift":   (1, 0, 0, "AVG"),
    "WaShift":   (0, 1, 0, "AVG"),
    "CaShift":   (0, 0, 1, "AVG"),
}

# GLB_MPC_Zero.ipynb, GLB_MPC_Error.ipynb -- earlier draft convention (dated
# Jun 2024, kept as shipped). Pair with KAPPA_EXTENDED_DRAFT, not
# KAPPA_EXTENDED.
EXTENDED_BASELINE_WEIGHTS_DRAFT = {
    "EquiShift": (1, 1, 1, "MAX"),
    "ToShift":   (1, 4, 2, "AVG"),
    "EWShift":   (1, 8, 0, "AVG"),
    "ECShift":   (1, 0, 4, "AVG"),
    "EnShift":   (1, 0, 0, "AVG"),
    "WaShift":   (0, 1, 0, "AVG"),
    "CaShift":   (0, 0, 1, "AVG"),
}
