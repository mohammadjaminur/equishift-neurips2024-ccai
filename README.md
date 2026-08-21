# EquiShift: Equity-Aware Spatial-Temporal Workload Shifting for Sustainable AI Data Centers

[![License: MIT](https://img.shields.io/badge/license-MIT-brightgreen.svg)](LICENSE)
[![Workshop](https://img.shields.io/badge/NeurIPS%202024-CCAI%20Workshop-blue.svg)](https://ccai-papers.s3.us-east-1.amazonaws.com/neurips2024/33/paper.pdf)

Official implementation and experiment artifact for the paper:

> **Equity-Aware Spatial-Temporal Workload Shifting for Sustainable AI Data Centers**
> Mohammad Jaminur Islam, Shaolei Ren
> University of California, Riverside
> *Tackling Climate Change with Machine Learning*, Workshop at NeurIPS 2024
> [[PDF]](https://ccai-papers.s3.us-east-1.amazonaws.com/neurips2024/33/paper.pdf)

## Highlights

- **`EquiShift`**: an MPC-based geographical load balancing (GLB) algorithm that shifts delay-tolerant AI workloads across `N=10` data centers to minimize energy cost while minimizing the **maximum** (minimax-fair) water and carbon footprint across regions.
- Solves the equity-weighted objective online at every timestep with only a limited prediction window (`κ_w`, `κ_c` control the water/carbon equity trade-off), avoiding the need for complete future information.
- Benchmarked against an offline oracle (`EquiShift-Offline`) and six baseline GLB heuristics — `EnShift`, `WaShift`, `CaShift`, `EWShift`, `ECShift`, `ToShift` — each optimizing a different subset of energy/water/carbon objectives (see `config.yaml`).
- Includes a full robustness study over prediction error and prediction-window length, and an extended experiment on a real Alibaba PAI GPU-cluster workload trace (2020).

## Repository structure

```
equishift-neurips2024-ccai/
├── MPC/                          # Main experiment: EquiShift (MPC) pipeline
│   ├── MPC_Exact_Offline.ipynb              # Offline oracle + MPC-exact run, fixed κ_w/κ_c   (Table 1, Fig. 1)
│   ├── MPC_Exact_Offline_Varied_Param.ipynb # Same, swept over κ_w/κ_c                        (Fig. 2)
│   ├── MPC_Zero.ipynb                       # MPC with zero lookahead (no prediction), fixed κ_w/κ_c
│   ├── MPC_Zero_Varied_Param.ipynb          # Same, swept over κ_w/κ_c
│   ├── MPC_Error_Data_Gen.ipynb             # Generates noisy price/water/carbon/workload data
│   ├── MPC_Error.ipynb                      # Prediction-error x window-length sweep, fixed κ_w/κ_c (Fig. 3)
│   ├── MPC_Error_Varied_Param.ipynb         # Prediction-error x window-length x κ_w/κ_c sweep
│   ├── Plot_Fixed_Param_Subplot.ipynb       # Figures for the fixed-parameter results
│   └── Plot_Varied_Param_subplot.ipynb      # Figures for the parameter-sweep results
├── Offline_solver/
│   └── offline_cc.ipynb          # EquiShift-Offline oracle + all baselines (Table 1 reference point)
├── Extended-Experiment/          # Appendix C: Alibaba PAI 2020 GPU-cluster workload trace
│   ├── GLB_Offline.ipynb                    # Offline oracle + baselines on the 2020 trace
│   ├── GLB_MPC_Exact.ipynb                  # EquiShift (MPC) on the 2020 trace
│   ├── GLB_MPC_Zero.ipynb                   # Zero-lookahead MPC on the 2020 trace
│   ├── GLB_MPC_Error.ipynb                  # Prediction-error sweep on the 2020 trace
│   └── Plot_exteneded_F.ipynb               # Figures for the extended experiment (Table 4, Fig. 4)
├── utils/
│   ├── optimizer.py               # cvxpy solvers, parameterized by num_loc — used by Extended-Experiment/
│   ├── solve.py                   # cvxpy solvers, hardcoded to 10 locations — used by MPC/ and Offline_solver/
│   └── dataloader.py              # WUE/CUE/electricity-price loaders
├── scripts/
│   └── generate_synthetic_data.py # Produces the synthetic placeholder data under data/ (see "Data" below)
├── data/                          # Synthetic placeholder data matching the real pipeline's schema
├── config.yaml                    # Reference parameter values (documentation only — see "Configuration")
├── requirements.txt
└── LICENSE
```

`utils/optimizer.py` and `utils/solve.py` both implement the same MPC/offline solvers but with different call signatures (`optimizer.py` takes an explicit `num_loc`; `solve.py` hardcodes 10 locations) — this mirrors how the original research code is organized, and both are kept rather than merged.

## Installation

Requires Python ≥ 3.9.

```bash
git clone https://github.com/mohammadjaminur/equishift-neurips2024-ccai.git
cd equishift-neurips2024-ccai
python -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt
```

`cvxpy` is the core dependency (all offline/MPC solvers are formulated and solved as convex programs).

## Data

The electricity price, water/carbon-intensity, and workload measurements used in the paper are proprietary and are **not** distributed in this repository. `data/` instead ships synthetic placeholder data — same file layout, column schema, and array shapes the notebooks expect, populated with randomly generated values via `scripts/generate_synthetic_data.py` — so the full pipeline can be run and inspected end-to-end. Results produced from this data will **not** reproduce the paper's reported numbers.

```bash
python scripts/generate_synthetic_data.py   # regenerates everything under data/
```

To reproduce the paper's actual results, replace the files under `data/` with your own real electricity price, weather/fuel-mix, and workload data in the same format (see the column headers in any shipped CSV, or `utils/dataloader.py`), sourced e.g. from [EIA Open Data](https://www.eia.gov/opendata/), [ElectricityMaps](https://www.electricitymaps.com/data-portal/), the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/), and the Alibaba PAI GPU cluster trace (Weng et al., NSDI '22), consistent with the paper's data description.

`Offline_solver/offline_cc.ipynb` reads carbon data from `data/carbon/`, while `MPC/` notebooks read from `data/carbon_new/` — both folders are included so each notebook resolves as originally written.

Precomputed intermediate/output files (sweep results, `.mat`/`.pkl` outputs) are excluded and are regenerated automatically when you run the notebooks below.

## Configuration

`config.yaml` documents every parameter used to produce the paper's results — location lists, `κ_w`/`κ_c` values and sweep grids, prediction-window/error ranges, the six baselines' weight-multiplier definitions, and the raw-data paths each notebook reads. **The notebooks do not load this file** — they predate it and set these values inline in their own setup cells. Use `config.yaml` as the canonical reference, and edit the corresponding notebook cell directly (grep for `l_1`, `l_2`, `f_type`, or the relevant CSV path) to change a parameter.

## How to run

Launch Jupyter from the repository root so the notebooks' relative `data/...` paths resolve correctly:

```bash
jupyter lab
```

**Main experiment** (Section 4–5, Appendix A–B):
1. `MPC/MPC_Error_Data_Gen.ipynb` — generate noisy data for the prediction-error sweep.
2. `Offline_solver/offline_cc.ipynb` — compute the `EquiShift-Offline` oracle and all six baselines.
3. `MPC/MPC_Exact_Offline.ipynb` and `MPC/MPC_Exact_Offline_Varied_Param.ipynb` — run `EquiShift` (MPC, exact prediction) at fixed and swept `κ_w`/`κ_c`.
4. `MPC/MPC_Zero.ipynb` and `MPC/MPC_Zero_Varied_Param.ipynb` — zero-lookahead MPC baseline.
5. `MPC/MPC_Error.ipynb` and `MPC/MPC_Error_Varied_Param.ipynb` — prediction-error x window-length robustness sweep.
6. `MPC/Plot_Fixed_Param_Subplot.ipynb` and `MPC/Plot_Varied_Param_subplot.ipynb` — produce Table 1 and Figures 1–3.

**Extended experiment** (Appendix C, Alibaba PAI 2020 trace):
1. `Extended-Experiment/GLB_Offline.ipynb`
2. `Extended-Experiment/GLB_MPC_Exact.ipynb`
3. `Extended-Experiment/GLB_MPC_Zero.ipynb`
4. `Extended-Experiment/GLB_MPC_Error.ipynb`
5. `Extended-Experiment/Plot_exteneded_F.ipynb` — produces Table 4 and Figure 4.

> `Extended-Experiment/GLB_MPC_Zero.ipynb` and `GLB_MPC_Error.ipynb` use `κ_w=50, κ_c=350` as shipped, which does not match the `κ_w=15, κ_c=100` reported in Appendix C.2 (see `config.yaml`). Edit their `l_1`/`l_2` cells before running if you need results matching the paper's stated extended-experiment weights.

## Citation

```bibtex
@inproceedings{islam2024equishift,
  title     = {Equity-Aware Spatial-Temporal Workload Shifting for Sustainable AI Data Centers},
  author    = {Islam, Mohammad Jaminur and Ren, Shaolei},
  booktitle = {Tackling Climate Change with Machine Learning: Workshop at NeurIPS 2024},
  year      = {2024}
}
```

## Acknowledgement

This work was supported in part by the NSF under grant CCF-2324941.

## License

Released under the [MIT License](LICENSE).

## Contact

Mohammad Jaminur Islam — University of California, Riverside — [misla056@ucr.edu](mailto:misla056@ucr.edu)
