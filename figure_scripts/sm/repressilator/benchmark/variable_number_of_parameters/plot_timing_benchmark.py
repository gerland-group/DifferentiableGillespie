#!/bin/env python3

import matplotlib.pyplot as plt
plt.style.use("../../../../matplotlibrc")
import numpy as np
from pathlib import Path
import dgillespie.mycolors

########################### properties for plotting ############################
columnwidth_inch = 3.4  # single column width in RevTeX (in inches)
pagewidth_inch = 7.0    # double column width in RevTeX (in inches)
fig_width = pagewidth_inch / 3
fig_height = pagewidth_inch / 3 * 0.7

############################### benchmark data ##################################
data_by_estimator = {
    "GS-ST": {
        "directory": Path("./data_GSST"),
        "color": "gsst0",
    },
    "SF": {
        "directory": Path("./data_SF"),
        "color": "sf0",
    },
    "AP": {
        "directory": Path("./data_AP"),
        "color": "ap0",
    },
    "FD": {
        "directory": Path("./data_FD"),
        "color": "black",
    },
}


############################### load timing data ################################
for estimator, data in data_by_estimator.items():
    files = sorted(
        data["directory"].glob("timing_p_*.npz"),
        key=lambda filepath: int(filepath.stem.split("_")[-1]),
    )
    results = [np.load(filepath) for filepath in files]
    data["N_parameters"] = np.array([
        result["N_parameters"] for result in results
    ])
    data["runtime_medians"] = np.array([
        result["runtime_median"] for result in results
    ])
    data["runtime_q10"] = np.array([
        result["runtime_q10"] for result in results
    ])
    data["runtime_q90"] = np.array([
        result["runtime_q90"] for result in results
    ])


############################## fit timing curves ###############################
estimator_names = list(data_by_estimator)
fit_parameters = {
    estimator: np.full(2, np.nan) for estimator in estimator_names
}

for estimator in estimator_names:
    data = data_by_estimator[estimator]
    if data["N_parameters"].size >= 2:
        # Fit runtime = slope * number_of_parameters + offset.
        fit_parameters[estimator] = np.polyfit(
            data["N_parameters"], data["runtime_medians"], 1
        )

################################## plotting #####################################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()

for estimator in estimator_names:
    
    data = data_by_estimator[estimator]
    if data["N_parameters"].size == 0:
        continue

    ax.plot(
        data["N_parameters"], data["runtime_medians"],
        marker="s", linestyle="", color=data["color"], label=estimator,
    )

    if np.isnan(fit_parameters[estimator]).any():
        continue

    slope, offset = fit_parameters[estimator]
    x_fit = np.linspace(data["N_parameters"].min(), data["N_parameters"].max(), 100)
    ax.plot(
        x_fit, slope * x_fit + offset,
        linestyle="dashed", color=data["color"]
    )

ax.set_xlabel("number of parameters")
ax.set_ylabel("runtime (s)")
ax.legend(ncols=2, handletextpad=0.5, handlelength=0.5, columnspacing=0.7)
fig.savefig('./runtime_v_parameternumber__fixed_N_runs.pdf')
plt.show()
