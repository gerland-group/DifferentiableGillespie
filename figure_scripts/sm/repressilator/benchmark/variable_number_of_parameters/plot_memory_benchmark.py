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

############################## load memory data #################################
for estimator, data in data_by_estimator.items():
    files = sorted(
        data["directory"].glob("memory_p_*.npz"),
        key=lambda filepath: int(filepath.stem.split("_")[-1]),
    )
    results = [np.load(filepath) for filepath in files]
    data["N_parameters"] = np.array([
        result["N_parameters"] for result in results
    ])
    # Plot all memory quantities in MiB. Older result files do not contain
    # memory_sumrequested, so leave those values as NaN until rerun.
    data["memory_peakinuse_mib"] = np.array([
        np.median(
            result["memory_peakinuse"]
            if "memory_peakinuse" in result.files
            else result["memory_peaks"]
        ) / 2**20
        for result in results
    ])
    data["memory_sumrequested_mib"] = np.array([
        np.median(result["memory_sumrequested"]) / 2**20
        if "memory_sumrequested" in result.files
        else np.nan
        for result in results
    ])

estimator_names = list(data_by_estimator)

################################## plotting #####################################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()

for estimator in estimator_names:
    data = data_by_estimator[estimator]
    if data["N_parameters"].size == 0:
        continue

    valid = np.isfinite(data["memory_sumrequested_mib"])
    x = data["N_parameters"][valid]
    y = data["memory_sumrequested_mib"][valid]
    if x.size == 0:
        continue

    ax.plot(
        x, y,
        marker="s", linestyle="", color=data["color"],
        label=f"{estimator}",
    )

    if x.size >= 2:
        slope, offset = np.polyfit(x, y, 1)
        x_fit = np.linspace(x.min(), x.max(), 100)
        ax.plot(
            x_fit,
            slope * x_fit + offset,
            linestyle="--",
            color=data["color"],
        )

ax.set_xlabel("number of parameters")
ax.set_ylabel("requested memory (MiB)")
ax.legend(ncols=2, handletextpad=0.5, handlelength=0.5, columnspacing=0.7)
fig.savefig("./memory_v_parameternumber__fixed_N_runs.pdf")
plt.show()
