#!/bin/env python3

import matplotlib.pyplot as plt
plt.style.use("../../../../matplotlibrc")
import numpy as np
import os
import re
from pathlib import Path
from scipy.optimize import curve_fit
import dgillespie.mycolors

########################### properties for plotting ############################
columnwidth_inch = 3.4  # single column width in RevTeX (in inches)
pagewidth_inch = 7.0    # double column width in RevTeX (in inches)
fig_width = pagewidth_inch / 3
fig_height = pagewidth_inch / 3 * 0.7

############################### read benchmark data #############################
def read_data(path_datadir, pattern_filename):
    filenames = [
        filename
        for filename in os.listdir(path_datadir)
        if re.match(pattern_filename, filename)
    ]
    filenames = sorted(
        filenames,
        key=lambda filename: int(
            re.fullmatch(pattern_filename, filename).group(1)
        ),
    )
    results = [
        np.load(path_datadir / filename)
        for filename in filenames
    ]

    return {
        "N_runs_in": np.array([result["N_runs_in"] for result in results]),
        "runtimes": np.array([result["runtime_median"] for result in results]),
        "msess_o": np.array([
            np.sqrt(result["mses_o"][0]**2 + result["mses_o"][1]**2) for result in results]),
        "dmses_avg_stds": np.array([
            np.std(result["dmse_avgs"], axis=0)[0]
            for result in results
        ]),
    }


data_by_estimator = {
    "GSST": read_data(
        Path("./data_GSST__pareto"),
        r"timing_n_(\d+).npz",
    ),
    "SF": read_data(
        Path("./data_SF"),
        r"timing_n_(\d+).npz",
    ),
    "AP": read_data(
        Path("./data_AP"),
        r"timing_n_(\d+).npz",
    ),
    "FD": read_data(
        Path("./data_FD"),
        r"timing_n_(\d+).npz",
    ),
}
display_labels = {
    "GSST": "GS-ST",
    "SF": "SF",
    "AP": "AP",
    "FD": "FD",
}


######################## fit runtime as a function of runs ######################
def linear_function(x, a, b):
    return a * x + b


def linear_function_log_output(x, a, b):
    return np.log(linear_function(x, a, b))


def fit_runtime(data):
    x = np.asarray(data["N_runs_in"], dtype=float)
    y = np.asarray(data["runtimes"], dtype=float)

    # Constrain 0 <= offset < the smallest measured runtime.
    offset_upper = np.min(y) * (1 - 1e-2)
    slope0 = max((y[-1] - y[0]) / (x[-1] - x[0]), 1e-12)
    offset0 = offset_upper / 2

    return curve_fit(
        linear_function_log_output,
        x,
        np.log(y),
        p0=(slope0, offset0),
        bounds=([0.0, 0.0], [np.inf, offset_upper]),
    )[0]


runtime_fit_params = {
    estimator: fit_runtime(data)
    for estimator, data in data_by_estimator.items()
}

offset_times = {
    estimator: params[1]
    for estimator, params in runtime_fit_params.items()
}

fit__runs2time = {
    estimator: linear_function(
        data["N_runs_in"],
        *runtime_fit_params[estimator],
    )
    for estimator, data in data_by_estimator.items()
}

######################## fit MSE as function of runtime ########################
def fit_prefactor(xs, ys):
    # Fit log(MSE) = -log(runtime) + b.
    xavg = np.mean(xs)
    yavg = np.mean(ys)
    return 1, yavg - xavg


estimators_for_runtime_range = ["GSST", "SF", "AP", "FD"]
slices_for_runtime_range = {
    "GSST": slice(1,-1),
    "SF": slice(1,None),
    "AP": slice(1,None),
    "FD": slice(1,None),
}
adjusted_runtimes = np.concatenate([
    data_by_estimator[estimator]["runtimes"][slices_for_runtime_range[estimator]]
    - offset_times[estimator]
    for estimator in estimators_for_runtime_range
])
runtimes_cont = np.logspace(
    np.log10(np.min(adjusted_runtimes)),
    np.log10(np.max(adjusted_runtimes)),
)

fits = {
    estimator: np.exp(
        linear_function(
            -np.log(runtimes_cont),
            *fit_prefactor(
                -np.log(
                    data_by_estimator[estimator]["runtimes"]
                    - offset_times[estimator]
                ),
                np.log(data_by_estimator[estimator]["msess_o"]),
            ),
        )
    )
    for estimator in data_by_estimator
}

######################### plot raw runtime comparison ##########################
plot_slices = {
    "GSST": slice(1,-1),
    "SF": slice(1,None),
    "AP": slice(1,None),
    "FD": slice(1,None),
}
colors = {
    "GSST": "gsst0",
    "SF": "sf0",
    "AP": "AP0",
    "FD": "black",
}

fig, ax = plt.subplots(
    figsize=(fig_width, fig_height),
    constrained_layout=True,
)
for estimator, index in plot_slices.items():
    data = data_by_estimator[estimator]
    ax.loglog(
        data["runtimes"][index],
        data["msess_o"][index],
        marker="s",
        linestyle="",
        color=colors[estimator],
        label=estimator,
    )

ax.set_xlabel("runtime (s)")
ax.set_ylabel("MSE")
ax.set_ylim(np.array([1.0, 5.0]) * ax.get_ylim())
ax.legend(
    ncols=2,
    handletextpad=0.5,
    handlelength=0.5,
    columnspacing=0.7,
    loc=1,
    bbox_to_anchor=(1.05, 1.02),
)
plt.show()

#################### plot runtime comparison minus overhead ####################
fig, ax = plt.subplots(
    figsize=(fig_width, fig_height),
    constrained_layout=True,
)
for estimator, index in plot_slices.items():
    data = data_by_estimator[estimator]
    ax.plot(
        data["runtimes"][index] - offset_times[estimator],
        data["msess_o"][index],
        marker="s",
        linestyle="",
        color=colors[estimator],
        label=display_labels[estimator],
    )
    ax.plot(
        runtimes_cont,
        fits[estimator],
        linestyle="--",
        color=colors[estimator],
    )
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_ylim(np.array([1., 3.])*ax.get_ylim())
ax.set_xlabel("runtime - execution overhead (s)")
ax.set_ylabel("MSE")
ax.legend(
    loc=1,
    bbox_to_anchor=(1.03, 1.03),
    ncols=2,
    handletextpad=0.5,
    handlelength=0.5,
    columnspacing=0.7,
)

fig.savefig('./benchmark_timing.pdf')
plt.show()
