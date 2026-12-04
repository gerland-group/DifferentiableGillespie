#!/bin/env python3

import matplotlib.pyplot as plt
plt.style.use("../../../../matplotlibrc")
import numpy as np
from pathlib import Path
import re
import dgillespie.mycolors
from scipy.optimize import curve_fit

########################### properties for plotting ############################
columnwidth_inch = 3.4  # single column width in RevTeX (in inches)
pagewidth_inch = 7.0    # double column width in RevTeX (in inches)
fig_width = pagewidth_inch / 3
fig_height = pagewidth_inch / 3 * 0.7


############################### load shared info ###############################
with np.load("./shared_info__Nin_5000000__Nout_10.npz") as shared_data:
    ts_eval = shared_data["ts_eval"]


############################## benchmark data ##################################
# Memory runs and timing runs are saved separately. The timing files provide
# mses_o, while the memory files provide memory_peaks; join them by N_runs_in.
data_by_estimator = {
    "GS-ST": {
        "memory_dir": Path("./data_GSST__pareto"),
        "mse_dir": Path("./data_GSST__pareto"),
        "color": "gsst0",
    },
    "SF": {
        "memory_dir": Path("./data_SF"),
        "mse_dir": Path("./data_SF"),
        "color": "sf0",
    },
    "AP": {
        "memory_dir": Path("./data_AP"),
        "mse_dir": Path("./data_AP"),
        "color": "ap0",
    },
    "FD": {
        "memory_dir": Path(f"./data_FD"),
        "mse_dir": Path("./data_FD"),
        "color": "black",
    },
}


def read_memory_data(directory):
    memory_by_runs = {}
    pattern = re.compile(r"memory_n_(\d+)\.npz")

    for filepath in directory.iterdir():
        match = pattern.fullmatch(filepath.name)
        if match is None:
            continue

        with np.load(filepath) as result:
            n_runs = int(result["N_runs_in"])
            memory_peaks = np.asarray(result["memory_peaks"], dtype=float)
            memory_by_runs[n_runs] = np.median(memory_peaks) / 2**20

    return memory_by_runs


def read_mse_data(directory):
    mse_by_runs = {}
    pattern = re.compile(r"timing_n_(\d+)\.npz")

    for filepath in directory.iterdir():
        match = pattern.fullmatch(filepath.name)
        if match is None:
            continue

        with np.load(filepath) as result:
            n_runs = int(result["N_runs_in"])
            # Match plot_timing_benchmark.py: use the first MSE component.
            mse_by_runs[n_runs] = float(
                np.sqrt(result['mses_o'][0]**2 + result['mses_o'][1]**2)
            )
    return mse_by_runs


########################### join memory and MSE data ###########################
for estimator, data in data_by_estimator.items():
    if not data["memory_dir"].exists():
        print(f"{estimator}: skipping; memory data directory not found: {data['memory_dir']}")
        continue

    memory_by_runs = read_memory_data(data["memory_dir"])
    mse_by_runs = read_mse_data(data["mse_dir"])
    common_runs = sorted(memory_by_runs.keys() & mse_by_runs.keys())

    if not memory_by_runs:
        print(f"{estimator}: skipping; no memory result files found in {data['memory_dir']}")
        continue
    if not common_runs:
        print(f"{estimator}: skipping; no matching memory and timing N_runs_in values")
        continue

    missing_mse = sorted(memory_by_runs.keys() - mse_by_runs.keys())
    if missing_mse:
        print(
            f"{estimator}: skipping memory results without matching MSE "
            f"timing data: {missing_mse}"
        )

    # sort points by MSE so the connecting line is drawn in order
    points = sorted(
        (mse_by_runs[n_runs], memory_by_runs[n_runs], n_runs)
        for n_runs in common_runs
    )
    data["mses_o"] = np.array([point[0] for point in points])
    data["memory_mib"] = np.array([point[1] for point in points])
    data["N_runs_in"] = np.array([point[2] for point in points])

plot_data_by_estimator = {
    estimator: data
    for estimator, data in data_by_estimator.items()
    if "mses_o" in data
}

####################### fit overhead as a function of runs #####################
def linear_function(x, a, b):
    return a * x + b


def linear_function_log_output(x, a, b):
    return np.log(linear_function(x, a, b))


def fit_memory(data):
    x = np.asarray(data["N_runs_in"], dtype=float)
    y = np.asarray(data["memory_mib"], dtype=float)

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

memory_fit_params = {
    estimator: fit_memory(data)
    for estimator, data in data_by_estimator.items()
}

offset_memory = {
    estimator: params[1]
    for estimator, params in memory_fit_params.items()
}

fit__runs2memory = {
    estimator: linear_function(
        data["N_runs_in"],
        *memory_fit_params[estimator],
    )
    for estimator, data in data_by_estimator.items()
}

############################## fit the prefactor ###############################
def fit_prefactor(xs, ys):
    # Fit log(MSE) = -log(memory) + b, i.e. MSE is proportional to 1/memory.
    xavg = np.mean(xs)
    yavg = np.mean(ys)
    return 1, yavg - xavg

slices_for_memory_range = {
    "GS-ST": slice(1,-1),
    "SF": slice(1,None),
    "AP": slice(1,None),
    "FD": slice(1,None),
}
adjusted_memories = np.concatenate([
    data_by_estimator[estimator]["memory_mib"][slices_for_memory_range[estimator]]
    - offset_memory[estimator]
    for estimator in data_by_estimator.keys()
])
memories_cont = np.logspace(
    np.log10(np.min(adjusted_memories)),
    np.log10(np.max(adjusted_memories)),
)

fits = {
    estimator: np.exp(
        linear_function(
            -np.log(memories_cont),
            *fit_prefactor(
                -np.log(
                    data_by_estimator[estimator]["memory_mib"]
                    - offset_memory[estimator]
                ),
                np.log(data_by_estimator[estimator]["mses_o"]),
            ),
        )
    )
    for estimator in data_by_estimator
}

# all_memory = np.concatenate([
#     data["memory_mib"]
#     for data in plot_data_by_estimator.values()
# ])
# memory_cont = np.logspace(
#     np.log10(np.min(all_memory)),
#     np.log10(np.max(all_memory)),
# )
# fits = {}
# for estimator, data in plot_data_by_estimator.items():
#     memory = data["memory_mib"]
#     fits[estimator] = np.exp(
#         linear_function(
#             -np.log(memory_cont),
#             *fit_prefactor(-np.log(memory), np.log(data["mses_o"])),
#         )
#     )


######################## plot memory consumption vs MSE ########################
plot_slices = {
    "GS-ST": slice(2,None),
    "SF": slice(1,None),
    "AP": slice(1,None),
    "FD": slice(1,None),
}


fig, ax = plt.subplots(
    figsize=(fig_width, fig_height),
    constrained_layout=True,
)

for estimator, data in plot_data_by_estimator.items():
    ax.plot(
        data["memory_mib"][plot_slices[estimator]],
        data["mses_o"][plot_slices[estimator]],
        marker="s",
        linestyle="",
        color=data["color"],
        label=estimator,
    )
    ax.plot(
        memories_cont,
        fits[estimator],
        linestyle="--",
        color=data["color"],
    )

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("memory - execution overhead (MiB)")
ax.set_ylabel("MSE")
all_mses = np.concatenate([
    data["mses_o"]
    for data in plot_data_by_estimator.values()
])
ax.set_ylim(np.array([0.25, 1.]) * ax.get_ylim())
ax.legend(
    loc="lower left",
    bbox_to_anchor=(-0.04, -0.05),
    ncols=2,
    handletextpad=0.5,
    handlelength=0.8,
    columnspacing=0.55,
)
fig.savefig('./benchmark_memory.pdf')
plt.show()
