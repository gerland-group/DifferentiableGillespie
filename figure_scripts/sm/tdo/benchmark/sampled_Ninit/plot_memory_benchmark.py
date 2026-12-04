#!/bin/env python3

from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
plt.style.use('../../../../matplotlibrc')
import numpy as np
import os
import re
from pathlib import Path
import dgillespie.mycolors

########################### properties for plotting ############################
columnwidth_inch = 3.4 # single column width in RevTeX (in inches)
pagewidth_inch = 7.0 # double column width in RevTeX (in inches)
fig_width = pagewidth_inch * 1/3
fig_height = pagewidth_inch * 1/3 * 0.7

def read_data(path_datadir, pattern_filename):
    # list the filenames
    filenames_mem = [
        el for el in os.listdir(path_datadir) 
        if re.match(pattern_filename, el)
    ]
    filenames_mem = sorted(
        filenames_mem, 
        key = lambda el: 
            int(re.fullmatch(pattern_filename, el).group(1))
    )
    # load the memory-profiling results
    results_mem = [
        np.load(path_datadir / filename) for filename in filenames_mem
    ]
    # number of trajectories
    N_runs_mem = np.array([
        result['N_runs_in'] for result in results_mem
    ])
    # load the timing-profiling results
    pattern_filename_time = re.sub(r'memory', "timing", pattern_filename)
    filenames_time = [
        el for el in os.listdir(path_datadir) 
        if re.match(pattern_filename_time, el)
    ]
    filenames_time = sorted(
        filenames_time, 
        key = lambda el: 
            int(re.fullmatch(pattern_filename_time, el).group(1))
    )
    # load the time-profiling results
    results_time = [
        np.load(path_datadir / filename) for filename in filenames_time
    ]
    # number of trajetories
    N_runs_time = np.array([
        result['N_runs_in'] for result in results_time
    ])
    N_runs = np.intersect1d(N_runs_mem, N_runs_time)

    # memory consumption
    mems = np.array([
        result['memory_peaks'][0] / 2**20 for result in results_mem
        if result["N_runs_in"] in N_runs
    ])
    # mSE
    msess_o = np.array([
        result['mses_o'] for result in results_time
        if result['N_runs_in'] in N_runs
    ])
    
    return {
        "N_runs_in": N_runs,
        "memory": mems,
        "msess_o": msess_o
    }

optimal_hyperparameters = np.load('./optimal_hyperparameters.npz')
gsst_settings = []
for iN in range(len(optimal_hyperparameters['N_runs_ins'])):
    gsst_settings.append(
        (optimal_hyperparameters['N_runs_ins'][iN], 
        optimal_hyperparameters['tau_mol_opts'][iN],
        optimal_hyperparameters['tau_time_opts'][iN])
    )

data_GSST_A = read_data(
    path_datadir = Path('./data_GSST_t=0.10'), 
    pattern_filename = r'memory_GSST_paretofront_n_(\d+).npz'
)
data_GSST_B = read_data(
    path_datadir = Path('./data_GSST_t=0.10'), 
    pattern_filename = r'memory_GSST_B_n_(\d+).npz'
)
data_GSST_C = read_data(
    path_datadir = Path('./data_GSST_t=0.10'), 
    pattern_filename = r'memory_GSST_C_n_(\d+).npz'
)
data_SF = read_data(
    path_datadir = Path('./data_SF_t=0.10'), 
    pattern_filename = r'memory_n_(\d+).npz'
)
data_AP = read_data(
    path_datadir = Path('./data_AP_t=0.10'), 
    pattern_filename = r'memory_n_(\d+).npz'
)
data_FD = read_data(
    path_datadir = Path('./data_FD_t=0.10'), 
    pattern_filename = r'memory_n_(\d+).npz'
)

######################## subtract constant time offset #########################
# NB: overhead (e.g., sharing data between GPU and CPU) causes constant runtime offset,
# runtime = slope N_runs + offset 

def linear_function(x, a, b):
    return a*x + b

def linear_function_log_output(x, a, b):
    return np.log(a*x + b)

from scipy.optimize import curve_fit

offset_memory = {
    'GSST_A': curve_fit(linear_function_log_output, 
                        data_GSST_A['N_runs_in'], np.log(data_GSST_A['memory'])
    )[0][1],
    'GSST_B': curve_fit(linear_function_log_output, 
                        data_GSST_B['N_runs_in'], np.log(data_GSST_B['memory'])
    )[0][1],
    'GSST_C': curve_fit(linear_function_log_output, 
                        data_GSST_C['N_runs_in'], np.log(data_GSST_C['memory'])
    )[0][1],
    'SF': curve_fit(linear_function_log_output, 
                    data_SF['N_runs_in'], np.log(data_SF['memory'])
    )[0][1],
    'AP': curve_fit(linear_function_log_output, 
                    data_AP['N_runs_in'], np.log(data_AP['memory'])
    )[0][1],
    'FD': curve_fit(linear_function_log_output, 
                    data_FD['N_runs_in'], np.log(data_FD['memory'])
    )[0][1],
}

fit__runs2mem = {
    'GSST_A': linear_function(
        data_GSST_A['N_runs_in'], 
        *curve_fit(linear_function_log_output, 
                        data_GSST_A['N_runs_in'], np.log(data_GSST_A['memory'])
        )[0]
    ),
    'GSST_B': linear_function(
        data_GSST_B['N_runs_in'], 
        *curve_fit(linear_function_log_output, 
                   data_GSST_B['N_runs_in'], np.log(data_GSST_B['memory'])
        )[0]
    ),
    'GSST_C': linear_function(
        data_GSST_C['N_runs_in'], 
        *curve_fit(linear_function_log_output, 
                        data_GSST_C['N_runs_in'], np.log(data_GSST_C['memory'])
        )[0]
    ),
    'SF': linear_function(
        data_SF['N_runs_in'], 
        *curve_fit(linear_function_log_output, 
                   data_SF['N_runs_in'], np.log(data_SF['memory'])
        )[0]
    ),
    'AP': linear_function(
        data_AP['N_runs_in'], 
        *curve_fit(linear_function_log_output, 
                   data_AP['N_runs_in'], np.log(data_AP['memory'])
        )[0]
    ),
    'FD': linear_function(
        data_FD['N_runs_in'], 
        *curve_fit(linear_function_log_output, 
                   data_FD['N_runs_in'], np.log(data_FD['memory'])
        )[0]
    ),
}


############################## fit the prefactor ###############################
def fit_prefactor(xs, ys):
    # y = x + b
    xavg = np.mean(xs)
    yavg = np.mean(ys)
    a = 1
    b = yavg - xavg
    return a, b

mems_cont = np.logspace(
    np.log10(
        np.min([*data_GSST_A["memory"]-offset_memory['GSST_A'],
                *data_GSST_B["memory"]-offset_memory['GSST_B'],
                *data_GSST_C["memory"]-offset_memory['GSST_C'],
                *data_SF["memory"]-offset_memory['SF'],
                *data_AP["memory"]-offset_memory['AP'],
                *data_FD["memory"]-offset_memory['FD'],
            ])
    ), 
    np.log10(
        np.max([*data_GSST_A["memory"]-offset_memory['GSST_A'],
                *data_GSST_B["memory"]-offset_memory['GSST_B'],
                *data_GSST_C["memory"]-offset_memory['GSST_C'],
                *data_SF["memory"]-offset_memory['SF'],
                *data_AP["memory"]-offset_memory['AP'],
                *data_FD["memory"]-offset_memory['FD'],
            ])
    ), 
)

fits = {
    "GSST_A": 
    np.exp(linear_function(-np.log(mems_cont), 
        *fit_prefactor(-np.log(data_GSST_A["memory"]-offset_memory['GSST_A']), 
             np.log(data_GSST_A["msess_o"][:,0]))
    )), 
    "GSST_B": 
    np.exp(linear_function(-np.log(mems_cont), 
        *fit_prefactor(-np.log(data_GSST_B["memory"]-offset_memory['GSST_B']), 
             np.log(data_GSST_B["msess_o"][:,0]))
    )), 
    "GSST_C": 
    np.exp(linear_function(-np.log(mems_cont), 
        *fit_prefactor(-np.log(data_GSST_C["memory"]-offset_memory['GSST_C']), 
             np.log(data_GSST_C["msess_o"][:,0]))
    )), 
    "SF": 
    np.exp(linear_function(-np.log(mems_cont), 
        *fit_prefactor(-np.log(data_SF["memory"]-offset_memory['SF']), 
             np.log(data_SF["msess_o"][:,0]))
    )),
    "AP":
    np.exp(linear_function(-np.log(mems_cont), 
        *fit_prefactor(-np.log(data_AP["memory"]-offset_memory['AP']), 
             np.log(data_AP["msess_o"][:,0]))
    )),
    "FD": 
    np.exp(linear_function(-np.log(mems_cont), 
        *fit_prefactor(-np.log(data_FD["memory"]-offset_memory['FD']), 
             np.log(data_FD["msess_o"][:,0]))
    )),
}

######################### plot raw runtime comparison ##########################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(data_GSST_A["memory"], data_GSST_A["msess_o"],
        marker='s', linestyle='', color='gsst0', label='GS-ST')
ax.plot(data_SF["memory"], data_SF["msess_o"],
        marker='s', linestyle='', color='sf0', label='SF')
ax.plot(data_AP["memory"], data_AP["msess_o"], 
        marker='s', linestyle='', color='AP0', label='AP')
ax.plot(data_FD["memory"], data_FD["msess_o"],
        marker='s', linestyle='', color='black', label='FD')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel(r'memory (MiB)')
ax.set_ylabel('MSE')
ax.legend(ncols=2, handletextpad=0.5, handlelength=0.5)
plt.show()

#################### plot runtime comparison minus overhead ####################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(data_GSST_A["memory"][1:]-offset_memory['GSST_A'], data_GSST_A["msess_o"][1:],
        marker='s', linestyle='', color='gsst0')
ax.plot(data_SF["memory"][1:]-offset_memory['SF'], data_SF["msess_o"][1:],
        marker='s', linestyle='', color='sf0')
ax.plot(mems_cont, fits["SF"], linestyle='dashed', color='SF0')
ax.plot(data_AP["memory"][1:]-offset_memory['AP'], data_AP["msess_o"][1:], 
        marker='s', linestyle='', color='AP0')
ax.plot(mems_cont, fits["AP"], linestyle='dashed', color='AP0')
ax.plot(data_FD["memory"][1:]-offset_memory['FD'], data_FD["msess_o"][1:],
        marker='s', linestyle='', color='black')
ax.plot(mems_cont, fits["FD"], linestyle='dashed', color='black')
handles = [
    Line2D([], [], marker='s', linestyle='', color='gsst0'),
    Line2D([], [], marker='s', linestyle='', color='sf0'),
    Line2D([], [], marker='s', linestyle='', color='ap0'),
    Line2D([], [], marker='s', linestyle='', color='black'),
]
labels = ['GS-ST', 'SF', 'AP', 'FD']
ax.legend(
    handles, labels, ncols=2, handletextpad=0.5, handlelength=0.5, 
    columnspacing=0.7
)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel(r'memory - execution overhead (MiB)')
ax.set_ylabel('MSE')
fig.savefig('./benchmark_memory_overhead_subtracted.pdf')
plt.show()

######################### rationalize the GSST optimum #########################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()

ax.plot(
    data_GSST_B['memory']-offset_memory['GSST_A'], 
    data_GSST_B['msess_o'], marker='s', color='gsst1', linestyle=''
)
ax.plot(
    data_GSST_B['memory']-offset_memory['GSST_A'],
    np.mean(data_GSST_B['msess_o']) * np.ones_like(data_GSST_B['memory']),
    linestyle='dashed'
)
ax.plot(
    data_GSST_C['memory']-offset_memory['GSST_C'], 
    data_GSST_C['msess_o'], marker='s', color='grey', linestyle=''
)
ax.plot(
    mems_cont[13:], fits['GSST_C'][13:], 
    color='grey', linestyle='dashed'
)
ax.plot(
    data_GSST_A['memory']-offset_memory['GSST_A'], 
    data_GSST_A['msess_o'], marker='s', color='gsst0', linestyle=''
)
handles = [
    Line2D([], [], color='gsst0', marker='s', linestyle=''),
    Line2D([], [], color='gsst1', marker='s', linestyle=''),
    Line2D([], [], color='grey', marker='s', linestyle=''),
]
labels = [
    'optimum', 
    r'$\tau$=%1.2f, $\tau_{\rm time}$=%1.3f' %(1.8556410847630591, 0.02625627819181305),
    r'$\tau$=%1.2f, $\tau_{\rm time}$=%1.3f' %(1.3471288257976297, 0.0016326194826060754)
]
ax.legend(handles, labels, loc=3, bbox_to_anchor=(-0.03, -0.05), 
          handletextpad=0.5, handlelength=0.5)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_ylim(np.array([0.4, 1.]) * ax.get_ylim())
ax.set_xlabel(r'memory - execution overhead (MiB)')
ax.set_ylabel('MSE')
plt.show()
