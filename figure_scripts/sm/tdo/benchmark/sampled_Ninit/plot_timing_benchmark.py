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
    filenames = [
        el for el in os.listdir(path_datadir) 
        if re.match(pattern_filename, el)
    ]
    filenames = sorted(
        filenames, 
        key = lambda el: 
            int(re.fullmatch(pattern_filename, el).group(1))
    )
    # load the results
    results = [
        np.load(path_datadir / filename) for filename in filenames
    ]
    # number of trajectories
    N_runs = np.array([
        result['N_runs_in'] for result in results
    ])
    # runtimes
    runtimes = np.array([
        result["runtime_median"] for result in results
    ])
    # mses
    msess_o = np.array([
        result['mses_o'] for result in results
    ])
    msess_i = np.array([
        result['mses_i'] for result in results
    ])
    # biases
    dNss_avg_avg = np.array([
        result['dNs_avg_avg'] for result in results
    ])
    dNs_ana = results[0]['dNs_ana']
    biases2 = (dNss_avg_avg - dNs_ana)**2
    # variances
    dNss_var_avg = np.array([
        result['dNs_var_avg'] for result in results
    ])
    dNss_avg_var = np.array([
        result['dNs_avg_std']**2 for result in results
    ])
    
    return {
        "N_runs_in": N_runs,
        "runtimes": runtimes,
        "msess_o": msess_o,
        "msess_i": msess_i,
        "dNss_avg_avg": dNss_avg_avg,
        "dNs_ana": dNs_ana,
        "biases2": biases2,
        "dNss_var_avg": dNss_var_avg,
        "dNss_avg_var": dNss_avg_var,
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
    pattern_filename = r'timing_GSST_paretofront_n_(\d+).npz'
)
data_GSST_B = read_data(
    path_datadir = Path('./data_GSST_t=0.10'), 
    pattern_filename = r'timing_GSST_B_n_(\d+).npz'
)
data_GSST_C = read_data(
    path_datadir = Path('./data_GSST_t=0.10'), 
    pattern_filename = r'timing_GSST_C_n_(\d+).npz'
)
data_SF = read_data(
    path_datadir = Path('./data_SF_t=0.10'), 
    pattern_filename = r'timing_n_(\d+).npz'
)
data_AP = read_data(
    path_datadir = Path('./data_AP_t=0.10'), 
    pattern_filename = r'timing_n_(\d+).npz'
)
data_FD = read_data(
    path_datadir = Path('./data_FD_t=0.10'), 
    pattern_filename = r'timing_n_(\d+).npz'
)

######################## subtract constant time offset #########################
# NB: overhead (e.g., sharing data between GPU and CPU) causes constant runtime offset,
# runtime = slope N_runs + offset 

def linear_function(x, a, b):
    return a*x + b

def linear_function_log_output(x, a, b):
    return np.log(a*x + b)

from scipy.optimize import curve_fit

offset_times = {
    'GSST_A': curve_fit(linear_function_log_output, 
                        data_GSST_A['N_runs_in'], np.log(data_GSST_A['runtimes'])
    )[0][1],
    'GSST_B': curve_fit(linear_function_log_output, 
                        data_GSST_B['N_runs_in'], np.log(data_GSST_B['runtimes'])
    )[0][1],
    'GSST_C': curve_fit(linear_function_log_output, 
                        data_GSST_C['N_runs_in'], np.log(data_GSST_C['runtimes'])
    )[0][1],
    'SF': curve_fit(linear_function_log_output, 
                    data_SF['N_runs_in'], np.log(data_SF['runtimes'])
    )[0][1],
    'AP': curve_fit(linear_function_log_output, 
                    data_AP['N_runs_in'], np.log(data_AP['runtimes'])
    )[0][1],
    'FD': curve_fit(linear_function_log_output, 
                    data_FD['N_runs_in'], np.log(data_FD['runtimes'])
    )[0][1],
}

fit__runs2time = {
    'GSST_A': linear_function(
        data_GSST_A['N_runs_in'], 
        *curve_fit(linear_function_log_output, 
                        data_GSST_A['N_runs_in'], np.log(data_GSST_A['runtimes'])
        )[0]
    ),
    'GSST_B': linear_function(
        data_GSST_B['N_runs_in'], 
        *curve_fit(linear_function_log_output, 
                   data_GSST_B['N_runs_in'], np.log(data_GSST_B['runtimes'])
        )[0]
    ),
    'GSST_C': linear_function(
        data_GSST_C['N_runs_in'], 
        *curve_fit(linear_function_log_output, 
                        data_GSST_C['N_runs_in'], np.log(data_GSST_C['runtimes'])
        )[0]
    ),
    'SF': linear_function(
        data_SF['N_runs_in'], 
        *curve_fit(linear_function_log_output, 
                   data_SF['N_runs_in'], np.log(data_SF['runtimes'])
        )[0]
    ),
    'AP': linear_function(
        data_AP['N_runs_in'], 
        *curve_fit(linear_function_log_output, 
                   data_AP['N_runs_in'], np.log(data_AP['runtimes'])
        )[0]
    ),
    'FD': linear_function(
        data_FD['N_runs_in'], 
        *curve_fit(linear_function_log_output, 
                   data_FD['N_runs_in'], np.log(data_FD['runtimes'])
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

slices = {
    'GSST_A': slice(1,None),
    'GSST_B': slice(1,None),
    'GSST_C': slice(1,None),
    'SF': slice(1, None),
    'AP': slice(1, None),
    'FD': slice(1, None)
}

runtimes_cont = np.logspace(
    np.log10(
        np.min([*data_GSST_A["runtimes"][slices['GSST_A']]-offset_times['GSST_A'],
                *data_GSST_B["runtimes"][slices['GSST_B']]-offset_times['GSST_B'],
                *data_GSST_C["runtimes"][slices['GSST_C']]-offset_times['GSST_C'],
                *data_SF["runtimes"][slices['SF']]-offset_times['SF'],
                *data_AP["runtimes"][slices['AP']]-offset_times['AP'],
                *data_FD["runtimes"][slices['FD']]-offset_times['FD'],
            ])
    ), 
    np.log10(
        np.max([*data_GSST_A["runtimes"][slices['GSST_A']]-offset_times['GSST_A'],
                *data_GSST_B["runtimes"][slices['GSST_B']]-offset_times['GSST_B'],
                *data_GSST_C["runtimes"][slices['GSST_C']]-offset_times['GSST_C'],
                *data_SF["runtimes"][slices['SF']]-offset_times['SF'],
                *data_AP["runtimes"][slices['AP']]-offset_times['AP'],
                *data_FD["runtimes"][slices['FD']]-offset_times['FD'],
            ])
    ), 
)

fits = {
    "GSST_A": 
    np.exp(linear_function(-np.log(runtimes_cont), 
        *fit_prefactor(-np.log(data_GSST_A["runtimes"]-offset_times['GSST_A']), 
             np.log(data_GSST_A["msess_o"][:,0]))
    )), 
    "GSST_B": 
    np.exp(linear_function(-np.log(runtimes_cont), 
        *fit_prefactor(-np.log(data_GSST_B["runtimes"]-offset_times['GSST_B']), 
             np.log(data_GSST_B["msess_o"][:,0]))
    )), 
    "GSST_C": 
    np.exp(linear_function(-np.log(runtimes_cont), 
        *fit_prefactor(-np.log(data_GSST_C["runtimes"]-offset_times['GSST_C']), 
             np.log(data_GSST_C["msess_o"][:,0]))
    )), 
    "SF": 
    np.exp(linear_function(-np.log(runtimes_cont), 
        *fit_prefactor(-np.log(data_SF["runtimes"]-offset_times['SF']), 
             np.log(data_SF["msess_o"][:,0]))
    )),
    "AP":
    np.exp(linear_function(-np.log(runtimes_cont), 
        *fit_prefactor(-np.log(data_AP["runtimes"]-offset_times['AP']), 
             np.log(data_AP["msess_o"][:,0]))
    )),
    "FD": 
    np.exp(linear_function(-np.log(runtimes_cont), 
        *fit_prefactor(-np.log(data_FD["runtimes"]-offset_times['FD']), 
             np.log(data_FD["msess_o"][:,0]))
    )),
}

######################### plot raw runtime comparison ##########################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(data_GSST_A["runtimes"], data_GSST_A["msess_o"],
        marker='s', linestyle='', color='gsst0', label='GSST')
ax.plot(data_SF["runtimes"][1:], data_SF["msess_o"][1:],
        marker='s', linestyle='', color='sf0', label='SF')
ax.plot(data_AP["runtimes"][1:], data_AP["msess_o"][1:], 
        marker='s', linestyle='', color='AP0', label='AP')
ax.plot(data_FD["runtimes"][1:], data_FD["msess_o"][1:],
        marker='s', linestyle='', color='black', label='FD')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel(r'runtime (s)')
ax.set_ylabel('MSE')
ax.legend(ncols=2, handletextpad=0.5, handlelength=0.5)
plt.show()

#################### plot runtime comparison minus overhead ####################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(data_GSST_A["runtimes"][slices['GSST_A']]-offset_times['GSST_A'], 
        data_GSST_A["msess_o"][slices['GSST_A']],
        marker='s', linestyle='', color='gsst0')
ax.plot(data_SF["runtimes"][slices['SF']]-offset_times['SF'], 
        data_SF["msess_o"][slices['SF']],
        marker='s', linestyle='', color='sf0')
ax.plot(runtimes_cont, fits["SF"], linestyle='dashed', color='SF0')
ax.plot(data_AP["runtimes"][slices['AP']]-offset_times['AP'], 
        data_AP["msess_o"][slices['AP']], 
        marker='s', linestyle='', color='AP0')
ax.plot(runtimes_cont, fits["AP"], linestyle='dashed', color='AP0')
ax.plot(data_FD["runtimes"][slices['FD']]-offset_times['FD'], 
        data_FD["msess_o"][slices['FD']],
        marker='s', linestyle='', color='black')
ax.plot(runtimes_cont, fits["FD"], linestyle='dashed', color='black')
handles = [
    Line2D([], [], marker='s', linestyle='', color='gsst0'),
    Line2D([], [], marker='s', linestyle='', color='sf0'),
    Line2D([], [], marker='s', linestyle='', color='ap0'),
    Line2D([], [], marker='s', linestyle='', color='black'),
]
labels = ['GS-ST', 'SF', 'AP', 'FD']
ax.legend(
    handles, labels, ncols=2, handletextpad=0.5, handlelength=0.5, 
    columnspacing=0.7, loc=1, bbox_to_anchor=(1.02, 1.02)
)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel(r'runtime - execution overhead (s)')
ax.set_ylabel('MSE')
fig.savefig('./benchmark_runtime_overhead_subtracted.pdf')
plt.show()

########################### rationalize the optimum ############################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()

ax.plot(
    data_GSST_B['runtimes']-offset_times['GSST_A'], 
    data_GSST_B['msess_o'], marker='s', color='gsst1', linestyle=''
)
ax.plot(
    data_GSST_B['runtimes']-offset_times['GSST_A'],
    np.mean(data_GSST_B['msess_o']) * np.ones_like(data_GSST_B['runtimes']),
    linestyle='dashed'
)
ax.plot(
    data_GSST_C['runtimes']-offset_times['GSST_C'], 
    data_GSST_C['msess_o'], marker='s', color='grey', linestyle=''
)
fit_C = np.exp(
    linear_function(
        -np.log(data_GSST_B['runtimes']-offset_times['GSST_C']), 
        *fit_prefactor(
            -np.log(data_GSST_C["runtimes"]-offset_times['GSST_C']), 
             np.log(data_GSST_C["msess_o"][:,0])
        )
    )
)
ax.plot(
    data_GSST_B['runtimes']-offset_times['GSST_C'], fit_C, 
    color='grey', linestyle='dashed'
)
ax.plot(
    data_GSST_A['runtimes']-offset_times['GSST_A'], 
    data_GSST_A['msess_o'], marker='s', color='gsst0', linestyle=''
)
handles = [
    Line2D([], [], color='gsst0', marker='s', linestyle=''),
    Line2D([], [], color='gsst1', marker='s', linestyle=''),
    Line2D([], [], color='grey', marker='s', linestyle=''),
]
labels = [
    'optimum', 
    r'$\tau$ = %1.2f, $\tau_{\rm time}$ = %1.3f' %(1.8556410847630591, 0.02625627819181305),
    r'$\tau$ = %1.2f, $\tau_{\rm time}$ = %1.3f' %(1.3471288257976297, 0.0016326194826060754)
]
ax.legend(handles, labels, loc=3, bbox_to_anchor=(-0.03, -0.05), 
          handletextpad=0.5, handlelength=0.5)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_ylim(np.array([0.3, 1.]) * ax.get_ylim())
ax.set_xlabel(r'runtime - execution overhead (s)')
ax.set_ylabel('MSE')
fig.savefig('./benchmark_gsst_runtime_overhead_subtracted.pdf')
plt.show()
