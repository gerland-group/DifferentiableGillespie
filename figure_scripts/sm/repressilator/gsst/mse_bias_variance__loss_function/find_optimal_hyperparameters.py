#!/bin/env python3

import matplotlib.pyplot as plt
plt.style.use('../../../../matplotlibrc')
import numpy as np
import os
from pathlib import Path
import re
from dgillespie import mycolors

########################### properties for plotting ############################
columnwidth_inch = 3.4 # single column width in RevTeX (in inches)
pagewidth_inch = 7.0 # double column width in RevTeX (in inches)
fig_width = pagewidth_inch * 1/3
fig_height = pagewidth_inch * 1/3 * 0.7

############################### helper functions ###############################
def get_taus_from_filename(filename):
    match = re.fullmatch(
        r'data__tau_mol_(\d+\.\d+e[+-]\d+)__tau_time_(\d+\.\d+e[+-]\d+).npz',
        filename
    )
    tau_mol = float(match.group(1))
    tau_time = float(match.group(2))
    return tau_mol, tau_time

def get_taus_from_data(filepath):
    tau_mol = np.load(filepath)['tau_mol']
    tau_time = np.load(filepath)['tau_time']
    return tau_mol, tau_time

################################ read the data #################################
dmse_ana = np.load('./shared_info__Nin_5000000__Nout_10.npz')["dmse_avg"]
dmse_ana_std = np.load('./shared_info__Nin_5000000__Nout_10.npz')["dmse_std"]
N_runs_in_original = 1_000
data_dir = Path('./data')
filenames = os.listdir(data_dir)

taus_mol = np.array(sorted(list(set(
    [float(get_taus_from_data(data_dir / filename)[0]) for filename in filenames]
))))
taus_time = np.array(sorted(list(set(
    [float(get_taus_from_data(data_dir / filename)[1]) for filename in filenames]
))))

######################### find optimal hyperparameters #########################
def find_minimum(N_runs_in_desired, index_param):
    tau_mol_opt = np.nan
    tau_time_opt = np.nan
    dLs_mse_opt = 1e3
    for filename in filenames:
        data = np.load(data_dir / filename)
        dLs_avg = data['dmse_avg']
        dLs_biass = data['dmse_avg'] - dmse_ana
        dLs_var = data['dmse_var'] * N_runs_in_original / N_runs_in_desired
        dLs_mse = dLs_biass**2 + dLs_var
        dLs_mse = np.sqrt(np.sum(dLs_mse[0:2]**2))
        if dLs_mse < dLs_mse_opt:
            dLs_mse_opt = dLs_mse
            tau_mol_opt = data['tau_mol']
            tau_time_opt = data['tau_time']
    return tau_mol_opt, tau_time_opt, dLs_mse_opt

N_runs_ins = np.array([100, 300, 1_000, 3_000, 10_000])

tau_mol_opts = np.zeros_like(N_runs_ins, dtype=float)
tau_time_opts = np.zeros_like(N_runs_ins, dtype=float)
dLs_mse_opts = np.zeros_like(N_runs_ins, dtype=float)

for iN, N_runs_in in enumerate(N_runs_ins):
    tau_mol_opts[iN], tau_time_opts[iN], dLs_mse_opts[iN] = \
        find_minimum(N_runs_in, 0)

###################### plot the optimal hyperparameters ########################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(N_runs_ins, tau_time_opts, 
        marker='s', color='gsst0', label=r'$\tau_{\rm time}$')
ax.plot(N_runs_ins, tau_mol_opts, 
        marker='s', color='gsst1', label=r'$\tau$')
ax.set_xscale('log')
ax.set_xlabel(r'number of trajectories $N_{\rm traj}$')
ax.set_ylabel('optimal hyperparameter')
ax.legend(handletextpad=0.5, handlelength=0.5, loc='center right')
fig.savefig('./optimal_hyperparameters_vs_N_traj.pdf')
plt.show()

fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(N_runs_ins, dLs_mse_opts, color='gsst0', marker='s')
dmse_ana_var = dmse_ana_std**2
ax.axhline(np.sqrt(np.sum(dmse_ana_var[0:2]**2)), 
            linestyle='dotted', color='black', label='')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel(r'number of trajectories $N_{\rm traj}$')
ax.set_ylabel(r'minimal MSE')
ax.legend(handletextpad=0.5, handlelength=0.5, loc='center right')
fig.savefig('./minimal_mse_vs_N_traj.pdf')
plt.show()

################################ save the data #################################
np.savez(
    './optimal_hyperparameters.npz', 
    N_runs_ins = N_runs_ins,
    tau_mol_opts = tau_mol_opts,
    tau_time_opts = tau_time_opts,
    dLs_mse__opts = dLs_mse_opts
)