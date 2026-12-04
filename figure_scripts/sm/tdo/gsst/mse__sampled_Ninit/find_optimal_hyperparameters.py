#!/bin/env python3

import numpy as np
import os
from pathlib import Path
import re
import matplotlib.pyplot as plt
plt.style.use('../../../../matplotlibrc')
from dgillespie import mycolors

########################### properties for plotting ############################
columnwidth_inch = 3.4 # single column width in RevTeX (in inches)
pagewidth_inch = 7.0 # double column width in RevTeX (in inches)
fig_width = pagewidth_inch * 1/3
fig_height = pagewidth_inch * 1/3 * 0.7

dir_input = Path('./data')
filenames = os.listdir(dir_input)
filenames = sorted(
    filenames,
    key = lambda el: float(re.search(
        r'Nrunsin_(\d+)__Nrunsout_(\d+)__taumol_(\d+\.\d+e[+-]?\d+).npz', el
    ).group(3))
)

############################## consistency checks ##############################
# 1. consistency check: check whether mse_o and mseo_approx agree sufficiently well
fig = plt.figure(figsize=(4.5, 3.), constrained_layout=True)
ax = fig.add_subplot()
for filename in filenames:
    data = np.load(dir_input / filename)
    mseo = data['msess_o'][:,0]
    mseo_approx = data['bias2ss_o'][:,0] + data['dNss_var_avg'][:,0] / 5_000
    ax.plot(mseo, mseo_approx, marker='s', markersize=2, linestyle='')
ax.plot(np.logspace(-4, 6, 10), np.logspace(-4, 6, 10), linestyle='dashed', color='black')
ax.set_xscale('log')
ax.set_yscale('log')
plt.show()
# -> got agreement between mse_o and mseo_approx for "default" N_runs_in

######################### find optimal hyperparameters #########################
N_runs_ins = [
   3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000
]

tau_mol_opts = np.zeros(len(N_runs_ins))
tau_time_opts = np.zeros(len(N_runs_ins))
mseo_opts = np.zeros(len(N_runs_ins))

for iN, N_runs_in in enumerate(N_runs_ins):

    tau_mol_opt = np.nan
    tau_time_opt = np.nan
    mseo_opt = 1e3

    for filename in filenames:
        data = np.load(dir_input / filename)
        
        for index_time, tau_time in enumerate(data['taus_time']):
            mseo = data['msess_o'][index_time,0]
            mseo_approx = data['bias2ss_o'][index_time,0] \
                            + data['dNss_var_avg'][index_time,0] / N_runs_in
            
            if mseo_approx < mseo_opt:
                tau_mol_opt = data["tau_mol"]
                tau_time_opt = tau_time
                mseo_opt = mseo_approx

    tau_mol_opts[iN] = tau_mol_opt
    tau_time_opts[iN] = tau_time_opt
    mseo_opts[iN] = mseo_opt

###################### plot the optimal hyperparameters ########################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(N_runs_ins, tau_time_opts, 
        marker='s', color='gsst0', label=r'$\tau_{\rm time}$')
ax.plot(N_runs_ins, tau_mol_opts, 
        marker='s', color='gsst1', label=r'$\tau$')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('number of trajectories')
ax.set_ylabel('optimal hyperparameter')
ax.legend(handletextpad=0.5, handlelength=0.5)
fig.savefig('./optimal_hyperparameters_vs_N_traj.pdf')
plt.show()

fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(N_runs_ins, mseo_opts, 
        marker='s', color='gsst0')
ax.set_xlabel(r'number of trajectories $N_{\rm traj}$')
ax.set_ylabel(r'minimal MSE ${\rm MSE}_{\rm batch}$')
ax.set_xscale("log")
ax.set_yscale("log")
ax.legend(handletextpad=0.5, handlelength=0.5)
fig.savefig('./minimal_MSE_vs_N_traj.pdf')
plt.show()

################################ save the data #################################
np.savez(
    './optimal_hyperparameters.npz', 
    N_runs_ins = N_runs_ins,
    tau_mol_opts = tau_mol_opts,
    tau_time_opts = tau_time_opts,
    mseo_opts = mseo_opts   
)