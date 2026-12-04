#!/bin/env python3

import matplotlib.pyplot as plt
plt.style.use('../../../../matplotlibrc')
import numpy as np
from pathlib import Path
import os
import re

########################### properties for plotting ############################
columnwidth_inch = 3.4 # single column width in RevTeX (in inches)
pagewidth_inch = 7.0 # double column width in RevTeX (in inches)
fig_width = pagewidth_inch * 1/3
fig_height = pagewidth_inch * 1/3 * 0.7

def get_taumol_from_filename(filename):
    return float(re.fullmatch(
        r'Nrunsin_(\d+)__Nrunsout_(\d+)__taumol_(\d+\.\d+e[+-]\d+).npz',
        filename).group(3)
    )

def get_Nrunsin_from_filename(filename):
    return int(re.fullmatch(
        r'Nrunsin_(\d+)__Nrunsout_(\d+)__taumol_(\d+\.\d+e[+-]\d+).npz',
        filename).group(1)
    )

data_dir = Path('./data')

filenames = os.listdir(data_dir)
filenames = sorted(
    filenames, 
    key = lambda el: get_taumol_from_filename(el)
)

taus_time = np.load(data_dir / filenames[0])['taus_time']
taus_mol = np.array([get_taumol_from_filename(el) for el in filenames])

msess_i = np.zeros((len(taus_mol), len(taus_time)))
msess_o = np.zeros((len(taus_mol), len(taus_time)))
bias2ss_o = np.zeros((len(taus_mol), len(taus_time)))
dNss_var_avg = np.zeros((len(taus_mol), len(taus_time)))
for i, filename in enumerate(filenames):
    data = np.load(data_dir / filename)
    assert (taus_mol[i] - data['tau_mol']) / data['tau_mol'] < 1e-4
    msess_i[i] = data['msess_i'][:,0]
    msess_o[i] = data['msess_o'][:,0]
    bias2ss_o[i] = data['bias2ss_o'][:,0]
    dNss_var_avg[i] = data['dNss_var_avg'][:,0]

################################# plot msess_i #################################
i_mol, i_time = np.unravel_index(np.argmin(msess_i), msess_i.shape)
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
p1 = ax.pcolormesh(
    np.log10(taus_mol), np.log10(taus_time), np.log10(msess_i).T,
    cmap = 'magma'
)
# ax.scatter(
#     np.log10(taus_mol[i_mol]), np.log10(taus_time[i_time]), 
#     marker='o', color='red'
# )
xticks = ax.get_xticks()
ax.set_xticks(
    xticks[1:-1], [r'$10^{%d}$' %xtick for xtick in xticks[1:-1]]
)
ax.set_xlabel(r"'temperature' $\tau$")
yticks = ax.get_yticks()
ax.set_yticks(
    yticks[1:-1], [r'$10^{%d}$' %ytick for ytick in yticks[1:-1]]
)
ax.set_ylabel(r'characteristic time $\tau_{\rm time}$')
cb = fig.colorbar(p1, label=r'${\rm MSE}_{\rm traj}$')
cbticks = cb.get_ticks()
cb.set_ticks(
    cbticks[1:-1], labels=[r'$10^{%d}$' %tick for tick in cbticks[1:-1]]
)
plt.savefig('./mse_1_traj.pdf')


# fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
# ax = fig.add_subplot()
# p1 = ax.pcolormesh(
#     np.log10(taus_mol), np.log10(taus_time), np.log10(bias2ss_o).T,
#     cmap = 'magma', shading='gouraud'
# )
# xticks = ax.get_xticks()
# ax.set_xticks(
#     xticks[1:-1], [r'$10^{%d}$' %xtick for xtick in xticks[1:-1]]
# )
# ax.set_xlabel(r"'temperature' $\tau$")
# yticks = ax.get_yticks()
# ax.set_yticks(
#     yticks[1:-1], [r'$10^{%d}$' %ytick for ytick in yticks[1:-1]]
# )
# ax.set_ylabel(r'characteristic time $\tau_{\rm time}$')
# cb = fig.colorbar(p1, label=r'bias$^2$')
# cbticks = cb.get_ticks()
# cb.set_ticks(
#     cbticks[1:-1], labels=[r'$10^{%d}$' %tick for tick in cbticks[1:-1]]
# )
# plt.savefig(
#     f'./bias2.pdf'
# )


fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
p1 = ax.pcolormesh(
    np.log10(taus_mol), np.log10(taus_time), np.log10(dNss_var_avg).T,
    cmap = 'magma'
)
# ax.scatter(
#     np.log10(taus_mol[i_mol]), np.log10(taus_time[i_time]), 
#     marker='o', color='red'
# )
xticks = ax.get_xticks()
ax.set_xticks(
    xticks[1:-1], [r'$10^{%d}$' %xtick for xtick in xticks[1:-1]]
)
ax.set_xlabel(r"'temperature' $\tau$")
yticks = ax.get_yticks()
ax.set_yticks(
    yticks[1:-1], [r'$10^{%d}$' %ytick for ytick in yticks[1:-1]]
)
ax.set_ylabel(r'characteristic time $\tau_{\rm time}$')
cb = fig.colorbar(p1, label=r'${\rm Var}_{\rm traj}$')
cbticks = cb.get_ticks()
cb.set_ticks(
    cbticks[1:-1], labels=[r'$10^{%d}$' %tick for tick in cbticks[1:-1]]
)
plt.savefig('./var_1_traj.pdf')


################################# plot msess_o #################################
def plot_msess_outer(N_runs_in):
    msess_o_approx = bias2ss_o + dNss_var_avg / N_runs_in

    i_mol, i_time = np.unravel_index(np.argmin(msess_o_approx), msess_o_approx.shape)

    fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
    ax = fig.add_subplot()
    p1 = ax.pcolormesh(
        np.log10(taus_mol), np.log10(taus_time), np.log10(msess_o_approx).T,
        cmap = 'magma'
    )
    ax.scatter(
        np.log10(taus_mol[i_mol]), np.log10(taus_time[i_time]), 
        marker='o', color='red'
    )
    xticks = ax.get_xticks()
    ax.set_xticks(
        xticks[1:-1], [r'$10^{%d}$' %xtick for xtick in xticks[1:-1]]
    )
    ax.set_xlabel(r"'temperature' $\tau$")
    yticks = ax.get_yticks()
    ax.set_yticks(
        yticks[1:-1], [r'$10^{%d}$' %ytick for ytick in yticks[1:-1]]
    )
    ax.set_ylabel(r'characteristic time $\tau_{\rm time}$')
    cb = fig.colorbar(p1, label=r'${\rm MSE}_{\rm batch}$' + f' for {N_runs_in:d} traj.')
    cbticks = cb.get_ticks()
    cb.set_ticks(
        cbticks[1:-1], labels=[r'$10^{%d}$' %tick for tick in cbticks[1:-1]]
    )
    plt.savefig(
        f'./mse_{N_runs_in:d}_traj.pdf'
    )


def plot_msess_outer__exact():
    i_mol, i_time = np.unravel_index(np.argmin(msess_o), msess_o.shape)

    N_runs_in = 5_000 # incoming data generated with N_runs_in = 5_000
    fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
    ax = fig.add_subplot()
    p1 = ax.pcolormesh(
        np.log10(taus_mol), np.log10(taus_time), np.log10(msess_o).T,
        cmap = 'magma'
    )
    ax.scatter(
        np.log10(taus_mol[i_mol]), np.log10(taus_time[i_time]), 
        marker='o', color='red'
    )
    xticks = ax.get_xticks()
    ax.set_xticks(
        xticks[1:-1], [r'$10^{%d}$' %xtick for xtick in xticks[1:-1]]
    )
    ax.set_xlabel(r"'temperature' $\tau$")
    yticks = ax.get_yticks()
    ax.set_yticks(
        yticks[1:-1], [r'$10^{%d}$' %ytick for ytick in yticks[1:-1]]
    )
    ax.set_ylabel(r'characteristic time $\tau_{\rm time}$')
    cb = fig.colorbar(p1, label=r'${\rm MSE}_{\rm batch}$' + f' for {N_runs_in:d} traj.')
    cbticks = cb.get_ticks()
    cb.set_ticks(
        cbticks[1:-1], labels=[r'$10^{%d}$' %tick for tick in cbticks[1:-1]]
    )
    plt.savefig(
        f'./mse_5000_traj_exact.pdf'
    )


plot_msess_outer(1_000)
plot_msess_outer__exact()
plot_msess_outer(10_000)
