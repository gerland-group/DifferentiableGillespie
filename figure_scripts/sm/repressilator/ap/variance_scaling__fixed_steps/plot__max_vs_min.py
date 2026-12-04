#!/bin/env python3

from math import factorial
import numpy as np 
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.style.use('../../../../matplotlibrc')
from matplotlib.colors import to_rgba

import dgillespie.repr as dgllr

############################### helper functions ###############################
def generate_permutation(items, index):
    n = len(items)
    total = factorial(n)
    if not 0 <= index < total:
        raise IndexError(f"index must be between 0 and {total - 1}")
    remaining = list(items)
    result = []
    for size in range(n, 0, -1):
        block_size = factorial(size - 1)
        position, index = divmod(index, block_size)
        result.append(remaining.pop(position))
    return result


########################### properties for plotting ############################
columnwidth_inch = 3.4 # single column width in RevTeX (in inches)
pagewidth_inch = 7.0 # double column width in RevTeX (in inches)
fig_width = pagewidth_inch * 1/3
fig_height = pagewidth_inch * 1/3 * 0.7


################################## read data ###################################
Ns_steps = tuple(map(int, np.unique(np.rint(np.logspace(1, np.log10(4_000), 20)))))
datas = []
for i in range(720):
    data = np.load(f'./data/data__order_index_{i:d}.npz')
    datas.append(data)


############# identify orderings with minimal and maximal variance #############
maxvars = np.array([float(np.max(datas[i]["dNs_var_avg"][-1,:,0])) for i in range(720)])
factor = maxvars[639] / maxvars[583]
# -> biggest and smallest variance differ by factor 5.4

################################ plot variances ################################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
sets = [639, 583]
markers = ['s', 'o', 'x']
for iset in range(len(sets)):
    for i in range(3):
        # ax.errorbar(Ns_steps, \
        #             datas[sets[iset]]['dNs_var_avg'][:,i,0], \
        #             datas[sets[iset]]['dNs_var_std'][:,i,0], \
        #             color=f'param{2*iset}', marker=markers[i], \
        #             linestyle='')
        # -> to check the size of the uncertainty bars
        ax.scatter(Ns_steps, 
                   datas[sets[iset]]['dNs_var_avg'][:,i,0], \
                   facecolor=f'param{2*iset}', edgecolor='none', \
                   marker=markers[i], alpha=0.8, s=15
        )
        # -> to plot with transparent markers that allow distinction of data points
ax.plot(
    Ns_steps, 1/5e4 * np.array(Ns_steps)**3,
    color='black', linestyle='dashed'
)
method_handles = [
    Line2D([], [], color='param0', label='d3 d1 d2 p2 p3 p1'), # 639
    Line2D([], [], color='param2', label='p3 d3 d1 p1 d2 p2'), # 583
    #  Line2D([], [], color='param2', label='hierarch.')
    Line2D([], [], color='black', linestyle='dashed', label=r'$\sim s^3$')
]
protein_handles = [
    Line2D([], [], color='grey', marker='s', linestyle='None', label='protein 1'),
    Line2D([], [], color='grey', marker='o', linestyle='None', label='protein 2'),
    Line2D([], [], color='grey', marker='x', linestyle='None', label='protein 3')
]
legend_methods = ax.legend(
    handles=method_handles,
    loc='upper left',
    bbox_to_anchor=(-0.03, 1.04),
    handlelength=0.9,
    handletextpad=0.5
)
ax.add_artist(legend_methods)
legend_proteins = ax.legend(
    handles=protein_handles,
    loc='lower right',
    bbox_to_anchor=(1.03, -0.02),
    handlelength=0.5,
    handletextpad=0.5
)
ax.set_xlabel(r'number of Gillespie steps $s$')
ax.set_ylabel(r"variance of $\mathcal{G}(N_s)$")
ax.set_xscale('log')
ax.set_yscale('log')
fig.savefig('./ap_var__minmax.pdf')


################ plot difference between alternative and primal ################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
sets = [639, 583]
markers = ['s', 'o', 'x']
for iset in range(len(sets)):
    for i in range(3):
        # ax.errorbar(Ns_steps, \
        #             datas[sets[iset]]['M2_avg_avg'][:,i], \
        #             datas[sets[iset]]['M2_avg_std'][:,i], \
        #             marker=markers[i], linestyle='', color=f'param{2*iset}'
        #             )
        # -> to check the size of the uncertainty bars
        ax.scatter(Ns_steps, 
                   datas[sets[iset]]['M2_avg_avg'][:,i], \
                   facecolor=f'param{2*iset}', edgecolor='none', \
                   marker=markers[i], alpha=0.8, s=15
        )
        # -> to plot with transparent markers that allow distinction of data points
method_handles = [
    Line2D([], [], color='param0', label='d3 d1 d2 p2 p3 p1'), # 639
    Line2D([], [], color='param2', label='p3 d3 d1 p1 d2 p2'), # 583
    #  Line2D([], [], color='param2', label='hierarch.')
]
protein_handles = [
    Line2D([], [], color='grey', marker='s', linestyle='None', label='protein 1'),
    Line2D([], [], color='grey', marker='o', linestyle='None', label='protein 2'),
    Line2D([], [], color='grey', marker='x', linestyle='None', label='protein 3')
]
legend_methods = ax.legend(
    handles=method_handles,
    loc='upper left',
    bbox_to_anchor=(-0.03, 1.04),
    handlelength=0.5,
    handletextpad=0.5
)
ax.add_artist(legend_methods)
legend_proteins = ax.legend(
    handles=protein_handles,
    loc='lower right',
    bbox_to_anchor=(1.03, -0.02),
    handlelength=0.5,
    handletextpad=0.5
)
ax.set_xlabel(r'number of Gillespie steps $s$')
ax.set_ylabel(r"$\langle M_s^2 \rangle$")
ax.set_xscale('log')
ax.set_yscale('log')
fig.savefig('./E[M_s^2]__minmax.pdf')


################################# plot weights #################################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
sets = [639, 583]
markers = ['s', 'o', 'x']
for iset in range(len(sets)):
    ax.errorbar(Ns_steps, \
                datas[sets[iset]]['w2_avg_avg'], \
                datas[sets[iset]]['w2_avg_std'], \
                color=f'ap{iset}', marker='s', linestyle='')
    ax.plot(Ns_steps, 
            np.mean(datas[sets[iset]]['dw_avg_avg'])**2 * np.array(Ns_steps)**2, 
            linestyle='dashed', color=f'ap{iset}'
    )
method_handles = [
    Line2D([], [], marker='s', linestyle='', color='ap0', label='d3 d1 d2 p2 p3 p1'), # 639
    Line2D([], [], marker='s', linestyle='', color='ap1', label='p3 d3 d1 p1 d2 p2'), # 583
    Line2D([], [], linestyle='dashed', color='grey', label=r'$\langle w \rangle^2 s^2$'),

]
legend_methods = ax.legend(
    handles=method_handles,
    loc='upper left',
    bbox_to_anchor=(-0.03, 1.04),
    handlelength=0.7,
    handletextpad=0.5
)
ax.add_artist(legend_methods)
ax.set_xlabel(r'number of Gillespie steps $s$')
ax.set_ylabel(r"$\langle w_{\leq s}^2 \rangle$")
ax.set_xscale('log')
ax.set_yscale('log')
fig.savefig('./E[w_s^2]__minmax.pdf')
