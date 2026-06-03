#!/bin/env python3

from matplotlib.colors import LogNorm
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt

plt.style.use('../../../../matplotlibrc')

mpl.rcParams["image.cmap"] = "magma"

import dgillespie.mycolors as mycolors

########################### properties for plotting ############################
columnwidth_inch = 3.4 # single column width in RevTeX (in inches)
pagewidth_inch = 7.0 # double column width in RevTeX (in inches)
fig_width = pagewidth_inch * 1/3
fig_height = pagewidth_inch * 1/3 * 0.7

N_runs = 1_000
dmsess = jnp.load(f'./data__tau_0.30/dmsess__nruns_{N_runs}.npy')
params = jnp.load('../../params__truth_init.npy')

# investigate correlation effects between parameters and variance
vars_abs_kp = jnp.var(dmsess, axis=1)[:,0]
vars_abs_Kd = jnp.var(dmsess, axis=1)[:,1]
vars_rel_kp = jnp.var(dmsess, axis=1)[:,0] / jnp.mean(dmsess, axis=1)[:,0]**2
vars_rel_Kd = jnp.var(dmsess, axis=1)[:,1] / jnp.mean(dmsess, axis=1)[:,1]**2

fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
sc = ax.scatter(params[1,:,0], params[1,:,1], c=vars_rel_Kd, norm=LogNorm(), marker='s')
ax.scatter(params[1,29,0], params[1,29,1],
            s=60, facecolors='none', edgecolors='C1', linewidths=2, marker='s')
ax.scatter(params[1,38,0], params[1,38,1],
            s=60, facecolors='none', edgecolors='C2', linewidths=2, marker='s')
ax.scatter(params[1,44,0], params[1,44,1],
            s=60, facecolors='none', edgecolors='C3', linewidths=2, marker='s')
ax.set_xlabel(r'production rate $k_{\rm p}$')
ax.set_ylabel(r'binding affinity $K_{\rm d}$')
fig.colorbar(sc, aspect=30, pad=0.03, label=r'rel. $\operatorname{Var}[{\rm d} \mathcal{L} / {\rm d} K_{\rm d}]$')
ax.set_xscale('log')
ax.set_yscale("log")
# plt.savefig(f'./gsst__relvar_dLdKd__50_params__tau_0.3__nruns_{N_runs}.pdf')
plt.show()


fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.set_title('GS-ST')
sc = ax.scatter(params[1,:,0], params[1,:,1], c=vars_abs_Kd, norm=LogNorm(), marker='s')
ax.scatter(params[1,29,0], params[1,29,1],
            s=60, facecolors='none', edgecolors='param0', linewidths=2, marker='s')
ax.scatter(params[1,38,0], params[1,38,1],
            s=60, facecolors='none', edgecolors='param1', linewidths=2, marker='s')
ax.scatter(params[1,44,0], params[1,44,1],
            s=60, facecolors='none', edgecolors='param2', linewidths=2, marker='s')
ax.set_xlabel(r'initial $k_{\rm p}$')
ax.set_ylabel(r'initial $K_{\rm d}$')
fig.colorbar(sc, aspect=30, pad=0.03,
             label=r'$\operatorname{Var}[{\rm d} \mathcal{L} / {\rm d} K_{\rm d}]$')
ax.set_xscale('log')
ax.set_yscale("log")
plt.savefig(f'./gsst__absvar_dLdKd__50_params__tau_0.3__nruns_{N_runs}.pdf')
plt.show()


fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
sc = ax.scatter(params[1,:,0], params[1,:,1], c=vars_rel_kp, norm=LogNorm(), marker='s')
ax.scatter(params[1,29,0], params[1,29,1],
            s=60, facecolors='none', edgecolors='C1', linewidths=2, marker='s')
ax.scatter(params[1,38,0], params[1,38,1],
            s=60, facecolors='none', edgecolors='C2', linewidths=2, marker='s')
ax.scatter(params[1,44,0], params[1,44,1],
            s=60, facecolors='none', edgecolors='C3', linewidths=2, marker='s')
ax.set_xlabel(r'production rate $k_{\rm p}$')
ax.set_ylabel(r'binding affinity $K_{\rm d}$')
fig.colorbar(sc, aspect=30, pad=0.03,
             label=r'rel. $\operatorname{Var}[{\rm d} \mathcal{L} / {\rm d} k_{\rm p}]$')
ax.set_xscale('log')
ax.set_yscale("log")
# plt.savefig(f'./gsst__relvar_dLdkp__50_params__tau_0.3__nruns_{N_runs}.pdf')
plt.show()


fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
sc = ax.scatter(params[1,:,0], params[1,:,1], c=vars_abs_kp, norm=LogNorm(), marker='s')
ax.scatter(params[1,29,0], params[1,29,1],
            s=60, facecolors='none', edgecolors='C1', linewidths=2, marker='s')
ax.scatter(params[1,38,0], params[1,38,1],
            s=60, facecolors='none', edgecolors='C2', linewidths=2, marker='s')
ax.scatter(params[1,44,0], params[1,44,1],
            s=60, facecolors='none', edgecolors='C3', linewidths=2, marker='s')
ax.set_xlabel(r'production rate $k_{\rm p}$')
ax.set_ylabel(r'binding affinity $K_{\rm d}$')
fig.colorbar(sc, aspect=30, pad=0.03,
             label=r'$\operatorname{Var}[{\rm d} \mathcal{L} / {\rm d} k_{\rm p}]$')
ax.set_xscale('log')
ax.set_yscale("log")
# plt.savefig(f'./gsst__absvar_dLdkp__50_params__tau_0.3__nruns_{N_runs}.pdf')
plt.show()
