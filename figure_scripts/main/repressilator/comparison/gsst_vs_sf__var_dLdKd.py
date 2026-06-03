#!/bin/env python3

import jax.numpy as jnp
import matplotlib.pyplot as plt

plt.style.use('../../../matplotlibrc')

import dgillespie.mycolors as mycolors

########################### properties for plotting ############################
columnwidth_inch = 3.4 # single column width in RevTeX (in inches)
pagewidth_inch = 7.0 # double column width in RevTeX (in inches)
fig_width = pagewidth_inch * 1/3
fig_height = pagewidth_inch * 1/3 * 0.7

################################## load data ###################################
dmsess_GSST = jnp.load('../gsst/variance/data__tau_0.30/dmsess__nruns_1000.npy')
dmsess_SF = jnp.load('../score/variance/data/dmsess__nruns_1000.npy')

vars_rel_Kd_GSST = jnp.var(dmsess_GSST, axis=1)[:,1] / jnp.mean(dmsess_GSST, axis=1)[:,1]**2
vars_abs_Kd_GSST = jnp.var(dmsess_GSST, axis=1)[:,1]
vars_rel_Kd_SF = jnp.var(dmsess_SF, axis=1)[:,1] / jnp.mean(dmsess_SF, axis=1)[:,1]**2
vars_abs_Kd_SF = jnp.var(dmsess_SF, axis=1)[:,1]

vars_rel_kp_GSST = jnp.var(dmsess_GSST, axis=1)[:,0] / jnp.mean(dmsess_GSST, axis=1)[:,0]**2
vars_abs_kp_GSST = jnp.var(dmsess_GSST, axis=1)[:,0]
vars_rel_kp_SF = jnp.var(dmsess_SF, axis=1)[:,0] / jnp.mean(dmsess_SF, axis=1)[:,0]**2
vars_abs_kp_SF = jnp.var(dmsess_SF, axis=1)[:,0]

################################## plot data ###################################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.scatter(vars_abs_Kd_SF, vars_abs_Kd_GSST, marker='s', color='grey')
ax.plot(jnp.sort(vars_abs_Kd_SF), jnp.sort(vars_abs_Kd_SF),
        linestyle='dashed', color='black')
ax.scatter(vars_abs_Kd_SF[29], vars_abs_Kd_GSST[29],
           s=50, marker='s', edgecolors='param0', facecolor='none', linewidths=2)
ax.scatter(vars_abs_Kd_SF[38], vars_abs_Kd_GSST[38],
           s=50, marker='s', edgecolors='param1', facecolor='none', linewidths=2)
ax.scatter(vars_abs_Kd_SF[44], vars_abs_Kd_GSST[44],
           s=50, marker='s', edgecolors='param2', facecolor='none', linewidths=2)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(r"$\operatorname{Var}[{\rm d} \mathcal{L} / {\rm d} K_{\rm d}]$ for SF")
ax.set_ylabel(r"$\operatorname{Var}[{\rm d} \mathcal{L} / {\rm d} K_{\rm d}]$ for GS-ST")
fig.savefig('./gsst_vs_sf__absvar_dLdKd__nruns_1000.pdf')

fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.scatter(vars_abs_kp_SF, vars_abs_kp_GSST, marker='s', color='grey')
ax.plot(jnp.sort(vars_abs_kp_SF), jnp.sort(vars_abs_kp_SF),
        linestyle='dashed', color='black')
ax.scatter(vars_abs_kp_SF[29], vars_abs_kp_GSST[29],
           s=50, marker='s', edgecolors='param0', facecolor='none', linewidths=2)
ax.scatter(vars_abs_kp_SF[38], vars_abs_kp_GSST[38],
           s=50, marker='s', edgecolors='param1', facecolor='none', linewidths=2)
ax.scatter(vars_abs_kp_SF[44], vars_abs_kp_GSST[44],
           s=50, marker='s', edgecolors='param2', facecolor='none', linewidths=2)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(r"$\operatorname{Var}[{\rm d} \mathcal{L} / {\rm d} k_{\rm p}]$ for SF")
ax.set_ylabel(r"$\operatorname{Var}[{\rm d} \mathcal{L} / {\rm d} k_{\rm p}]$ for GS-ST")
fig.savefig('./gsst_vs_sf__absvar_dLdkp__nruns_1000.pdf')
