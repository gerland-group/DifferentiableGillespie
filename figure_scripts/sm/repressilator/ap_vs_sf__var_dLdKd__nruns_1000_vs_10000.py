#!/bin/env python3

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

plt.style.use('../../matplotlibrc')

import dgillespie.mycolors as mycolors

########################### properties for plotting ############################
columnwidth_inch = 3.4 # single column width in RevTeX (in inches)
pagewidth_inch = 7.0 # double column width in RevTeX (in inches)
fig_width = pagewidth_inch * 1/3
fig_height = pagewidth_inch * 1/3 * 0.7

################################## load data ###################################
dmsess_AP = jnp.load('../../main/repressilator/ap/variance/data/dmsess__nruns_10000.npy')
dmsess_SF = jnp.load('../../main/repressilator/score/variance/data/dmsess__nruns_1000.npy')

vars_rel_Kd_AP = jnp.var(dmsess_AP, axis=1)[:,1] / jnp.mean(dmsess_AP, axis=1)[:,1]**2
vars_abs_Kd_AP = jnp.var(dmsess_AP, axis=1)[:,1]
vars_rel_Kd_SF = jnp.var(dmsess_SF, axis=1)[:,1] / jnp.mean(dmsess_SF, axis=1)[:,1]**2
vars_abs_Kd_SF = jnp.var(dmsess_SF, axis=1)[:,1]

vars_rel_kp_AP = jnp.var(dmsess_AP, axis=1)[:,0] / jnp.mean(dmsess_AP, axis=1)[:,0]**2
vars_abs_kp_AP = jnp.var(dmsess_AP, axis=1)[:,0]
vars_rel_kp_SF = jnp.var(dmsess_SF, axis=1)[:,0] / jnp.mean(dmsess_SF, axis=1)[:,0]**2
vars_abs_kp_SF = jnp.var(dmsess_SF, axis=1)[:,0]

################################## plot data ###################################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.set_title(r"$N_{\rm samples}^{\rm AP} = 10^4, N_{\rm samples}^{\rm SF} = 10^3$")
ax.scatter(vars_abs_Kd_SF, vars_abs_Kd_AP, marker='s', color='grey')
ax.plot(jnp.sort(vars_abs_Kd_SF), jnp.sort(vars_abs_Kd_SF),
        linestyle='dashed', color='black')
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(r"$\operatorname{Var}[{\rm d} \mathcal{L} / {\rm d} K_{\rm d}]$ for SF")
ax.set_ylabel(r"$\operatorname{Var}[{\rm d} \mathcal{L} / {\rm d} K_{\rm d}]$ for AP")
fig.savefig('./ap_vs_sf__absvar_dLdKd__Nruns_10000.pdf')

fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.set_title(r"$N_{\rm samples}^{\rm AP} = 10^4, N_{\rm samples}^{\rm SF} = 10^3$")
ax.scatter(vars_abs_kp_SF, vars_abs_kp_AP, marker='s', color='grey')
ax.plot(jnp.sort(vars_abs_kp_SF), jnp.sort(vars_abs_kp_SF),
        linestyle='dashed', color='black')
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(r"$\operatorname{Var}[{\rm d} \mathcal{L} / {\rm d} k_{\rm p}]$ for SF")
ax.set_ylabel(r"$\operatorname{Var}[{\rm d} \mathcal{L} / {\rm d} k_{\rm p}]$ for AP")
fig.savefig('./ap_vs_sf__absvar_dLdkp__Nruns_10000.pdf')
