#!/bin/env python3

import os
os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

plt.style.use('../../../../matplotlibrc')

import dgillespie.bima as dgllb
import dgillespie.mycolors as mycolors

import src__recursion_moments_exact as rme

def compute_spectral_radius(k, params_common, params_gsst):
    K = rme.compute_tilted_markov_operator_matrix(
        k, params_common, params_gsst
    )
    spectral_radius = jnp.max(jnp.abs(jnp.linalg.eigvals(K.T)))
    return 1/2 * jnp.log(spectral_radius)

########################### properties for plotting ############################
columnwidth_inch = 3.4 # single column width in RevTeX (in inches)
pagewidth_inch = 7.0 # double column width in RevTeX (in inches)
fig_width = pagewidth_inch * 1/4
fig_height = pagewidth_inch * 1/4

############################## system parameters ###############################
N_A_tot = 200
N_B_tot = 200
V = 20.
k_ref = N_A_tot/(2*V)
params_common = (N_A_tot, N_B_tot, V)

############################# sampling parameters ##############################
taus_mol = jnp.logspace(-3.2, 0, 50)
# taus_mol = jnp.logspace(-2.75, 0, 50)
tau_time = None
use_soft = True
incl_timecontrib = False

lambdas_ref = []
lambdas_refm = []
lambdas_refp = []
for tau_mol in taus_mol:
    params_gsst = tau_mol, tau_time, use_soft, incl_timecontrib
    lambda_ref = compute_spectral_radius(k_ref, params_common, params_gsst)
    lambda_refm = compute_spectral_radius(k_ref/50, params_common, params_gsst)
    lambda_refp = compute_spectral_radius(k_ref*50, params_common, params_gsst)
    lambdas_ref.append(lambda_ref)
    lambdas_refm.append(lambda_refm)
    lambdas_refp.append(lambda_refp)

########################## plot the Lyapunov exponent ##########################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(taus_mol, lambdas_refm, label=r'$k_{\rm ref}/50$', color='gsst1')
ax.plot(taus_mol, lambdas_ref, label=r'$k_{\rm ref}$', color='gsst0')
ax.plot(taus_mol, lambdas_refp, label=r'$50\,k_{\rm ref}$', color='gsst2')
ax.axhline(0, linestyle='dotted', color='black')
ax.set_xscale("log")
ax.set_xlabel(r"'temperature' $\tau$")
ax.set_ylabel(r"second-moment growth exp. $\lambda$")
ax.set_title('GS-ST')
ax.set_ylim([-0.09, 0.45])
ax.yaxis.set_label_coords(-0.14,0.45)
ax.legend(loc=1, bbox_to_anchor=(1.03, 1.03), handlelength=0.6, handletextpad=0.4)
ax.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
fig.savefig('./gsst_growth_exponent.pdf')
