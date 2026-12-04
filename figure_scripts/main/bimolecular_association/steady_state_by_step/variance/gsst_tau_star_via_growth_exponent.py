#!/bin/env python3

import os
os.environ["JAX_PLATFORMS"] = "cpu"

from jaxopt import Bisection
import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
import tqdm

from scipy.linalg import eigvals
from scipy.optimize import bisect

plt.style.use('../../../matplotlibrc')

import dgillespie.bima as dgllb
import dgillespie.mycolors as mycolors
import src__recursion_moments_exact as rme


def compute_recursion_moment(k, params_common, params_gsst):
    EA2 = rme.compute_expectation(
        lambda y, N, k, params_common, params_gsst: \
            (1+rme.compute_dXdN(y, N, k, params_common, params_gsst))**2,
        k, params_common, params_gsst
    )
    return EA2

def compute_generalized_lyapunov_exponent(k, params_common, params_gsst):
    EA2 = compute_recursion_moment(
        k, params_common, params_gsst
    )
    lyapunov2 = 1/2 * jnp.log(EA2)
    return lyapunov2


def compute_spectral_radius(k, params_common, params_gsst):
    K = rme.compute_tilted_markov_operator_matrix(
        k, params_common, params_gsst
    )
    spectral_radius = jnp.max(jnp.abs(jnp.linalg.eigvals(K)))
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
ks = jnp.logspace(jnp.log10(k_ref/5e2), jnp.log10(k_ref*5e2), 16)
taus_mol = jnp.logspace(-2.75, -0.5, 25)
tau_time = None
use_soft = None
incl_timecontrib = False

def compute_generalized_lyapunov_exponent__partial(tau_mol, k):
    params_gsst = tau_mol, tau_time, use_soft, incl_timecontrib
    lambda2 = compute_generalized_lyapunov_exponent(k, params_common, params_gsst)
    return lambda2

def compute_spectral_radius__partial(tau_mol, k):
    params_gsst = tau_mol, tau_time, use_soft, incl_timecontrib
    lambdarho = compute_spectral_radius(k, params_common, params_gsst)
    return lambdarho

tau_stars_lambda2 = []
tau_stars_interp = []
tau_stars_lambdarho = []
lambda2s = []
lambdarhos = []

for k in tqdm.tqdm(ks, total=len(ks)):
    
    # 1. identify the interal in which the root is located 
    lambda2s_loc = jax.vmap(
        compute_generalized_lyapunov_exponent__partial,
        in_axes=(0, None)
    )(taus_mol, k)
    irel = jnp.argmax(lambda2s_loc < 0)
    tau_star_interp = jnp.exp(jnp.interp(0., lambda2s_loc[::-1], jnp.log(taus_mol[::-1])))
    tau_stars_interp.append(tau_star_interp)
    # 2. perform root finding to find the root for the generalized Lyapunov exponent
    solver0 = Bisection(
        optimality_fun=compute_generalized_lyapunov_exponent__partial,
        lower=taus_mol[irel-1],
        upper=taus_mol[irel],
        tol=1e-6
    )
    tau_star_lambda2 = solver0.run(None, k=k).params
    tau_stars_lambda2.append(tau_star_lambda2)
    params_gsst = tau_star_lambda2, tau_time, use_soft, incl_timecontrib
    lambda2 = compute_generalized_lyapunov_exponent(k, params_common, params_gsst)
    lambda2s.append(lambda2)
    
    # 3. perform root finding to find the root of the spectral radius
    solver1 = Bisection(
        optimality_fun=compute_spectral_radius__partial,
        lower=jnp.min(taus_mol),
        upper=jnp.max(taus_mol),
        tol=1e-6
    )
    tau_star_lambdarho = solver1.run(None, k=k).params
    tau_stars_lambdarho.append(tau_star_lambdarho)
    params_gsst = tau_star_lambdarho, tau_time, use_soft, incl_timecontrib
    lambdarho = compute_spectral_radius(k, params_common, params_gsst)
    lambdarhos.append(lambdarho)

############ plot the minimal tau required to get a stable grad var ############
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(ks, tau_stars_lambdarho, color='gsst0', label=r'via $\lambda_\rho$')
ax.plot(ks, tau_stars_lambda2, color='gsst1', label=r'via $\lambda_2$')
ax.set_xscale("log")
ax.set_yscale('log')
ax.set_xlabel(r"dissociation rate $k$")
ax.set_ylabel(r"critical 'temperature' $\tau^*$")
# ax.set_title('GS-ST')
ax.set_xticks([1e-1, 1e1, 1e3])
ax.axvline(k_ref, color='black', linestyle='dotted')
ax.legend(loc=1, bbox_to_anchor=(0.55, 1.0), handlelength=0.6, handletextpad=0.5)
fig.savefig('./tau_star_via_growth_exponent_and_generalized_lyapunov.pdf')

fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(ks, tau_stars_lambdarho, color='gsst0')
ax.set_xscale("log")
ax.set_yscale('log')
ax.set_xlabel(r"dissociation rate $k$")
ax.set_ylabel(r"critical 'temperature' $\tau^*$")
ax.set_title('GS-ST')
ax.set_xticks([1e-1, 1e1, 1e3])
ax.axvline(k_ref, color='black', linestyle='dotted')
ax.legend(loc=3, bbox_to_anchor=(-0.03, -0.03), handlelength=0.6, handletextpad=0.4)
fig.savefig('./tau_star_via_growth_exponent.pdf')