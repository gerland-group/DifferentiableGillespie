#!/bin/env python3

from jaxopt import Bisection
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import tqdm

plt.style.use('../../../../matplotlibrc')

import dgillespie.bima as dgllb
import dgillespie.mycolors as mycolors

def compute_X(y, N, k, params_common, params_gsst):
    tau_mol, _, _, _ = params_gsst
    rs, rtot = dgllb.common.compute_rates(k, N, params_common)
    log_probs = jnp.log(rs) - jnp.log(rtot)
    argument = (y-log_probs[0]+log_probs[1])/tau_mol
    Xp = jax.nn.sigmoid(-argument)
    X = 2*Xp-1
    return X


def compute_dXdN(y, N, k, params_common, params_gsst):
    dXdN = jnp.where(N > 0,
                     jax.grad(compute_X, argnums=1)(y, N, k, params_common, params_gsst),
                     0.)
    return dXdN


def compute_ratio_dXdk_dXdN(y, N, k, params_common, params_gsst):
    dXdk = jax.grad(compute_X, argnums=2)(y, N, k, params_common, params_gsst)
    dXdN = jax.grad(compute_X, argnums=1)(y, N, k, params_common, params_gsst)
    rs, _ = dgllb.common.compute_rates(k, N, params_common)
    drsdk, _ = dgllb.common.compute_grad_rates_k(k, N, params_common)
    drsdN, _ = dgllb.common.compute_grad_rates_k_N(k, N, params_common)
    ratio = (drsdk[0]/rs[0] - drsdk[1]/rs[1]) / (drsdN[0]/rs[0] - drsdN[1]/rs[1])
    return ratio


def compute_expectation(func, k, params_common, params_gsst):

    W, dW = dgllb.common.construct_Wmatrix(k, params_common)
    ps_ss = dgllb.common.compute_molecule_number_distribution_steady_state_exact(
        k, W, dW
    )

    def compute_expectation_logistic(func, N, k, params_common, params_gsst):
        ys = jnp.linspace(-75, 75, 100_000)
        pdfs = jnp.exp(-ys)/(1+jnp.exp(-ys))**2
        vals = jax.vmap(func, in_axes=(0,None, None, None, None))(ys, N, k, params_common, params_gsst)
        return jnp.trapezoid(pdfs * vals, ys)

    funcavgs_logistic = jax.vmap(
        compute_expectation_logistic,
        in_axes=(None, 0, None, None, None)
    )(
        func, jnp.arange(len(ps_ss), dtype=float), k, params_common, params_gsst
    )
    return jnp.sum(ps_ss * funcavgs_logistic)


def compute_lyapunov_exponent(k, params_common, params_gsst):
    ElogA = compute_expectation(
        lambda y, N, k, params_common, params_gsst: \
            jnp.log(jnp.abs(1+compute_dXdN(y, N, k, params_common, params_gsst))),
        k, params_common, params_gsst
    )
    return ElogA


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
taus_mol = jnp.logspace(-3.2, 0, 50)
tau_time = None
use_soft = True
incl_timecontrib = False

def compute_lyapunov_exponent__partial(tau_mol):
    params_gsst = tau_mol, tau_time, use_soft, incl_timecontrib
    ElogA = compute_lyapunov_exponent(k, params_common, params_gsst)
    return ElogA

tau_stars = []
for k in tqdm.tqdm(ks, total=len(ks)):
    solver = Bisection(
        optimality_fun=compute_lyapunov_exponent__partial,
        lower=jnp.min(taus_mol),
        upper=jnp.max(taus_mol)
    )
    root = solver.run().params
    tau_stars.append(root)

############ plot the minimal tau required to get a stable grad var ############
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(ks, tau_stars, color='gsst0')
ax.set_xscale("log")
ax.set_yscale('log')
ax.set_xlabel(r"dissociation rate $k$")
ax.set_ylabel(r"critical 'temperature' $\tau^*$")
ax.set_title('GS-ST')
ax.axvline(k_ref, color='black', linestyle='dotted')
ax.legend(loc=3, bbox_to_anchor=(-0.03, -0.03), handlelength=0.6, handletextpad=0.4)
fig.savefig('./gsst_tau_star.pdf')
