#!/bin/env python3

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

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
taus_mol = jnp.logspace(-3.2, 0, 50)
tau_time = None
use_soft = True
incl_timecontrib = False

ElogAs_ref = []
ElogAs_refm = []
ElogAs_refp = []
for tau_mol in taus_mol:
    params_gsst = tau_mol, tau_time, use_soft, incl_timecontrib
    ElogA_ref = compute_lyapunov_exponent(k_ref, params_common, params_gsst)
    ElogA_refm = compute_lyapunov_exponent(k_ref/50, params_common, params_gsst)
    ElogA_refp = compute_lyapunov_exponent(k_ref*50, params_common, params_gsst)
    ElogAs_ref.append(ElogA_ref)
    ElogAs_refm.append(ElogA_refm)
    ElogAs_refp.append(ElogA_refp)

########################## plot the Lyapunov exponent ##########################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(taus_mol, ElogAs_refm, label=r'$k_{\rm ref}/50$', color='gsst1')
ax.plot(taus_mol, ElogAs_ref, label=r'$k_{\rm ref}$', color='gsst0')
ax.plot(taus_mol, ElogAs_refp, label=r'$50\,k_{\rm ref}$', color='gsst2')
ax.axhline(0, linestyle='dotted', color='black')
ax.set_xscale("log")
ax.set_xlabel(r"'temperature' $\tau$")
ax.set_ylabel(r"Lyapunov exponent $\lambda$")
ax.set_title('GS-ST')
ax.legend(loc=3, bbox_to_anchor=(-0.03, -0.03), handlelength=0.6, handletextpad=0.4)
ax.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
fig.savefig('./gsst_lyapunovexponent.pdf')
