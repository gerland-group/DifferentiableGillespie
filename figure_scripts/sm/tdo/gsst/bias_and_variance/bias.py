#!/bin/env python3

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

plt.style.use('../../../../matplotlibrc')

import dgillespie.bima as dgllb
import dgillespie.mycolors as mycolors

########################### properties for plotting ############################
columnwidth_inch = 3.4 # single column width in RevTeX (in inches)
pagewidth_inch = 7.0 # double column width in RevTeX (in inches)
fig_width = pagewidth_inch * 1/3
fig_height = pagewidth_inch * 1/3 * 0.7

############################## system parameters ###############################
N_A_tot = 200
N_B_tot = 200
V = 20.
k_ref = N_A_tot/(2*V)
params_common = (N_A_tot, N_B_tot, V)
# ts_eval = jnp.linspace(0, 3., 12)
ts_eval = jnp.array([0.1])

############################# sampling parameters ##############################
N_runs_out = 500
N_runs_in = 5000
tau_mol = 3e-2
taus_time = jnp.logspace(jnp.log10(1e-6), jnp.log10(1e-2), 10)
use_soft = False
incl_timecontrib = True
N_init = 0
############################ initialize randomness #############################
key = jax.random.PRNGKey(0)
key, subkey = jax.random.split(key)

######################### compute analytical gradient ##########################
dN_ana, _ = jax.jacfwd(
    dgllb.common.compute_molecule_number_distribution_exact,
    argnums=0
)(
    k_ref, ts_eval[-1], params_common
)

############################# generate GSST data ###############################
Ns_avg_avg_GSSTs = []
Ns_var_avg_GSSTs = []
dNs_avg_avg_GSSTs = []
dNs_avg_std_GSSTs = []
dNs_var_avg_GSSTs = []
dNs_var_std_GSSTs = []
dNs_var_q05_GSSTs = []
dNs_var_q95_GSSTs = []

for tau_time in taus_time:
    params_gsst = tau_mol, tau_time, use_soft, incl_timecontrib

    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_out)

    Ns_avgs_GSST, Ns_stds_GSST, dNs_avgs_GSST, dNs_stds_GSST = jax.vmap(
        dgllb.gsst.compute_Nfinal_and_dNfinal__times,
        in_axes=(None, None, None, None, None, None, 0)
    )(
        k_ref, N_init, ts_eval, N_runs_in, params_common, params_gsst, subkeys
    )
    Ns_avg_avg_GSST = jnp.mean(Ns_avgs_GSST, axis=0)
    Ns_var_avg_GSST = jnp.mean(Ns_stds_GSST**2, axis=0)
    dNs_avg_avg_GSST = jnp.mean(dNs_avgs_GSST, axis=0)
    dNs_avg_std_GSST = jnp.std(dNs_avgs_GSST, axis=0)
    dNs_var_avg_GSST = jnp.mean(dNs_stds_GSST**2, axis=0)
    dNs_var_std_GSST = jnp.std(dNs_stds_GSST**2, axis=0)
    dNs_var_q05_GSST = jnp.percentile(dNs_stds_GSST**2, q=10, axis=0)
    dNs_var_q95_GSST = jnp.percentile(dNs_stds_GSST**2, q=90, axis=0)

    Ns_avg_avg_GSSTs.append(Ns_avg_avg_GSST)
    Ns_var_avg_GSSTs.append(Ns_var_avg_GSST)
    dNs_avg_avg_GSSTs.append(dNs_avg_avg_GSST)
    dNs_avg_std_GSSTs.append(dNs_avg_std_GSST)
    dNs_var_avg_GSSTs.append(dNs_var_avg_GSST)
    dNs_var_std_GSSTs.append(dNs_var_std_GSST)
    dNs_var_q05_GSSTs.append(dNs_var_q05_GSST)
    dNs_var_q95_GSSTs.append(dNs_var_q95_GSST)


######################## estimate variance analytically ########################
Ns_mol = jnp.arange(0, N_A_tot+1, 1)
W, dW = dgllb.common.construct_Wmatrix(k_ref, params_common)
ps_ss = dgllb.common.compute_molecule_number_distribution_steady_state_exact(
    k_ref, W, dW
)
_, drtots = jax.vmap(
    dgllb.common.compute_grad_rates_k,
    in_axes=(None, 0, None)
)(k_ref, Ns_mol, params_common)
_, rtots = jax.vmap(
    dgllb.common.compute_rates,
    in_axes=(None, 0, None)
)(k_ref, Ns_mol, params_common)
rtot_avg = jnp.sum(ps_ss * rtots)

fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.errorbar(taus_time,
            (jnp.array(dNs_avg_avg_GSSTs)[:,0] - dN_ana)/dN_ana, dNs_avg_std_GSST/jnp.abs(dN_ana),
            marker='s', markersize=3, capsize=3, color='gsst0')
ax.axvline(1/rtot_avg, linestyle='dashed', color='black')
ax.set_xscale("log")
ax.set_xlabel(r"char. timescale $\tau_\mathrm{time}$")
ax.set_ylabel(r"rel. bias of $\mathcal{G}(N(t))$")
fig.savefig('./bias_high_tau.pdf')
plt.show()
