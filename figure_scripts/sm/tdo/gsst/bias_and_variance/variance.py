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
ts_eval = jnp.linspace(1e-1, 3., 12)

############################# sampling parameters ##############################
N_runs_out = 10
N_runs_in = 10_000
tau_mol = 3e-2
tau_time = 2.5e-5
# tau_mol = 0.75
# tau_time = 2.5e-3
use_soft = False
incl_timecontrib = True

############################ initialize randomness #############################
key = jax.random.PRNGKey(0)
key, subkey = jax.random.split(key)

######################### compute analytical gradient ##########################
W, dW = dgllb.common.construct_Wmatrix(k_ref, params_common)
dps_ss = jax.jacfwd(
    dgllb.common.compute_molecule_number_distribution_steady_state_exact,
    argnums=0
)(k_ref, W, dW)
dN_ana = jnp.sum( jnp.arange(0, N_A_tot+1, 1) * dps_ss)

############################# generate GSST data ###############################
params_gsst = tau_mol, tau_time, use_soft, incl_timecontrib

key, subkey = jax.random.split(key)
subkeys = jax.random.split(subkey, N_runs_out)

Ns_avgs_GSST, Ns_stds_GSST, dNs_avgs_GSST, dNs_stds_GSST = jax.vmap(
    dgllb.gsst.compute_Nfinal_and_dNfinal__times__sample_Ninit,
    in_axes=(None, None, None, None, None, 0)
)(
    k_ref, ts_eval, N_runs_in, params_common, params_gsst, subkeys
)
Ns_avg_avg_GSST = jnp.mean(Ns_avgs_GSST, axis=0)
Ns_var_avg_GSST = jnp.mean(Ns_stds_GSST**2, axis=0)
dNs_avg_avg_GSST = jnp.mean(dNs_avgs_GSST, axis=0)
dNs_avg_std_GSST = jnp.std(dNs_avgs_GSST, axis=0)
dNs_var_avg_GSST = jnp.mean(dNs_stds_GSST**2, axis=0)
dNs_var_std_GSST = jnp.std(dNs_stds_GSST**2, axis=0)
dNs_var_q05_GSST = jnp.percentile(dNs_stds_GSST**2, q=10, axis=0)
dNs_var_q95_GSST = jnp.percentile(dNs_stds_GSST**2, q=90, axis=0)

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
drtotdk_avg = jnp.sum(ps_ss * drtots)

################################## plot data ###################################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.errorbar(ts_eval, dNs_var_avg_GSST/dN_ana**2,
            jnp.array([dNs_var_avg_GSST-dNs_var_q05_GSST,
                       dNs_var_q95_GSST-dNs_var_avg_GSST])/dN_ana**2,
            marker='s', linestyle='', capsize=3,
            label='data', color='gsst0')
ax.plot(ts_eval, 1/(6 * tau_time) * drtotdk_avg**2/rtot_avg * ts_eval**2 /dN_ana**2, \
        color='black', linestyle='dashed', label=r'analyt.')
ax.set_xlabel(r'time $t$')
ax.set_ylabel(r'rel. var. of $\mathcal{G}(N(t))$')
ax.set_xscale('log')
ax.set_yscale('log')
# ax.set_ylim([150, ax.get_ylim()[1]])
handles, labels = ax.get_legend_handles_labels()
indcs = [1,0]
ax.legend(
    handles=[handles[idx] for idx in indcs], labels=[labels[idx] for idx in indcs],
    loc=2, bbox_to_anchor=(-0.03, 1.03), handletextpad=0.5, handlelength=1.0)
fig.savefig('./var_high_tau.pdf')
