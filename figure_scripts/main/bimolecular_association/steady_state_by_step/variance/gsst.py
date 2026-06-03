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
fig_width = pagewidth_inch * 1/4
fig_height = pagewidth_inch * 1/4

############################## system parameters ###############################
N_A_tot = 200
N_B_tot = 200
V = 20.
k_ref = N_A_tot/(2*V)
params_common = (N_A_tot, N_B_tot, V)
Ns_steps = tuple([int(el) for el in jnp.arange(1, 2510, 250)])

############################# sampling parameters ##############################
N_runs_out = 10
N_runs_in = 10_000
# taus_mol = jnp.array([1e-3, 3e-2])
taus_mol = jnp.array([3e-3, 3e-2])
tau_time = None
use_soft = False
incl_timecontrib = False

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
Ns_avg_avg_GSSTs = []
Ns_var_avg_GSSTs = []
dNs_avg_avg_GSSTs = []
dNs_avg_std_GSSTs = []
dNs_var_avg_GSSTs = []
dNs_var_std_GSSTs = []
dNs_var_q05_GSSTs = []
dNs_var_q95_GSSTs = []

for tau_mol in taus_mol:
    params_gsst = tau_mol, tau_time, use_soft, incl_timecontrib

    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_out)

    Ns_avgs_GSST, Ns_stds_GSST, dNs_avgs_GSST, dNs_stds_GSST, _, _ = jax.vmap(
        dgllb.gsst.compute_Nfinal_and_dNfinal__nsteps_given_steps__sample_Ninit,
        in_axes=(None, None, None, None, None, 0)
    )(
        k_ref, Ns_steps, N_runs_in, params_common, params_gsst, subkeys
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

######################### variance scaling of gradient #########################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.errorbar(Ns_steps, dNs_var_avg_GSSTs[0]/dN_ana**2,
            jnp.array([dNs_var_avg_GSSTs[0]-dNs_var_q05_GSSTs[0],
                       dNs_var_q95_GSSTs[0]-dNs_var_avg_GSSTs[0]])/dN_ana**2,
            marker='s', linestyle='', capsize=3,
            label=r'$\tau = %1.3f$' %taus_mol[0],
            color='gsst0')
ax.errorbar(Ns_steps, dNs_var_avg_GSSTs[1]/dN_ana**2,
            jnp.array([dNs_var_avg_GSSTs[1]-dNs_var_q05_GSSTs[1],
                       dNs_var_q95_GSSTs[1]-dNs_var_avg_GSSTs[1]])/dN_ana**2,
            marker='s', linestyle='', capsize=3,
            label=r'$\tau = %1.3f$' %taus_mol[1],
            color='gsst1')
ax.plot(Ns_steps, 3.8e-4 * jnp.ones_like(jnp.array(Ns_steps)), linestyle='dashed', color='black')
ax.set_xlabel(r'\# Gillespie steps $s$')
#ax.set_ylabel(r'relative variance of GS-ST')
ax.set_ylabel(r'rel. variance of $\mathcal{G}(N_s)$')
ax.set_title('GS-ST')
ax.set_yscale('log')
ax.legend(loc='center', bbox_to_anchor=(0.7, 0.33), handletextpad=0.5, handlelength=1.0)
fig.savefig('./gsst_var.pdf')
