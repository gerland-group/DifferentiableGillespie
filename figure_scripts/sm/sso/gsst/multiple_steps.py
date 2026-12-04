#!/bin/env python3

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
# import sm.sso.gsst.src__recursion_moments_exact as rme
import src__recursion_moments_exact as rme

plt.style.use('../../../matplotlibrc')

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
Ns_steps_0 = tuple([0, *[int(el) for el in jnp.arange(1, 250, 25)]])
Ns_steps_1 = tuple([0, *[int(el) for el in jnp.arange(1, 1000, 100)]])

############################# sampling parameters ##############################
N_runs_out = 10
N_runs_in = 10_000
tau_mol = 3e-3
tau_time = None
use_soft = False
incl_timecontrib = False
params_gsst = tau_mol, tau_time, use_soft, incl_timecontrib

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

#### evaluate recursion via tilted Markov operator (including correlations) ####
K = rme.compute_tilted_markov_operator_matrix(
    k_ref, params_common, params_gsst
)
spectral_radius = jnp.max(jnp.linalg.eigvals(K)).real
key, subkey = jax.random.split(key)
v = rme.estimate_vector_second_moment_initial_gradient(
    k_ref, params_common, params_gsst, 1_000_000, subkey
)

############################# low number of steps ##############################
key, subkey = jax.random.split(key)
subkeys = jax.random.split(subkey, N_runs_out)
Ns_avgs_GSST, Ns_stds_GSST, dNs_avgs_GSST, dNs_stds_GSST, _, _ = jax.vmap(
    dgllb.gsst.compute_Nfinal_and_dNfinal__nsteps_given_steps__sample_Ninit,
    in_axes=(None, None, None, None, None, 0)
)(
    k_ref, Ns_steps_0, N_runs_in, params_common, params_gsst, subkeys
)

Ns_avg_avg_GSST = jnp.mean(Ns_avgs_GSST, axis=0)
Ns_var_avg_GSST = jnp.mean(Ns_stds_GSST**2, axis=0)
dNs_avg_avg_GSST = jnp.mean(dNs_avgs_GSST, axis=0)
dNs_avg_std_GSST = jnp.std(dNs_avgs_GSST, axis=0)
dNs_var_avg_GSST = jnp.mean(dNs_stds_GSST**2, axis=0)
dNs_var_std_GSST = jnp.std(dNs_stds_GSST**2, axis=0)
dNs_var_q05_GSST = jnp.percentile(dNs_stds_GSST**2, q=10, axis=0)
dNs_var_q95_GSST = jnp.percentile(dNs_stds_GSST**2, q=90, axis=0)

##################################### plot #####################################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.errorbar(Ns_steps_0, dNs_var_avg_GSST/dN_ana**2,
            jnp.array([dNs_var_avg_GSST-dNs_var_q05_GSST,
                       dNs_var_q95_GSST-dNs_var_avg_GSST])/dN_ana**2,
            marker='s', linestyle='', capsize=3,
            color='gsst0')
ax.plot(Ns_steps_0, jnp.sum(v) / dN_ana**2 * spectral_radius**jnp.array(Ns_steps_0), \
        color='black', linestyle='dashed')
ax.set_xlabel(r'\# Gillespie steps $s$')
ax.set_ylabel(r'rel. variance of $\mathcal{G}(N_s)$')
ax.set_yscale('log')
fig.savefig('./multiple_steps__few__variance.pdf')


############################ high number of steps ##############################
key, subkey = jax.random.split(key)
subkeys = jax.random.split(subkey, N_runs_out)
Ns_avgs_GSST, Ns_stds_GSST, dNs_avgs_GSST, dNs_stds_GSST, _, _ = jax.vmap(
    dgllb.gsst.compute_Nfinal_and_dNfinal__nsteps_given_steps__sample_Ninit,
    in_axes=(None, None, None, None, None, 0)
)(
    k_ref, Ns_steps_1, int(N_runs_in), params_common, params_gsst, subkeys
)

Ns_avg_avg_GSST_0 = jnp.mean(Ns_avgs_GSST, axis=0)
Ns_var_avg_GSST_0 = jnp.mean(Ns_stds_GSST**2, axis=0)
dNs_avg_avg_GSST_0 = jnp.mean(dNs_avgs_GSST, axis=0)
dNs_avg_std_GSST_0 = jnp.std(dNs_avgs_GSST, axis=0)
dNs_var_avg_GSST_0 = jnp.mean(dNs_stds_GSST**2, axis=0)
dNs_var_std_GSST_0 = jnp.std(dNs_stds_GSST**2, axis=0)
dNs_var_q05_GSST_0 = jnp.percentile(dNs_stds_GSST**2, q=10, axis=0)
dNs_var_q95_GSST_0 = jnp.percentile(dNs_stds_GSST**2, q=90, axis=0)

##################################### plot #####################################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.errorbar(Ns_steps_1, dNs_var_avg_GSST_0/dN_ana**2,
            jnp.array([dNs_var_avg_GSST_0-dNs_var_q05_GSST_0,
                       dNs_var_q95_GSST_0-dNs_var_avg_GSST_0])/dN_ana**2,
            marker='s', linestyle='', capsize=3,
            color='gsst0')
ax.plot(Ns_steps_1, jnp.sum(v) / dN_ana**2 * spectral_radius**jnp.array(Ns_steps_1), \
        color='black', linestyle='dashed')
ax.set_xlabel(r'\# Gillespie steps $s$')
ax.set_ylabel(r'rel. variance of $\mathcal{G}(N_s)$')
ax.set_yscale('log')
fig.savefig('./multiple_steps__many__variance.pdf')
