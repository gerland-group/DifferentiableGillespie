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
Ns_steps = tuple([int(el) for el in jnp.arange(1, 3001, 250)])

############################# sampling parameters ##############################
N_runs_out = 10
N_runs_in = 10_000
tau_time = None
use_soft = False
incl_timecontrib = False

############################ initialize randomness #############################
key = jax.random.PRNGKey(0)
key, subkey = jax.random.split(key)

######################### compute analytical gradient ##########################
W, dW = dgllb.common.construct_Wmatrix(k_ref, params_common)
ps_ss = dgllb.common.compute_molecule_number_distribution_steady_state_exact(
    k_ref, W, dW
)
dps_ss = jax.jacfwd(
    dgllb.common.compute_molecule_number_distribution_steady_state_exact,
    argnums=0
)(k_ref, W, dW)
dN_ana = jnp.sum( jnp.arange(0, N_A_tot+1, 1) * dps_ss)

######################## estimate variance analytically ########################
Ns_mol = jnp.arange(0, N_A_tot+1)
N_avg_ana = jnp.sum(ps_ss * Ns_mol)
N_var_ana = jnp.sum(ps_ss * Ns_mol**2) - jnp.sum(ps_ss * Ns_mol)**2

# evaluate d <N> / d k
dN_avg_ana = jnp.sum(dps_ss * Ns_mol)

# evaluate Var(molscore_init)
N_var_ana_grad = jnp.sum(Ns_mol**2 * dps_ss) - 2*N_avg_ana*dN_avg_ana
scores_init = (Ns_mol-N_avg_ana)/N_var_ana * dN_avg_ana \
      + ( (Ns_mol-N_avg_ana)**2 / N_var_ana - 1) * N_var_ana_grad/N_var_ana
molscore_init_var_ana = jnp.sum(scores_init**2 * ps_ss)

# evalute Var(molscore) per step
ps_assoc = jax.vmap(dgllb.common.compute_probability, in_axes=(None, 0, None))(
    k_ref, Ns_mol, params_common
)
dps_assoc = jax.vmap(dgllb.common.compute_grad_probability_k, in_axes=(None, 0, None))(
    k_ref, Ns_mol, params_common
)
molscore_perstep_var_ana = \
    jnp.sum(ps_ss[1:-1] * ps_assoc[1:-1] * dps_assoc[1:-1]**2 / (ps_assoc[1:-1])**2) \
    + jnp.sum(ps_ss[1:-1] * (1-ps_assoc[1:-1]) * dps_assoc[1:-1]**2 / (1-ps_assoc[1:-1])**2)

# evaluate the total variance
dNs_var_ana_SF = N_var_ana * (molscore_init_var_ana + molscore_perstep_var_ana * jnp.array(Ns_steps))

############################## generate SF data ################################
key, subkey = jax.random.split(key)
subkeys = jax.random.split(subkey, N_runs_out)
Ns_avgs_SF, Ns_stds_SF, dNs_avgs_SF, dNs_stds_SF, scores_stds_SF, _, _, _ = jax.vmap(
    dgllb.score.compute_Nfinal_and_dNfinal__nsteps_given_steps__sample_Ninit,
    in_axes=(None, None, None, None, 0)
)(
    k_ref, Ns_steps, N_runs_in, params_common, subkeys
)
Ns_avg_avg_SF = jnp.mean(Ns_avgs_SF, axis=0)
Ns_var_avg_SF = jnp.mean(Ns_stds_SF**2, axis=0)
dNs_avg_avg_SF = jnp.mean(dNs_avgs_SF, axis=0)
dNs_avg_std_SF = jnp.std(dNs_avgs_SF, axis=0)
dNs_var_avg_SF = jnp.mean(dNs_stds_SF**2, axis=0)
dNs_var_std_SF = jnp.std(dNs_stds_SF**2, axis=0)
scores_var_avg_SF = jnp.mean(scores_stds_SF**2, axis=0)
scores_var_std_SF = jnp.std(scores_stds_SF**2, axis=0)

############################## generate AP data ################################
key, subkey = jax.random.split(key)
subkeys = jax.random.split(subkey, N_runs_out)
Ns_avgs_AP, Ns_stds_AP, dNs_avgs_AP, dNs_stds_AP, _, _, _, _, _, _ = \
jax.vmap(
    dgllb.ap.compute_Nfinal_and_dNfinal__nsteps_given_steps__sample_Ninit,
    in_axes=(None, None, None, None, 0)
)(
    k_ref, Ns_steps, N_runs_in, params_common, subkeys
)
Ns_avg_avg_AP = jnp.mean(Ns_avgs_AP, axis=0)
Ns_var_avg_AP = jnp.mean(Ns_stds_AP**2, axis=0)
dNs_avg_avg_AP = jnp.mean(dNs_avgs_AP, axis=0)
dNs_avg_std_AP = jnp.std(dNs_avgs_AP, axis=0)
dNs_var_avg_AP = jnp.mean(dNs_stds_AP**2, axis=0)
dNs_var_std_AP = jnp.std(dNs_stds_AP**2, axis=0)

######################### variance scaling of gradient #########################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.errorbar(Ns_steps, dNs_var_avg_SF/dN_ana**2, dNs_var_std_SF/dN_ana**2, \
            marker='s', linestyle='', capsize=3, color='sf', label='SF')
ax.plot(Ns_steps, dNs_var_ana_SF/dN_avg_ana**2,
        linestyle='dashed', color='black')
ax.errorbar(Ns_steps, dNs_var_avg_AP/dN_ana**2, dNs_var_std_AP/dN_ana**2, \
            marker='s', linestyle='', capsize=3, color='ap', label='AP')
ax.legend(loc=2, bbox_to_anchor=(-0.03, 1.03), handletextpad=0.5, handlelength=1.0)
ax.set_xlabel(r'\# Gillespie steps $s$')
ax.set_ylabel(r'rel. variance of $\mathcal{G}(N_s)$')
ax.set_title('SF and AP')
fig.savefig('./sf_ap_var.pdf')
