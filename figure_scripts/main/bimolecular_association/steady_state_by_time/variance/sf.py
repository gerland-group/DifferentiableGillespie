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
ts_eval = jnp.linspace(0., 3., 12)

############################# sampling parameters ##############################
N_runs_out = 10
N_runs_in = 10_000
use_time_score_0 = False
use_time_score_1 = True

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

################### generate SF data w/o time stochasticity ####################
key, subkey = jax.random.split(key)
subkeys = jax.random.split(subkey, N_runs_out)
Ns_avgs_SF_0, Ns_stds_SF_0, dNs_avgs_SF_0, dNs_stds_SF_0, \
    scoresss_0, molscoresss_0, timescoresss_0, \
    dmolscoress_0, dtimescoress_0, Nss_steps_0 = jax.vmap(
    dgllb.score.compute_Nfinal_and_dNfinal__times__sample_Ninit,
    in_axes=(None, None, None, None, None, 0)
)(
    k_ref, ts_eval, N_runs_in, params_common, use_time_score_0, subkeys
)
Ns_avg_avg_SF_0 = jnp.mean(Ns_avgs_SF_0, axis=0)
Ns_var_avg_SF_0 = jnp.mean(Ns_stds_SF_0**2, axis=0)
dNs_avg_avg_SF_0 = jnp.mean(dNs_avgs_SF_0, axis=0)
dNs_avg_std_SF_0 = jnp.std(dNs_avgs_SF_0, axis=0)
dNs_var_avg_SF_0 = jnp.mean(dNs_stds_SF_0**2, axis=0)
dNs_var_std_SF_0 = jnp.std(dNs_stds_SF_0**2, axis=0)

################### generate SF data w/ time stochasticity #####################
key, subkey = jax.random.split(key)
subkeys = jax.random.split(subkey, N_runs_out)
Ns_avgs_SF_1, Ns_stds_SF_1, dNs_avgs_SF_1, dNs_stds_SF_1, \
    scoresss_1, molscoresss_1, timescoresss_1, \
    dmolscoress_1, dtimescoress_1, Nss_steps_1 = jax.vmap(
    dgllb.score.compute_Nfinal_and_dNfinal__times__sample_Ninit,
    in_axes=(None, None, None, None, None, 0)
)(
    k_ref, ts_eval, N_runs_in, params_common, use_time_score_1, subkeys
)
Ns_avg_avg_SF_1 = jnp.mean(Ns_avgs_SF_1, axis=0)
Ns_var_avg_SF_1 = jnp.mean(Ns_stds_SF_1**2, axis=0)
dNs_avg_avg_SF_1 = jnp.mean(dNs_avgs_SF_1, axis=0)
dNs_avg_std_SF_1 = jnp.std(dNs_avgs_SF_1, axis=0)
dNs_var_avg_SF_1 = jnp.mean(dNs_stds_SF_1**2, axis=0)
dNs_var_std_SF_1 = jnp.std(dNs_stds_SF_1**2, axis=0)

######################## estimate variance analytically ########################
Ns_steps_0 = jnp.mean(Nss_steps_0, axis=(0,1))
Ns_steps_1  = jnp.mean(Nss_steps_0, axis=(0,1))

# evaluate var(N)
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

# evaluate var(timescore) per step
_, atots = jax.vmap(dgllb.common.compute_rates, in_axes=(None, 0, None))(k_ref, Ns_mol, params_common)
_, datots = jax.vmap(dgllb.common.compute_grad_rates_k, in_axes=(None, 0, None))(k_ref, Ns_mol, params_common)
timescore_perstep_var_ana = jnp.sum(ps_ss * (datots/atots)**2)

# evaluate the total variance
dNs_var_ana_0 = N_var_ana * (molscore_init_var_ana + molscore_perstep_var_ana * Ns_steps_0)
dNs_var_ana_1 = N_var_ana * (molscore_init_var_ana + molscore_perstep_var_ana * Ns_steps_1) \
                + N_var_ana * (timescore_perstep_var_ana * Ns_steps_1) + dN_avg_ana**2

######################### variance scaling of gradient #########################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.errorbar(ts_eval, dNs_var_avg_SF_0/dN_ana**2, dNs_var_std_SF_0/dN_ana**2, \
            marker='s', linestyle='', capsize=3, color='sf1', label='w/o TC')
ax.plot(ts_eval, dNs_var_ana_0/dN_avg_ana**2,
        linestyle='dashed', color='black')
ax.errorbar(ts_eval, dNs_var_avg_SF_1/dN_ana**2, dNs_var_std_SF_1/dN_ana**2, \
            marker='s', linestyle='', capsize=3, color='sf', label='w/ TC')
ax.plot(ts_eval, dNs_var_ana_1/dN_avg_ana**2,
        linestyle='dashed', color='black')
ax.legend(loc=2, bbox_to_anchor=(-0.03, 1.03), handletextpad=0.5, handlelength=1.0)
ax.set_xlabel(r'time $t$')
ax.set_ylabel(r'rel. var. of $\mathcal{G}[N(t)]$')
ax.set_title('SF')
fig.savefig('./sf_var_time.pdf')
