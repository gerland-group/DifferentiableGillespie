#!/bin/env python3

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import tqdm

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
Ns_steps = tuple([2500])
k_refs = [k_ref/50, k_ref, k_ref*50]

############################# sampling parameters ##############################
N_runs_in = 10_000
N_runs_out = 10
taus_mol = jnp.logspace(-3.2, 0, 20)
tau_time = None
use_soft = False
incl_timecontrib = False

############################ initialize randomness #############################
key = jax.random.PRNGKey(0)
key, subkey = jax.random.split(key)

######################### compute analytical gradient ##########################
dN_anas = []
for k in k_refs:
    W, dW = dgllb.common.construct_Wmatrix(k, params_common)
    dps_ss = jax.jacfwd(
        dgllb.common.compute_molecule_number_distribution_steady_state_exact,
        argnums=0
    )(k, W, dW)
    dN_ana = jnp.sum( jnp.arange(0, N_A_tot+1, 1) * dps_ss)
    dN_anas.append(dN_ana)

############################# generate GSST data ###############################
rel_var = []
rel_var_err = []

for i, k in tqdm.tqdm(enumerate(k_refs), total=len(k_refs)):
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
            k, Ns_steps, N_runs_in, params_common, params_gsst, subkeys
        )

        Ns_avg_avg_GSST = jnp.mean(Ns_avgs_GSST, axis=0)
        Ns_var_avg_GSST = jnp.mean(Ns_stds_GSST**2, axis=0)
        dNs_avg_avg_GSST = jnp.mean(dNs_avgs_GSST, axis=0)
        dNs_avg_std_GSST = jnp.std(dNs_avgs_GSST, axis=0)
        dNs_var_avg_GSST = jnp.mean(dNs_stds_GSST**2, axis=0)
        dNs_var_std_GSST = jnp.std(dNs_stds_GSST**2, axis=0)
        dNs_var_q05_GSST = jnp.percentile(dNs_stds_GSST**2, q=10, axis=0)
        dNs_var_q95_GSST = jnp.percentile(dNs_stds_GSST**2, q=90, axis=0)

        # only append the last step
        Ns_avg_avg_GSSTs.append(Ns_avg_avg_GSST[-1])
        Ns_var_avg_GSSTs.append(Ns_var_avg_GSST[-1])
        dNs_avg_avg_GSSTs.append(dNs_avg_avg_GSST[-1])
        dNs_avg_std_GSSTs.append(dNs_avg_std_GSST[-1])
        dNs_var_avg_GSSTs.append(dNs_var_avg_GSST[-1])
        dNs_var_std_GSSTs.append(dNs_var_std_GSST[-1])
        dNs_var_q05_GSSTs.append(dNs_var_q05_GSST[-1])
        dNs_var_q95_GSSTs.append(dNs_var_q95_GSST[-1])

    # compute y and y_uncertainty
    rel_var.append(jnp.array(dNs_var_avg_GSSTs)/dN_anas[i]**2)
    err = jnp.array([jnp.array(dNs_var_avg_GSSTs) - jnp.array(dNs_var_q05_GSSTs),
                       jnp.array(dNs_var_q95_GSSTs) - jnp.array(dNs_var_avg_GSSTs)])/dN_anas[i]**2
    rel_var_err.append(err)

######################### variance scaling of gradient with tau #########################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
colors = ['gsst1', 'gsst0', 'gsst2']
labels = [ r'$k_\mathrm{ref} / 50$', r'$k_\mathrm{ref}$', r'$50 k_\mathrm{ref}$']
for i, k in enumerate(k_refs):
    ax.errorbar(x=taus_mol, y=rel_var[i], yerr=rel_var_err[i],
                marker='s', linestyle='', capsize=3,
                color=colors[i], label=labels[i])
ax.set_xlabel(r"'temperature' $\tau$")
ax.set_ylabel(r'rel. variance of $\mathcal{G}(N_s)$')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_title('GS-ST')
ax.legend(loc=1, bbox_to_anchor=(1.03, 1.03), handletextpad=0.5, handlelength=1.0)
fig.savefig('./gsst_var_over_tau.pdf')
