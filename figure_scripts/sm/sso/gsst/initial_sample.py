#!/bin/env python3

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import tqdm

plt.style.use('../../../matplotlibrc')

import dgillespie.bima as dgllb
import dgillespie.mycolors as mycolors

########################### properties for plotting ############################
columnwidth_inch = 3.4 # single column width in RevTeX (in inches)
pagewidth_inch = 7.0 # double column width in RevTeX (in inches)
fig_width = pagewidth_inch * 1/3
fig_height = pagewidth_inch * 1/3 * 0.7

############################### system paramters ###############################
N_A_tot = 200
N_B_tot = 200
V = 20
k_ref = N_A_tot/(2*V)
params_common = (N_A_tot, N_B_tot, V)


def sample_values_and_grads(tau_mol, key):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_multi_in)
    params_gsst = tau_mol, tau_time, use_soft, incl_timecontrib
    N0s, dN0s = jax.vmap(
        jax.value_and_grad(
            dgllb.gsst.sample_initial_molecule_number,
            argnums=0
        ),
        in_axes=(None, None, None, 0)
    )(
        k_ref, params_common, params_gsst, subkeys
    )
    return jnp.mean(dN0s), jnp.var(dN0s)

############################# estimator parameters #############################
tau_time = None
use_soft = False
incl_timecontrib = None
N_multi_in = 10_000
N_multi_out = 10
key = jax.random.PRNGKey(2)
taus_mol = jnp.array([1e-2, 3e-2, 1e-1, 3e-1, 1, 3])

############################# analytical gradient ##############################
W, dW = dgllb.common.construct_Wmatrix(k_ref, params_common)
ps_ss = dgllb.common.compute_molecule_number_distribution_steady_state_exact(
    k_ref, W, dW
)
dps_ss = jax.jacfwd(
    dgllb.common.compute_molecule_number_distribution_steady_state_exact,
    argnums=0
)(
    k_ref, W, dW
)
dN0_ana = jnp.sum(dps_ss * jnp.arange(len(dps_ss)))

################################## GSST data ###################################
dN0_avg_avgs = jnp.zeros(len(taus_mol))
dN0_avg_stds = jnp.zeros(len(taus_mol))
dN0_var_avgs = jnp.zeros(len(taus_mol))
dN0_var_stds = jnp.zeros(len(taus_mol))

for i, tau_mol in tqdm.tqdm(enumerate(taus_mol), total=len(taus_mol)):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_multi_out)
    dN0_avgs = []
    dN0_vars = []
    for subkey in subkeys:
        dN0_avg, dN0_var = sample_values_and_grads(tau_mol, subkey)
        dN0_avgs.append(dN0_avg)
        dN0_vars.append(dN0_var)
    dN0_avgs = jnp.array(dN0_avgs)
    dN0_vars = jnp.array(dN0_vars)
    dN0_avg_avgs = dN0_avg_avgs.at[i].set(jnp.mean(dN0_avgs))
    dN0_avg_stds = dN0_avg_stds.at[i].set(jnp.std(dN0_avgs))
    dN0_var_avgs = dN0_var_avgs.at[i].set(jnp.mean(dN0_vars))
    dN0_var_stds = dN0_var_stds.at[i].set(jnp.std(dN0_vars))

##################################### plot #####################################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.errorbar(taus_mol, (dN0_avg_avgs - dN0_ana)/dN0_ana, dN0_avg_stds/jnp.abs(dN0_ana), \
            marker='s', capsize=3, linestyle='', color='gsst0')
ax.axhline(0, linestyle='dotted', color='black')
ax.set_xscale('log')
ax.set_xlabel(r"'temperature' $\tau$")
ax.set_ylabel(r'rel. bias of $\mathcal{G}(N_0)$')
fig.savefig('./initial_sample__bias.pdf')

fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.errorbar(taus_mol, dN0_var_avgs/dN0_ana**2, dN0_var_stds/dN0_ana**2, \
            marker='s', capsize=3, linestyle='', color='gsst0')
ax.plot(taus_mol[0:4], taus_mol[0:4]**(-1), linestyle='dashed', color='black',
        label=r'$\sim \tau^{-1}$')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel(r"'temperature' $\tau$")
ax.set_ylabel(r'rel. variance of $\mathcal{G}(N_0)$')
ax.legend(handletextpad=0.5)
fig.savefig('./initial_sample__variance.pdf')
