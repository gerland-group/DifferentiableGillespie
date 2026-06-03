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
fig_width = pagewidth_inch * 1/3
fig_height = pagewidth_inch * 1/3 * 0.7

############################## system parameters ###############################
N_A_tot = 200
N_B_tot = 200
V = 20.
k_ref = N_A_tot/(2*V)
params_common = (N_A_tot, N_B_tot, V)
N_init = 0
ks = jnp.logspace(jnp.log10(k_ref/5e2), jnp.log10(k_ref*5e2), 16)
ks_cont = jnp.logspace(jnp.log10(k_ref/5e2), jnp.log10(k_ref*5e2), 50)

############################# sampling parameters ##############################
N_steps = 500
N_runs_in = 100
N_runs_out = 10
key = jax.random.PRNGKey(0)

########################### compute reference value ############################
W, dW = dgllb.common.construct_Wmatrix(k_ref, params_common)
ps = dgllb.common.compute_molecule_number_distribution_steady_state_exact(
    k_ref, W, dW
)
N_ref_avg = jnp.sum(jnp.arange(len(ps))*ps)

############################ compute analytical MSE ############################
mses_ana, dmses_ana = jax.vmap(
    jax.value_and_grad(
        dgllb.common.compute_MSE_steady_state_exact,
        argnums=0),
    in_axes=(0, None, None)
)(
    ks_cont, N_ref_avg, params_common
)

################################### SF data ####################################
mses_avg_avg = jnp.zeros(len(ks))
mses_avg_std = jnp.zeros(len(ks))
dmses_avg_avg = jnp.zeros(len(ks))
dmses_avg_std = jnp.zeros(len(ks))

for ik, k in tqdm.tqdm(enumerate(ks), total=len(ks)):
    key, subkey = jax.random.split(key)
    mse_avg_avg, mse_avg_std, dmse_avg_avg, dmse_avg_std = \
        dgllb.score.compute_mse_and_dmse__stationary__multisample(
            k, N_init, N_steps, N_ref_avg, N_runs_in, N_runs_out, params_common, subkey
        )
    mses_avg_avg = mses_avg_avg.at[ik].set(mse_avg_avg)
    mses_avg_std = mses_avg_std.at[ik].set(mse_avg_std)
    dmses_avg_avg = dmses_avg_avg.at[ik].set(dmse_avg_avg)
    dmses_avg_std = dmses_avg_std.at[ik].set(dmse_avg_std)

################################### plot MSE ###################################
fig = plt.figure(figsize=(fig_width,fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(ks_cont, mses_ana, linestyle='dashed', color='black')
ax.errorbar(ks, mses_avg_avg, mses_avg_std, \
            marker='s', capsize=3, linestyle='', color='grey')
ax.set_xscale("log")
ax.set_xlabel(r'dissociation rate $k$')
ax.set_ylabel(r"loss function $\mathcal{L}$")
fig.savefig('./sf_mse.pdf')

############################## plot gradient MSE ###############################
ylims = [1.33*-0.2426679666917998, 1.33*0.34751442355339085]
fig = plt.figure(figsize=(fig_width,fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(ks_cont, ks_cont*dmses_ana, linestyle='dashed', color='black')
ax.errorbar(ks, ks*dmses_avg_avg, ks*dmses_avg_std, \
            marker='s', capsize=3, linestyle='', color='sf')
ax.vlines(x=k_ref, ymin=ylims[0], ymax=ylims[1], colors="black", linestyles="dotted")
ax.set_xscale("log")
ax.set_xlabel(r'dissociation rate $k$')
ax.set_ylabel(r"${\rm d} \mathcal{L} / {\rm d} \log k$")
ax.set_title("SF")
ax.set_ylim(ylims[0], ylims[1])
fig.savefig('./sf_dmse.pdf')
