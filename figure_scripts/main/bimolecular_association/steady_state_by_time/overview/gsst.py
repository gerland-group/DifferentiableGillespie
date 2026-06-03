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
N_init = 0
ks = jnp.logspace(jnp.log10(k_ref/5e2), jnp.log10(k_ref), 16)
ks_cont = jnp.logspace(jnp.log10(k_ref/5e2), jnp.log10(k_ref), 50)
t_final = 0.1

############################# sampling parameters ##############################
tau_time = 2.5e-5
use_soft = False
incl_timecontrib_0 = False
incl_timecontrib_1 = True
tau_mol = 3e-2
params_gsst_0 = (tau_mol, tau_time, use_soft, incl_timecontrib_0)
params_gsst_1 = (tau_mol, tau_time, use_soft, incl_timecontrib_1)

N_runs_in = 10_000
N_runs_out = 10

key = jax.random.PRNGKey(1)

########################### compute reference value ############################
N_ref_avg, _ = \
    dgllb.common.compute_molecule_number_distribution_exact(k_ref, t_final, params_common)

############################ compute analytical MSE ############################
mses_ana, dmses_ana = jax.vmap(
    jax.value_and_grad(
        dgllb.common.compute_MSE_exact,
        argnums=0
    ),
    in_axes=(0, None, None, None)
)(
    ks_cont, t_final, N_ref_avg, params_common
)

###################### GSST data w/o time stochasticity ########################
mses_avg_avg_GSST_0 = jnp.zeros(len(ks))
mses_avg_std_GSST_0 = jnp.zeros(len(ks))
mses_var_avg_GSST_0 = jnp.zeros(len(ks))
mses_var_std_GSST_0 = jnp.zeros(len(ks))
dmses_avg_avg_GSST_0 = jnp.zeros(len(ks))
dmses_avg_std_GSST_0 = jnp.zeros(len(ks))
dmses_var_avg_GSST_0 = jnp.zeros(len(ks))
dmses_var_std_GSST_0 = jnp.zeros(len(ks))

for ik, k in tqdm.tqdm(enumerate(ks), total=len(ks)):
    key, subkey = jax.random.split(key)
    mse_avg_avg, mse_avg_std, mse_var_avg, mse_var_std, \
    dmse_avg_avg, dmse_avg_std, dmse_var_avg, dmse_var_std = \
        dgllb.gsst.compute_mse_and_dmse__time__multisample(
            k, N_init, t_final, N_ref_avg, N_runs_in, N_runs_out, params_common,
            params_gsst_0, subkey
        )
    mses_avg_avg_GSST_0 = mses_avg_avg_GSST_0.at[ik].set(mse_avg_avg)
    mses_avg_std_GSST_0 = mses_avg_std_GSST_0.at[ik].set(mse_avg_std)
    mses_var_avg_GSST_0 = mses_var_avg_GSST_0.at[ik].set(mse_var_avg)
    mses_var_std_GSST_0 = mses_var_std_GSST_0.at[ik].set(mse_var_std)
    dmses_avg_avg_GSST_0 = dmses_avg_avg_GSST_0.at[ik].set(dmse_avg_avg)
    dmses_avg_std_GSST_0 = dmses_avg_std_GSST_0.at[ik].set(dmse_avg_std)
    dmses_var_avg_GSST_0 = dmses_var_avg_GSST_0.at[ik].set(dmse_var_avg)
    dmses_var_std_GSST_0 = dmses_var_std_GSST_0.at[ik].set(dmse_var_std)

####################### GSST data w/ time stochasticity ########################
mses_avg_avg_GSST_1 = jnp.zeros(len(ks))
mses_avg_std_GSST_1 = jnp.zeros(len(ks))
mses_var_avg_GSST_1 = jnp.zeros(len(ks))
mses_var_std_GSST_1 = jnp.zeros(len(ks))
dmses_avg_avg_GSST_1 = jnp.zeros(len(ks))
dmses_avg_std_GSST_1 = jnp.zeros(len(ks))
dmses_var_avg_GSST_1 = jnp.zeros(len(ks))
dmses_var_std_GSST_1 = jnp.zeros(len(ks))

for ik, k in tqdm.tqdm(enumerate(ks), total=len(ks)):
    key, subkey = jax.random.split(key)
    mse_avg_avg, mse_avg_std, mse_var_avg, mse_var_std, \
    dmse_avg_avg, dmse_avg_std, dmse_var_avg, dmse_var_std = \
        dgllb.gsst.compute_mse_and_dmse__time__multisample(
            k, N_init, t_final, N_ref_avg, N_runs_in, N_runs_out, params_common,
            params_gsst_1, subkey
        )
    mses_avg_avg_GSST_1 = mses_avg_avg_GSST_1.at[ik].set(mse_avg_avg)
    mses_avg_std_GSST_1 = mses_avg_std_GSST_1.at[ik].set(mse_avg_std)
    mses_var_avg_GSST_1 = mses_var_avg_GSST_1.at[ik].set(mse_var_avg)
    mses_var_std_GSST_1 = mses_var_std_GSST_1.at[ik].set(mse_var_std)
    dmses_avg_avg_GSST_1 = dmses_avg_avg_GSST_1.at[ik].set(dmse_avg_avg)
    dmses_avg_std_GSST_1 = dmses_avg_std_GSST_1.at[ik].set(dmse_avg_std)
    dmses_var_avg_GSST_1 = dmses_var_avg_GSST_1.at[ik].set(dmse_var_avg)
    dmses_var_std_GSST_1 = dmses_var_std_GSST_1.at[ik].set(dmse_var_std)

############################## plot gradient MSE ###############################
fig = plt.figure(figsize=(fig_width,fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(ks_cont, ks_cont*dmses_ana, linestyle='dashed', color='black')
ax.errorbar(ks, ks*dmses_avg_avg_GSST_0, ks*dmses_avg_std_GSST_0, \
            marker='s', capsize=3, linestyle='', color='gsst1', \
            label=r'w/o TC')
ax.errorbar(ks, ks*dmses_avg_avg_GSST_1, ks*dmses_avg_std_GSST_1, \
            marker='s', capsize=3, linestyle='', color='gsst0', \
            label=r'w/ TC')
ax.set_xscale("log")
ax.set_xlabel(r'dissociation rate $k$')
ax.set_ylabel(r"${\rm d} \mathcal{L} / {\rm d} \log k$")
ax.set_title('GS-ST')
ax.legend(loc=3, handletextpad=0.1, bbox_to_anchor=(-0.075,-0.03))
fig.savefig('./gsst_dmse_time.pdf')
