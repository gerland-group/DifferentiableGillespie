#!/bin/env python3

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
plt.style.use('../../../../matplotlibrc')
import tqdm
import sys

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
ts_eval = jnp.array([0.1])

############################# sampling parameters ##############################
N_runs_out = 100
N_runs_in = 10_000
# # set 1
# tau_mol = 1.85564108
# tau_time = 0.04286651
# set 2
tau_mol = 1.34712883
tau_time = 0.01365798
use_soft = False
incl_timecontrib = True

############################ initialize randomness #############################
key = jax.random.PRNGKey(1)
key, subkey = jax.random.split(key)

######################### compute analytical gradient ##########################
def evaluate_analytical_gradient():
    Ntot = params_common[0]
    W, dW = dgllb.common.construct_Wmatrix(k_ref, params_common)
    dN_ana = jax.jacfwd(
        lambda k_ref, W, dW: jnp.sum(\
            jnp.arange(0, Ntot+1, 1) \
            * dgllb.common.compute_molecule_number_distribution_steady_state_exact(k_ref, W, dW)
        ), argnums=0
    )(k_ref, W, dW)
    return dN_ana

def evaluate_mse_bias_var(ts_eval, dNs_ana, tau_mol, tau_time, key):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_out)
    params_gsst = tau_mol, tau_time, use_soft, incl_timecontrib
    Ns_avgs, Ns_stds, dNs_avgs, dNs_stds = jax.vmap(
        dgllb.gsst.compute_Nfinal_and_dNfinal__times__sample_Ninit,
        in_axes=(None, None, None, None, None, 0)
    )(
        k_ref, ts_eval, N_runs_in, params_common, params_gsst, subkeys
    )
    dNs_avg_avg = jnp.mean(dNs_avgs, axis=0)
    dNs_avg_std = jnp.std(dNs_avgs, axis=0)
    dNs_var_avg = jnp.mean(dNs_stds**2, axis=0)
    dNs_var_std = jnp.std(dNs_stds**2, axis=0)

    mses_i = jnp.mean((dNs_avgs - dNs_ana)**2 + dNs_stds**2, axis=0)
    mses_o = jnp.mean((dNs_avgs - dNs_ana)**2, axis=0)
    
    bias2s_i = jnp.mean( (dNs_avgs - dNs_ana)**2 , axis=0)
    bias2s_o = (dNs_avg_avg - dNs_ana)**2

    vars_i = dNs_var_avg
    vars_o = dNs_avg_std**2

    return mses_i, vars_i, bias2s_i, mses_o, bias2s_o, vars_o, \
           dNs_avg_avg, dNs_avg_std, dNs_var_avg, dNs_var_std


############################### run simulations ################################
dNs_ana = evaluate_analytical_gradient()

key, subkey = jax.random.split(key)
mses_i, vars_i, bias2s_i, mses_o, bias2s_o, vars_o, \
dNs_avg_avg, dNs_avg_std, dNs_var_avg, dNs_var_std = \
    evaluate_mse_bias_var(ts_eval, dNs_ana, tau_mol, tau_time, subkey)

# save the data
jnp.savez(
    './data/' + \
    f'Nrunsin_{N_runs_in}__Nrunsout_{N_runs_out}__taumol_{tau_mol:1.4e}__tautime_{tau_time:1.4e}.npz',
    mses_i = mses_i,
    vars_i = vars_i,
    bias2s_i = bias2s_i,
    mses_o = mses_o,
    vars_o = vars_o,
    bias2s_o = bias2s_o,
    dNs_avg_avg = dNs_avg_avg,
    dNs_avg_std = dNs_avg_std,
    dNs_var_avg = dNs_var_avg,
    dNs_var_std = dNs_var_std,
    tau_time = tau_time,
    tau_mol = tau_mol,
)
