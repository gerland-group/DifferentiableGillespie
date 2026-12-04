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
N_runs_out = 500
N_runs_in = 5_000
taus_mol = jnp.logspace(jnp.log10(1e-3), jnp.log10(3.), 51)
taus_time = jnp.logspace(jnp.log10(1e-3), jnp.log10(3.), 50)
use_soft = False
incl_timecontrib = True

############################ initialize randomness #############################
key = jax.random.PRNGKey(0)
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

msess_i = jnp.zeros((len(taus_time), len(ts_eval)))
varss_i = jnp.zeros((len(taus_time), len(ts_eval)))
bias2ss_i = jnp.zeros((len(taus_time), len(ts_eval)))

msess_o = jnp.zeros((len(taus_time), len(ts_eval)))
varss_o = jnp.zeros((len(taus_time), len(ts_eval)))
bias2ss_o = jnp.zeros((len(taus_time), len(ts_eval)))

dNss_avg_avg = jnp.zeros((len(taus_time), len(ts_eval)))
dNss_avg_std = jnp.zeros((len(taus_time), len(ts_eval)))
dNss_var_avg = jnp.zeros((len(taus_time), len(ts_eval)))
dNss_var_std = jnp.zeros((len(taus_time), len(ts_eval)))

index_mol = int(sys.argv[1])
tau_mol = taus_mol[index_mol]
for index_time in tqdm.tqdm(range(len(taus_time)), total=len(taus_time)):
    tau_time = taus_time[index_time]
    key, subkey = jax.random.split(key)
    mses_i, vars_i, bias2s_i, mses_o, bias2s_o, vars_o, \
    dNs_avg_avg, dNs_avg_std, dNs_var_avg, dNs_var_std = \
        evaluate_mse_bias_var(ts_eval, dNs_ana, tau_mol, tau_time, subkey)
    
    msess_i = msess_i.at[index_time].set(mses_i)
    varss_i = varss_i.at[index_time].set(vars_i)
    bias2ss_i = bias2ss_i.at[index_time].set(bias2s_i)

    msess_o = msess_o.at[index_time].set(mses_o)
    varss_o = varss_o.at[index_time].set(vars_o)
    bias2ss_o = bias2ss_o.at[index_time].set(bias2s_o)

    dNss_avg_avg = dNss_avg_avg.at[index_time].set(dNs_avg_avg)
    dNss_avg_std = dNss_avg_std.at[index_time].set(dNs_avg_std)
    dNss_var_avg = dNss_var_avg.at[index_time].set(dNs_var_avg)
    dNss_var_std = dNss_var_std.at[index_time].set(dNs_var_std)

# save the data
jnp.savez(
    './data__NEW/' + f'Nrunsin_{N_runs_in}__Nrunsout_{N_runs_out}__taumol_{tau_mol:1.4e}.npz',
    msess_i = msess_i,
    varss_i = varss_i,
    bias2ss_i = bias2ss_i,
    msess_o = msess_o,
    varss_o = varss_o,
    bias2ss_o = bias2ss_o,
    dNss_avg_avg = dNss_avg_avg,
    dNss_avg_std = dNss_avg_std,
    dNss_var_avg = dNss_var_avg,
    dNss_var_std = dNss_var_std,
    taus_time = taus_time,
    tau_mol = tau_mol,
)
