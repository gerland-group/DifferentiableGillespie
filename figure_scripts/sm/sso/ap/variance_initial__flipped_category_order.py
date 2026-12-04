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

############################## system parameters ###############################
N_A_tot = 200
N_B_tot = 200
V = 20.
k_ref = N_A_tot/(2*V)
params_common = (N_A_tot, N_B_tot, V)

############################# sampling parameters ##############################
N_runs_out = 10
N_runs_in = 10_000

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

############################## generate the data ###############################
key, subkey = jax.random.split(key)
subkeys = jax.random.split(subkey, N_runs_out)
Ns_avgs, Ns_stds, dNs_avgs, dNs_stds, ws2_avgs, ws_avgs, deltasss, Nsss_prim, Nsss_alt, wsss = \
jax.vmap(
    dgllb.ap__flipped_category_order.compute_Nfinal_and_dNfinal__nsteps_given_steps__sample_Ninit,
    in_axes=(None, None, None, None, 0)
)(
    k_ref, tuple([0]), N_runs_in, params_common, subkeys
)
Ns_avg_avg = jnp.mean(Ns_avgs, axis=0)
Ns_var_avg = jnp.mean(Ns_stds**2, axis=0)
dNs_avg_avg = jnp.mean(dNs_avgs, axis=0)
dNs_avg_std = jnp.std(dNs_avgs, axis=0)
dNs_var_avg = jnp.mean(dNs_stds**2, axis=0)
dNs_var_std = jnp.std(dNs_stds**2, axis=0)
ws2_avg_avg = jnp.mean(ws2_avgs, axis=0)
ws2_avg_std = jnp.std(ws2_avgs, axis=0)
ws_avg_avg = jnp.mean(ws_avgs, axis=0)
ws_avg_std = jnp.std(ws_avgs, axis=0)

Ns_mol = jnp.arange(len(ps_ss))
ps_ass, dps_ass = jax.vmap(
    jax.value_and_grad(
        dgllb.common.compute_probability,
        argnums=0
    ),
    in_axes=(None, 0, None)
)(
    k_ref, Ns_mol, params_common
)

# for positive epsilon
w02_avg_pe = jnp.sum(ps_ss * (jnp.array([0, *jnp.cumsum(dps_ss)[:-1]]) / ps_ss)**2 )
dN_var_ana_pe = w02_avg_pe - dN_ana**2

# for negative epsiilon
w02_avg_ne = jnp.sum(ps_ss * (jnp.cumsum(dps_ss) / ps_ss)**2)
dN_var_ana_ne = w02_avg_ne - dN_ana**2

print('empirically observed variance Var[d N_0 / d k] (for epsilon > 0): ',
      dNs_var_avg[0], '+-', dNs_var_std[0])
print('analytically evaluated variance Var[d N_0 / d k] (for epsilon > 0): ', dN_var_ana_pe)
print('analytically evaluated variance Var[d N_0 / d k] (for epsilon < 0): ', dN_var_ana_ne)
