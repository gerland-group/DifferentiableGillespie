#!/bin/env python3

import jax
import jax.numpy as jnp
import numpy as np
jax.config.update("jax_enable_x64", True)
from scipy.signal import find_peaks
import tqdm

import matplotlib.pyplot as plt
plt.style.use('../../../matplotlibrc')
import dgillespie.repr as dgllr
dgllr.ap__flipped_category_order.configure(
    order = jnp.array([4, 5, 1, 0, 3, 2]) # permutation corresponding to order index 583
)

kp_ref = 100.
Kd_ref = 6.66
n_ref = 3.
ks_ref = jnp.array([kp_ref, Kd_ref, n_ref])
V_ref = 1.
params_common = V_ref
Ns_steps = tuple(map(int, np.unique(np.rint(np.logspace(1, jnp.log10(4_000), 20)))))
key = jax.random.PRNGKey(0)

############# integration of mean field for initial conditions #############
ts, phis = dgllr.meanfield.integrate_meanfield(
    ks_ref, np.array([1.,0.,0.]), 100
)

# identify the period of the reference parameter set
peaks, _ = find_peaks(phis[:, 1], height=None, distance=None, prominence=0.1)
period = ts[peaks[-1]]-ts[peaks[-2]]

# identify the inital condition for the Gillespie simulation
N_init_ref = np.round(phis[peaks[-1]] * V_ref, 0)

############################ perform the simulation ############################
def evaluate_value_and_grad(N_runs_in, key):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_in)
    
    # sample the trajectories
    tss_primal, _, Nss_eval_primal, Nss_eval_alt, wss, dwss = jax.vmap(
        dgllr.ap__flipped_category_order.multiple_steps__nsteps_given_steps,
        in_axes=(None, None, None, None, 0)
    )(
        ks_ref, Ns_steps, N_init_ref, params_common, subkeys
    )
    # evaluate the gradient based on the trajectories
    p1 = jnp.einsum(
        'rsk,rski->rsik', wss, Nss_eval_alt
    )
    p2 = jnp.einsum(
        'rsk,rsi->rsik', wss, Nss_eval_primal
    )

    # evaluate the average over trajectories
    ts_avg = jnp.mean(tss_primal, axis=0)
    Ns_avg = jnp.mean(Nss_eval_primal, axis=0)
    Ns_var = jnp.var(Nss_eval_primal, axis=0)
    dNs_avg = jnp.mean(p1-p2, axis=0)
    dNs_var = jnp.var(p1-p2, axis=0)
    
    return ts_avg, Ns_avg, Ns_var, dNs_avg, dNs_var, \
           wss, dwss, Nss_eval_primal, Nss_eval_alt

N_runs_out = 100
N_runs_in = 10_000

key, subkey = jax.random.split(key)
subkeys = jax.random.split(subkey, N_runs_out)

ts_avgs, Ns_avgs, Ns_vars, dNs_avgs, dNs_vars, \
wsss, dwsss, Nsss_prim, Nsss_alt = jax.vmap(
    evaluate_value_and_grad, in_axes=(None, 0)
)(
    N_runs_in, subkeys
)
ts_avg_avg = jnp.mean(ts_avgs, axis=0)
Ns_avg_avg = jnp.mean(Ns_avgs, axis=0)
Ns_std_avg = jnp.mean(jnp.sqrt(Ns_vars), axis=0)
dNs_var_avg = jnp.mean(dNs_vars, axis=0)
dNs_var_std = jnp.std(dNs_vars, axis=0)

# pick parameter kp (i.e., index 0)
# shape(Nsss_alt) = (N_runs_out, N_runs_in, N_steps, N_params, N_species)
M = Nsss_alt[:,:,:,0,:] - Nsss_prim
M2_avg_avg = jnp.mean(jnp.mean(M**2, axis=1), axis=0)
M2_avg_std = jnp.std(jnp.mean(M**2, axis=1), axis=0)
w2_avg_avg = jnp.mean(jnp.mean(wsss[:,:,:,0]**2, axis=1), axis=0)
w2_avg_std = jnp.std(jnp.mean(wsss[:,:,:,0]**2, axis=1), axis=0)
dw_avg_avg = jnp.mean(jnp.mean(dwsss[:,:,:,0], axis=1), axis=0)
dw_avg_std = jnp.std(jnp.mean(dwsss[:,:,:,0], axis=1), axis=0)
dw2_avg_avg = jnp.mean(jnp.mean(dwsss[:,:,:,0]**2, axis=1), axis=0)
dw2_avg_std = jnp.std(jnp.mean(dwsss[:,:,:,0]**2, axis=1), axis=0)

############################### analyze weights ################################
def evaluate_category_averaged_weight(N):
    indices = jnp.arange(6) # number of possible categories

    rs, rtot = dgllr.common__flipped_category_order.compute_rates(ks_ref, N, params_common)
    ps = rs/rtot
    drs, drtot = dgllr.common__flipped_category_order.compute_grad_rates_k(ks_ref, N, params_common)
    dps = drs/rtot - jnp.einsum('r,k->rk', rs/rtot**2, drtot)
    dps_cumsum = jnp.cumsum(dps, axis=0)

    ws = jax.vmap(
        lambda index: \
            jnp.sum(
                dgllr.ap__flipped_category_order.compute_weights(
                    ks_ref, index, ps, dps_cumsum
                ), axis=0)
    )(
        indices
    )

    ws_full = jax.vmap(
        dgllr.ap__flipped_category_order.compute_weights,
        in_axes=(None, 0, None, None)
    )(
        ks_ref, indices, ps, dps_cumsum
    )

    return jnp.sum(ps*ws[:,0]), dps

# idea: evaluate average weight at around the 1000th Gillespie step
# step 1: construct empirical histogram of molecule counts state at around 1000 steps
Nsss_prim_flat = jnp.reshape(Nsss_prim, (-1, Nsss_prim.shape[2], Nsss_prim.shape[3]))
istep = int(jnp.argmin(np.abs(jnp.array(Ns_steps) - 1000)))
states = jnp.unique(Nsss_prim_flat[:,istep,:], axis=0)
counts = []
for i, state in tqdm.tqdm(enumerate(states), total=len(states)):
    counts.append(int(jnp.sum(Nsss_prim_flat[:,istep,:] == state)))
counts = jnp.array(counts)

# step 2: evaluate weights reaction-category averaged weights for each molcule count state
cat_averaged_weights, dpss = jax.vmap(
    evaluate_category_averaged_weight
)(
    states
)

# step 2 -- alternative: evaluate weights directly from the cumulative summation
def evaluate_category_averaged_weight_directly(dps_cumsum):
    val = jnp.sum(-dps_cumsum * (dps_cumsum < 0), axis=0)[0] \
        + jnp.sum(dps_cumsum[0:-1] * (dps_cumsum[0:-1] > 0), axis=0)[0]
    return val

dpss_cumsum = jnp.cumsum(dpss, axis=1)
cat_averaged_weights__dir = jax.vmap(
    evaluate_category_averaged_weight_directly
)(
    dpss_cumsum
)
assert jnp.all(jnp.isclose(cat_averaged_weights, cat_averaged_weights__dir))

# step 3: average the weights over the possible molecule count states
dw_avg_ana = jnp.sum(cat_averaged_weights * counts) / jnp.sum(counts)

# compare the estimated weight to the trajectory-averaged weight
print('local per-step weight estimate: ', dw_avg_ana)
print('local per-step weight: ', dw_avg_avg[istep])
print('trajectory-averaged per-step weight: ', jnp.mean(dw_avg_avg))
