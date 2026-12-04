#!/bin/env python3

import jax
import jax.numpy as jnp
from math import factorial
import numpy as np
jax.config.update("jax_enable_x64", True)
from scipy.signal import find_peaks
import sys
import dgillespie.repr as dgllr

def generate_permutation(items, index):    
    n = len(items)
    total = factorial(n)
    if not 0 <= index < total:
        raise IndexError(f"index must be between 0 and {total - 1}")
    remaining = list(items)
    result = []
    for size in range(n, 0, -1):
        block_size = factorial(size - 1)
        position, index = divmod(index, block_size)
        result.append(remaining.pop(position))
    return result

order_index = int(sys.argv[1])
print('order index:', order_index)
order = jnp.array(generate_permutation([0,1,2,3,4,5], order_index))
dgllr.ap__flipped_category_order.configure(
    order = order
)

kp_ref = 100.
Kd_ref = 6.66
n_ref = 3.
ks_ref = jnp.array([kp_ref, Kd_ref, n_ref])
V_ref = 1.
params_common = V_ref
# Ns_steps = tuple([int(i) for i in jnp.arange(0, 3_100, 100)])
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

# @jax.jit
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

############################ study path difference #############################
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

# save the data
jnp.savez(
    f'./data/data__order_index_{order_index:d}.npz',
    Ns_avg_avg = Ns_avg_avg, 
    Ns_std_avg = Ns_std_avg,
    dNs_var_avg = dNs_var_avg, 
    dNs_var_std = dNs_var_std,
    M2_avg_avg = M2_avg_avg,
    M2_avg_std = M2_avg_std,
    w2_avg_avg = w2_avg_avg,
    w2_avg_std = w2_avg_std,
    dw_avg_avg = dw_avg_avg,
    dw_avg_std = dw_avg_std
)
