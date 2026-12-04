#!/bin/env python3

from pathlib import Path
from scipy.signal import find_peaks
import jax
import jax.numpy as jnp
import numpy as np
import sys

import dgillespie.repr as dgllr

############################## system parameters ###############################
n_ref = 3.
V_ref = 1.
params_common = V_ref
dN_init = jnp.zeros((3,3))

############################# estimator parameters #############################
use_timescore = True
# N_runs = 1_000
N_runs = int(sys.argv[2])
N_runs_ref = 50_000
lr = 0.10

############################## perform curve fit ###############################
def perform_fit(ks_ref, ks_init, key):
    print('true parameters: ', ks_ref)
    print('initial parameters: ', ks_init)

    # integrate the mean-field ode for the reference parameter set
    ts, phis = dgllr.meanfield.integrate_meanfield(
        ks_ref, np.array([1.,0.,0.]), 100
    )

    # identify the period of the reference parameter set
    peaks, _ = find_peaks(phis[:, 1], height=None, distance=None, prominence=0.1)
    period = ts[peaks[-1]]-ts[peaks[-2]]

    # identify the inital condition for the Gillespie simulation
    N_init_ref = np.round(phis[peaks[-1]] * V_ref, 0)
    N_init_ref = np.where(N_init_ref == 0, 1, N_init_ref)

    # perform the Gillespie simulation for reference paraemeter set
    t_max = period
    ts_eval = jnp.linspace(0, t_max, 10)
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_ref)
    _, Nss_ref, _ = jax.vmap(
        dgllr.score.multiple_steps__times,
        in_axes=(None, None, None, None, None, None, 0)
    )(
        ks_ref, ts_eval, N_init_ref, dN_init, params_common, use_timescore, subkeys
    )
    Ns_eval_ref_avg = jnp.mean(Nss_ref, axis=0)
    Ns_eval_ref_avg = jnp.where(Ns_eval_ref_avg==0, 1e-20, Ns_eval_ref_avg)

    # perform the curve fit
    N_steps_max = 500
    key, subkey = jax.random.split(key)
    n_steps, kslog_fin, mse_fin = dgllr.score.optimize_via_sdg(
        jnp.log(ks_init), ts_eval, N_init_ref, Ns_eval_ref_avg, N_runs, params_common, \
        use_timescore, lr, N_steps_max, key
    )
    ks_fin = jnp.exp(kslog_fin)

    return ks_fin, mse_fin, n_steps


print("N_runs: ", N_runs)
print("learning rate: ", lr)

params__truth_init = jnp.load('../../params__truth_init.npy')

dir = Path('./data/')
mses_path = dir / f'mses__fit__sf__lr_{lr:1.2f}__nruns_{N_runs}.npy'
if not mses_path.exists():
    jnp.save(mses_path, jnp.full(params__truth_init.shape[1], jnp.nan))
params_fit_path = dir / f'params__fit__sf__lr_{lr:1.2f}__nruns_{N_runs}.npy'
if not params_fit_path.exists():
    jnp.save(params_fit_path,
             jnp.full((3, params__truth_init.shape[1], params__truth_init.shape[2]),
                      jnp.nan))

# # local
# key = jax.random.PRNGKey(0)
# for i in range(params__truth_init.shape[1]):
#     ks_ref = params__truth_init[0,i]
#     ks_init = params__truth_init[1,i]
#     key, subkey = jax.random.split(key)
#     ks_fit, mse_fit, n_steps = perform_fit(ks_ref, ks_init, subkey)
#     dir = './data/'
#     mses = jnp.load(mses_path)
#     mses = mses.at[i].set(mse_fit)
#     jnp.save(mses_path, mses)
#     params__fit = jnp.load(params_fit_path)
#     params__fit = params__fit.at[0,i].set(ks_ref)
#     params__fit = params__fit.at[1,i].set(ks_init)
#     params__fit = params__fit.at[2,i].set(ks_fit)
#     jnp.save(params_fit_path, params__fit)

# cluster
key = jax.random.PRNGKey(0)
i = int(sys.argv[1])
ks_ref = params__truth_init[0,i]
ks_init = params__truth_init[1,i]
key, subkey = jax.random.split(key)
ks_fit, mse_fit, n_steps = perform_fit(ks_ref, ks_init, subkey)
dir = './data/'
mses = jnp.load(mses_path)
mses = mses.at[i].set(mse_fit)
jnp.save(mses_path, mses)
params__fit = jnp.load(params_fit_path)
params__fit = params__fit.at[0,i].set(ks_ref)
params__fit = params__fit.at[1,i].set(ks_init)
params__fit = params__fit.at[2,i].set(ks_fit)
jnp.save(params_fit_path, params__fit)