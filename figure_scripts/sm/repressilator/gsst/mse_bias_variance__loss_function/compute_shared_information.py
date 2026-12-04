#!/bin/env python3

import dgillespie.repr as dgllr
import jax
import jax.numpy as jnp
import numpy as np
from scipy.signal import find_peaks
import tqdm

def mean_field(ks):
    # integrate the mean-field ode for the reference parameter set
    ts, phis = dgllr.meanfield.integrate_meanfield(
        ks, np.array([1.,0.,0.]), 100
    )

    # identify the period of the reference parameter set
    peaks, _ = find_peaks(phis[:, 1], height=None, distance=None, prominence=0.1)
    period = ts[peaks[-1]]-ts[peaks[-2]]

    # identify the inital condition for the Gillespie simulation
    N_init = np.round(phis[peaks[-1]] * V_ref, 0)
    N_init = np.where(N_init == 0, 1, N_init)

    # perform the Gillespie simulation for reference paraemeter set
    t_max = period
    ts_eval = jnp.linspace(0, t_max, 10)

    return ts_eval, N_init

############################## system parameters ###############################
parameters = jnp.load('../../../../main/repressilator/params__truth_init.npy')
ks_ref = parameters[0,22]
ks_init = parameters[1,22]
V_ref = 1.
params_common = V_ref

########################## deterministic integration ###########################
ts_eval, N_init_ref = mean_field(ks_ref)

########################### SF estimator properties ############################
use_timescore = True
N_runs_ref = 5_000_000
N_runs_in = 5_000_000
N_runs_out = 10

######################## simulate reference trajectory #########################
key = jax.random.PRNGKey(0)
key, subkey = jax.random.split(key)
subkeys = jax.random.split(subkey, N_runs_ref)
_, Nss_ref, _ = jax.vmap(
    dgllr.score.multiple_steps__times,
    in_axes=(None, None, None, None, None, None, 0)
)(
    ks_ref, ts_eval, N_init_ref, jnp.zeros((len(N_init_ref),len(ks_ref))), \
    params_common, use_timescore, subkeys
)
Ns_eval_ref_avg = jnp.mean(Nss_ref, axis=0)
Ns_eval_ref_avg = jnp.where(Ns_eval_ref_avg==0, 1e-20, Ns_eval_ref_avg)

######################### evaluate reference gradient ##########################
key, subkey = jax.random.split(key)
subkeys = jax.random.split(subkey, N_runs_out)
_, N_init = mean_field(ks_init)
results = []
for start in tqdm.tqdm(range(0, len(subkeys), 3), total=len(subkeys)//3):
    result = jax.vmap(
        dgllr.score.compute_mse_and_grad,
        in_axes=(None, None, None, None, None, None, None, 0),
    )(
        ks_init, ts_eval, N_init, Ns_eval_ref_avg,
        N_runs_in, params_common, use_timescore,
        subkeys[start:start + 3],
    )
    jax.block_until_ready(result)
    results.append(result)

mses, dmses = jax.tree.map(
    lambda *parts: jax.numpy.concatenate(parts, axis=0),
    *results,
)

mse_avg = jnp.mean(mses, axis=0)
mse_std = jnp.std(mses, axis=0)
dmse_avg = jnp.mean(dmses, axis=0)
dmse_std = jnp.std(dmses, axis=0)

################################ save the data #################################
jnp.savez(
    './shared_info.npz',
    ts_eval = ts_eval,
    Ns_eval_ref_avg = Ns_eval_ref_avg,
    N_init = N_init,
    mse_avg = mse_avg,
    mse_std = mse_std,
    dmse_avg = dmse_avg,
    dmse_std = dmse_std,
)
