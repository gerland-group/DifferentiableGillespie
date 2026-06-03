#!/bin/env python3

from pathlib import Path
from scipy.signal import find_peaks
import jax
import jax.numpy as jnp
import numpy as np
import tqdm

import dgillespie.repr as dgllr

params__truth_and_init = jnp.load('../../params__truth_init.npy')

############################## system parameters ###############################
tau_mol = 0.3
tau_time = 5e-2
incl_timecontrib = True
params_gsst = (tau_mol, tau_time, False, incl_timecontrib)

N_runs_in = 1_000
N_runs_out = 50

def analyse_gradient_quality(i):
    ks_ref = params__truth_and_init[0,i]
    ks_init = params__truth_and_init[1,i]
    V_ref = 1.
    params_common = V_ref

    ############### integration of mean field for initial conditions ###############
    ts, phis = dgllr.meanfield.integrate_meanfield(
        ks_ref, np.array([1.,0.,0.]), 100
    )

    # identify the period of the reference parameter set
    peaks, _ = find_peaks(phis[:, 1], height=None, distance=None, prominence=0.1)
    period = ts[peaks[-1]]-ts[peaks[-2]]

    # identify the inital condition for the Gillespie simulation
    N_init_ref = np.round(phis[peaks[-1]] * V_ref, 0)

    ############################ simulation parameters #############################
    N_runs_ref = 50_000

    key = jax.random.PRNGKey(0)

    t_max = period
    ts_eval = jnp.linspace(0, t_max, 10)
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_ref)
    _, Nss_ref = jax.vmap(
        dgllr.gsst.multiple_steps__times,
        in_axes=(None, None, None, None, None, 0)
    )(
        ks_ref, ts_eval, N_init_ref, params_common, params_gsst, subkeys
    )
    Ns_eval_ref_avg = jnp.mean(Nss_ref, axis=0)
    Ns_eval_ref_avg = jnp.where(Ns_eval_ref_avg==0, 1e-20, Ns_eval_ref_avg)

    # compute the loss function and its gradient
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_out)
    _, dmses = jax.vmap(
        dgllr.gsst.compute_mse_and_grad,
        in_axes=(None, None, None, None, None, None, None, 0)
    )(
        ks_init, ts_eval, N_init_ref, Ns_eval_ref_avg, N_runs_in, params_common, params_gsst, subkeys
    )
    return dmses

dir = Path(f'./data__tau_{tau_mol:1.2f}/')
if not dir.exists():
    dir.mkdir()
dmsess_path = dir / f'dmsess__nruns_{N_runs_in}.npy'
if not dmsess_path.exists():
    jnp.save(dmsess_path,
             jnp.full(
                 (params__truth_and_init.shape[1], N_runs_out, params__truth_and_init.shape[2]),
                 jnp.nan)
            )

for i in tqdm.tqdm(range(params__truth_and_init.shape[1]),
                   total=params__truth_and_init.shape[1]):
    dmses = analyse_gradient_quality(i)
    dmsess = jnp.load(dmsess_path)
    dmsess = dmsess.at[i].set(dmses)
    jnp.save(dmsess_path, dmsess)
