#!/bin/env python3

import dgillespie.repr as dgllr
import jax
import jax.numpy as jnp
import numpy as np
from scipy.signal import find_peaks
import sys

############################## system parameters ###############################
parameters = jnp.load('../../../../main/repressilator/params__truth_init.npy')
ks_ref = parameters[0,22]
ks_init = parameters[1,22]
V_ref = 1.
params_common = V_ref

############################### load shared info ###############################
data = jnp.load('./shared_info.npz')
Ns_eval_ref_avg = data["Ns_eval_ref_avg"]
N_init = data["N_init"]
dmse_avg_SF = data["dmse_avg"]
dmse_std_SF = data["dmse_std"]
ts_eval = data["ts_eval"]

############################# estimator parameters #############################
index_mol = int(sys.argv[1])
taus_mol = jnp.logspace(jnp.log10(1e-3), jnp.log10(3e0), 51)
taus_time = jnp.logspace(jnp.log10(1e-3), jnp.log10(3e0), 50)
tau_mol = taus_mol[index_mol]
use_soft = False
incl_timecontrib = True
N_runs_in = 1_000 # same number of runs as in the main text
N_runs_out = 500

############################## run GSST estimator ##############################
key = jax.random.PRNGKey(0)

for index_time in range(len(taus_time)):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_out)

    tau_time = taus_time[index_time]
    params_gsst = (tau_mol, tau_time, use_soft, incl_timecontrib)
    
    _, dmses = jax.vmap(
        dgllr.gsst.compute_mse_and_grad,
        in_axes=(None, None, None, None, None, None, None, 0)
    )(
        ks_init, ts_eval, N_init, Ns_eval_ref_avg, N_runs_in, params_common, params_gsst, subkeys
    )
    dmse_avg = jnp.mean(dmses, axis=0)
    dmse_var = jnp.var(dmses, axis=0)

    jnp.savez(
        f'./data/data__tau_mol_{tau_mol:1.4e}__tau_time_{tau_time:1.4e}.npz',
        dmse_avg = dmse_avg,
        dmse_var = dmse_var,
        tau_mol = tau_mol,
        tau_time = tau_time
    )