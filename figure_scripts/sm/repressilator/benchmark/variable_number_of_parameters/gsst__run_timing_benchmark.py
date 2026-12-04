#!/usr/bin/env python3

import json
import os
from pathlib import Path
import threading
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib.pyplot as plt
plt.style.use("../../../../matplotlibrc")
import numpy as np
import tqdm

from src import *
from parameter_sweep import PARAMETER_MAPS, make_ks_init
import dgillespie.repr as dgllr
import dgillespie.repr.common as repr_common


############################## system parameters ###############################
parameters = jnp.load("../../../../main/repressilator/params__truth_init.npy")
ks_reference = parameters[1, 22]
V_ref = 1.0
params_common = V_ref


############################### load shared info ###############################
data = jnp.load("../fixed_number_of_parameters/shared_info__Nin_5000000__Nout_10.npz")
Ns_eval_ref_avg = data["Ns_eval_ref_avg"]
N_init = data["N_init"]
ts_eval = data["ts_eval"]


############################ benchmark parameters ##############################
N_parameters_list = range(3, 10)
N_runs_in = 10_000
N_runs_out = 50
N_warmups = 2
seed = 0
output_dir = Path("./data_GSST")

optimal_hyperparameters = np.load('../fixed_number_of_parameters/optimal_hyperparameters__Nin_5000000__Nout_10.npz')
index = np.argwhere(optimal_hyperparameters["N_runs_ins"] == N_runs_in)[0][0]
tau_mol = optimal_hyperparameters["tau_mol_opts"][index]
tau_time = optimal_hyperparameters["tau_time_opts"][index]
use_soft = False
incl_timecontrib = True
params_gsst = (tau_mol, tau_time, use_soft, incl_timecontrib)


############################### run the analysis ###############################
if not any(device.platform == "gpu" for device in jax.devices()):
    raise RuntimeError("This benchmark expects a GPU.")

output_dir.mkdir(parents=True, exist_ok=True)
results = []
key = jax.random.PRNGKey(seed)

for N_parameters in tqdm.tqdm(N_parameters_list):
    parameter_map = PARAMETER_MAPS[N_parameters]
    repr_common.configure(parameter_map=parameter_map)
    ks_init, _ = make_ks_init(ks_reference, N_parameters)

    key, subkey = jax.random.split(key)
    func_notyetcompiled = jax.jit(
        lambda key: dgllr.gsst.compute_mse_and_grad(
            ks_init, ts_eval, N_init, Ns_eval_ref_avg, N_runs_in,
            params_common, params_gsst, key,
        )
    )
    record = perform_benchmark(
        func_notyetcompiled, None, "timing", N_warmups, N_runs_out, subkey,
        N_parameters=N_parameters,
    )
    record.update(
        N_parameters=N_parameters,
        parameter_map=np.asarray(parameter_map),
        ks_init=np.asarray(ks_init),
        N_runs_in=N_runs_in,
    )
    results.append(record)

    np.savez_compressed(
        output_dir / f"timing_p_{N_parameters}.npz",
        ts_eval=np.asarray(ts_eval),
        **record,
    )

metadata = {
    "mode": "timing",
    "estimator": "GSST",
    "jax_version": jax.__version__,
    "devices": [str(device) for device in jax.devices()],
    "N_parameters": list(N_parameters_list),
    "parameter_maps": {
        str(n): list(PARAMETER_MAPS[n]) for n in N_parameters_list
    },
    "N_runs_in": N_runs_in,
    "N_runs_out": N_runs_out,
    "N_warmups": N_warmups,
    "seed": seed,
    "tau_mol": tau_mol,
    "tau_time": tau_time,
    "use_soft": use_soft,
    "incl_timecontrib": incl_timecontrib,
    "allocator_environment": {
        name: os.environ.get(name, "<unset>")
        for name in [
            "XLA_PYTHON_CLIENT_ALLOCATOR",
            "XLA_PYTHON_CLIENT_PREALLOCATE",
            "XLA_PYTHON_CLIENT_MEM_FRACTION",
        ]
    },
}
with (output_dir / "timing_metadata.json").open("w") as handle:
    json.dump(metadata, handle, indent=2)

############################## plotting results ################################
fig, ax = plt.subplots()
ax.errorbar(
    [result["N_parameters"] for result in results],
    [result["runtime_median"] for result in results],
    yerr=np.array([
        [result["runtime_median"] - result["runtime_q10"] for result in results],
        [result["runtime_q90"] - result["runtime_median"] for result in results],
    ]),
    marker="x",
)
ax.set_xlabel("number of free parameters")
ax.set_ylabel("runtime (s)")
plt.show()
