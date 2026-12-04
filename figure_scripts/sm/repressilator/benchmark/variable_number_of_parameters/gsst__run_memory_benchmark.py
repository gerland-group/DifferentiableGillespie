#!/usr/bin/env python3

import json
import os
from pathlib import Path

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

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


############################### system parameters ##############################
parameters = jnp.load("../../../../main/repressilator/params__truth_init.npy")
ks_reference = parameters[1, 22]
params_common = 1.0

############################### load shared info ###############################
data = jnp.load("../fixed_number_of_parameters/shared_info__Nin_5000000__Nout_10.npz")
Ns_eval_ref_avg = data["Ns_eval_ref_avg"]
N_init = data["N_init"]
ts_eval = data["ts_eval"]

############################ benchmark parameters ##############################
N_parameters_list = list(range(3, 10))
N_runs_in = 10_000
N_warmups = 0
N_runs_out = 1
seed = 0
output_dir = Path("./data_GSST")

optimal_hyperparameters = np.load("../fixed_number_of_parameters/optimal_hyperparameters__Nin_5000000__Nout_10.npz")
index = np.argwhere(optimal_hyperparameters["N_runs_ins"] == N_runs_in)[0, 0]
tau_mol = float(optimal_hyperparameters["tau_mol_opts"][index])
tau_time = float(optimal_hyperparameters["tau_time_opts"][index])
use_soft = False
incl_timecontrib = True
params_gsst = (tau_mol, tau_time, use_soft, incl_timecontrib)

############################### run the analysis ###############################
if not any(device.platform == "gpu" for device in jax.devices()):
    raise RuntimeError("This benchmark expects a GPU.")

output_dir.mkdir(parents=True, exist_ok=True)
print("Devices:", jax.devices())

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
        func_notyetcompiled, None, "memory", N_warmups, N_runs_out, subkey,
        N_parameters=N_parameters,
    )
    record.update(
        N_parameters=N_parameters,
        parameter_map=np.asarray(parameter_map),
        ks_init=np.asarray(ks_init),
        N_runs_in=N_runs_in,
        tau_mol=tau_mol,
        tau_time=tau_time,
    )
    results.append(record)

    peak_mib = record["memory_peakinuse"][0] / 2**20
    tqdm.tqdm.write(
        f"p={N_parameters}: peak={peak_mib:.2f} MiB; "
        f"requested={record['memory_sumrequested'][0] / 2**20:.2f} MiB; "
        f"allocated={record['memory_sumallocated'][0] / 2**20:.2f} MiB"
    )
    np.savez_compressed(
        output_dir / f"memory_p_{N_parameters}.npz",
        ts_eval=np.asarray(ts_eval),
        **record,
    )

metadata = {
    "mode": "memory",
    "estimator": "GSST",
    "jax_version": jax.__version__,
    "devices": [str(device) for device in jax.devices()],
    "N_parameters": N_parameters_list,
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
with (output_dir / "memory_metadata.json").open("w") as handle:
    json.dump(metadata, handle, indent=2)

plt.plot(
    N_parameters_list,
    [result["memory_sumrequested"][0] for result in results],
    marker="x",
)
plt.xlabel("number of free parameters")
plt.ylabel("peak GPU memory (bytes)")
plt.show()
