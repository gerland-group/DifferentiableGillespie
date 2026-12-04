#!/usr/bin/env python3

import json
import os
from pathlib import Path
import threading
import time

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib.pyplot as plt
plt.style.use("../../../../matplotlibrc")
import numpy as np
import tqdm

from src import *

import dgillespie.repr as dgllr


############################## system parameters ###############################
parameters = jnp.load("../../../../main/repressilator/params__truth_init.npy")
ks_ref = parameters[0, 22]
ks_init = parameters[1, 22]
V_ref = 1.0
params_common = V_ref


############################### load shared info ###############################
data = jnp.load("./shared_info__Nin_5000000__Nout_10.npz")
Ns_eval_ref_avg = data["Ns_eval_ref_avg"]
N_init = data["N_init"]
dmse_ana = data["dmse_avg"]
dmse_std_SF = data["dmse_std"]
ts_eval = data["ts_eval"]


############################ benchmark parameters ##############################
mode = "memory"  # "timing" or "memory"
N_warmups = 0
N_runs_out = 1
output_dir = Path("./data_GSST__pareto")


############################### GSST parameters ################################
use_soft = False
incl_timecontrib = True
seed = 0

optimal_hyperparameters = jnp.load("./optimal_hyperparameters__Nin_5000000__Nout_10.npz")
gsst_settings = [
    (
        int(optimal_hyperparameters["N_runs_ins"][i]),
        float(optimal_hyperparameters["tau_mol_opts"][i]),
        float(optimal_hyperparameters["tau_time_opts"][i]),
    )
    for i in range(len(optimal_hyperparameters["N_runs_ins"]))
]
gsst_settings.append(
    (30_000, optimal_hyperparameters['tau_mol_opts'][-1], optimal_hyperparameters['tau_time_opts'][-1])
)
gsst_settings.append(
    (100_000, optimal_hyperparameters['tau_mol_opts'][-1], optimal_hyperparameters['tau_time_opts'][-1])
)
gsst_settings.append(
    (300_000, optimal_hyperparameters['tau_mol_opts'][-1], optimal_hyperparameters['tau_time_opts'][-1])
)

############################### run the analysis ###############################
if mode not in ("timing", "memory"):
    raise ValueError("Set mode to 'timing' or 'memory'.")
if not any(device.platform == "gpu" for device in jax.devices()):
    raise RuntimeError("This script expects a GPU.")

output_dir.mkdir(parents=True, exist_ok=True)
print("Mode:", mode)
print("Devices:", jax.devices())
print("Analytical d L / dk:", dmse_ana)

results = []
key = jax.random.PRNGKey(seed)

for N_runs_in, tau_mol, tau_time in tqdm.tqdm(gsst_settings):
    key, subkey = jax.random.split(key)
    params_gsst = (tau_mol, tau_time, use_soft, incl_timecontrib)

    func_notyetcompiled = jax.jit(
        lambda key: dgllr.gsst.compute_mse_and_grad(
            ks_init,
            ts_eval,
            N_init,
            Ns_eval_ref_avg,
            N_runs_in,
            params_common,
            params_gsst,
            key,
        )
    )
    record = perform_benchmark(
        func_notyetcompiled,
        dmse_ana,
        mode,
        N_warmups,
        N_runs_out,
        subkey,
    )
    record.update(
        N_runs_in=N_runs_in,
        tau_mol=tau_mol,
        tau_time=tau_time,
    )
    results.append(record)

    peaks = record["memory_peaks"] / 2**20
    tqdm.tqdm.write(
        f"n={N_runs_in}, tau_mol={tau_mol:.4g}, tau_time={tau_time:.4g}: "
        f"peak={np.mean(peaks):.2f} MiB"
    )

    np.savez_compressed(
        output_dir / f"{mode}_n_{N_runs_in}.npz",
        ts_eval=np.asarray(ts_eval),
        **record,
    )


metadata = {
    "mode": mode,
    "jax_version": jax.__version__,
    "devices": [str(device) for device in jax.devices()],
    "N_runs_ins": [setting[0] for setting in gsst_settings],
    "taus_mol": [setting[1] for setting in gsst_settings],
    "taus_time": [setting[2] for setting in gsst_settings],
    "use_soft": use_soft,
    "incl_timecontrib": incl_timecontrib,
    "N_runs_out": N_runs_out,
    "N_warmups": N_warmups,
    "seed": seed,
    "allocator_environment": {
        name: os.environ.get(name, "<unset>")
        for name in [
            "XLA_PYTHON_CLIENT_ALLOCATOR",
            "XLA_PYTHON_CLIENT_PREALLOCATE",
            "XLA_PYTHON_CLIENT_MEM_FRACTION",
        ]
    },
}
with (output_dir / f"{mode}_metadata.json").open("w") as handle:
    json.dump(metadata, handle, indent=2)


################################## plotting ####################################
memories = [result["memory_peaks"] for result in results]
plt.plot([setting[0] for setting in gsst_settings], memories, marker="x")
plt.xscale("log")
plt.yscale("log")
plt.xlabel("Number of runs")
plt.ylabel("Peak GPU memory (bytes)")
plt.show()
