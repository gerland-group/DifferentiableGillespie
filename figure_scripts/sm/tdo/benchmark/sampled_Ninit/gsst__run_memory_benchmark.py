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

import dgillespie.bima as dgllb

############################## system parameters ###############################
N_A_tot = 200
N_B_tot = 200
V = 20.0
k_ref = N_A_tot / (2 * V)
params_common = (N_A_tot, N_B_tot, V)
ts_eval = jnp.array([0.10])

############################ benchmark parameters ##############################
mode = "memory"  # "timing" or "memory"
# N_runs_ins = [3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000]
N_runs_ins = [300, 1_000]
N_runs_out = 1
N_warmups = 0
output_dir = Path(f'./data_GSST_t={ts_eval[-1]:1.2f}')

############################### GSST parameters ################################
use_soft = False
incl_timecontrib = True
seed = 0
gsst_settings = [
    ("GSST_B", 1.8556410847630591, 0.02625627819181305),
    ("GSST_C", 1.3471288257976297, 0.0016326194826060754)
]

############################### run the analysis ###############################
if mode not in ("timing", "memory"):
    raise ValueError("Set mode to 'timing' or 'memory'.")
if not any(device.platform == "gpu" for device in jax.devices()):
    raise RuntimeError("This script expects a GPU.")

output_dir.mkdir(parents=True, exist_ok=True)
print("Mode:", mode)
print("Devices:", jax.devices())

results = []
key = jax.random.PRNGKey(seed)
configurations = [
    (label, tau_mol, tau_time, N_runs_in)
    for label, tau_mol, tau_time in gsst_settings
    for N_runs_in in N_runs_ins
]

# loop through all the options under investigation
for label, tau_mol, tau_time, N_runs_in in tqdm.tqdm(
    configurations
):
    key, subkey = jax.random.split(key)
    
    # define the function that is supposed to be benchmarked
    params_gsst = (float(tau_mol), float(tau_time), use_soft, incl_timecontrib)
    func_notyetcompiled = jax.jit(
        lambda key: dgllb.gsst.compute_Nfinal_and_dNfinal__times__sample_Ninit(
            k_ref, ts_eval, N_runs_in, params_common, params_gsst, key
        )
    )
    dNs_ana = jnp.zeros(len(ts_eval))
    record = perform_benchmark(
        func_notyetcompiled, dNs_ana, mode, 
        N_warmups, N_runs_out, subkey
    )
    record.update(
        N_runs_in=N_runs_in
    )
    results.append(record)

    peaks = record["memory_peaks"] / 2**20
    tqdm.tqdm.write(
        f"n={N_runs_in}: "
        f"peak={np.mean(peaks):.2f} MiB"
    )

    # save data
    np.savez_compressed(
        output_dir / f"{mode}_{label}_n_{N_runs_in}.npz",
        ts_eval=np.asarray(ts_eval), **record
    )

metadata = {
    "mode": mode,
    "jax_version": jax.__version__,
    "devices": [str(device) for device in jax.devices()],
    "N_A_tot": N_A_tot,
    "N_B_tot": N_B_tot,
    "V": V,
    "k_ref": k_ref,
    "ts_eval": np.asarray(ts_eval).tolist(),
    "N_runs_ins": N_runs_ins,
    "N_runs_out": N_runs_out,
    "N_warmups": N_warmups,
    "gsst_settings": gsst_settings,
    "seed": seed,
    "use_soft": use_soft,
    "incl_timecontrib": incl_timecontrib,
    "derivative": "d E[N(t)] / dk",
    "memory_sample_interval": memory_sample_interval,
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
