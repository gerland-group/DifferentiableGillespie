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
N_runs_ins = [100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000]
N_warmups = 0
N_runs_out = 1
output_dir = Path(f"./data_FD")


################################# FD parameters #################################
seed = 0
dks = ks_init * 1e-2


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


# loop through all the options under investigation
for N_runs_in in tqdm.tqdm(N_runs_ins):
    key, subkey = jax.random.split(key)

    # define the function that is supposed to be benchmarked
    func_notyetcompiled = jax.jit(
        lambda key: dgllr.fd.compute_mse_and_grad(
            ks_init,
            dks,
            ts_eval,
            N_init,
            Ns_eval_ref_avg,
            N_runs_in,
            params_common,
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
    record.update(N_runs_in=N_runs_in)
    results.append(record)

    peaks = record["memory_peaks"] / 2**20
    tqdm.tqdm.write(
        f"n={N_runs_in}: "
        f"peak={np.mean(peaks):.2f} MiB"
    )

    # save data
    np.savez_compressed(
        output_dir / f"{mode}_n_{N_runs_in}.npz",
        ts_eval=np.asarray(ts_eval),
        **record,
    )


metadata = {
    "mode": mode,
    "jax_version": jax.__version__,
    "devices": [str(device) for device in jax.devices()],
    "N_runs_ins": N_runs_ins,
    "N_runs_out": N_runs_out,
    "N_warmups": N_warmups,
    "seed": seed,
    "dks": np.asarray(dks).tolist(),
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
memories = [results[i]["memory_peaks"] for i in range(len(results))]
fig = plt.figure(figsize=(4.5, 3.0), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(N_runs_ins, memories)
plt.show()
