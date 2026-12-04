#!/usr/bin/env python3

import os
import threading
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

import dgillespie.bima as dgllb

import json
from pathlib import Path
import tempfile

import jax.profiler
from xprof.convert import raw_to_tool_data

memory_sample_interval = 0.001

############################# analytical reference #############################
def evaluate_analytical_gradient(k, params_common):
    Ntot = params_common[0]
    W, dW = dgllb.common.construct_Wmatrix(k, params_common)
    dN_ana = jax.jacfwd(
        lambda k, W, dW: jnp.sum(\
            jnp.arange(0, Ntot+1, 1) \
            * dgllb.common.compute_molecule_number_distribution_steady_state_exact(k, W, dW)
        ), argnums=0
    )(k, W, dW)
    return dN_ana


############################ memory measurement ################################
def measure_gpu_memory(compiled_function, key, memory_id=None):
    options = jax.profiler.ProfileOptions()
    options.host_tracer_level = 3

    with tempfile.TemporaryDirectory() as directory:
        with jax.profiler.trace(
            directory, profiler_options=options
        ):
            result = compiled_function(key)
            jax.block_until_ready(result)

        del result

        paths = [
            str(path)
            for path in Path(directory).rglob("*.xplane.pb")
        ]
        paths += [
            str(path)
            for path in Path(directory).rglob("*.xplane.riegeli")
        ]

        if len(paths) != 1:
            raise RuntimeError(
                f"Expected one host profile; found {len(paths)}."
            )

        raw, _ = raw_to_tool_data.xspace_to_tool_data(
            paths, "memory_profile", {"use_saved_result": False}
        )

        if not raw:
            raise RuntimeError("XProf memory-profile conversion failed.")

        profile = json.loads(raw)
        allocators = profile.get("memoryProfilePerAllocator", {})
        ids = profile.get("memoryIds", [])

        if not ids:
            raise RuntimeError(
                "No allocation events were captured by this JAX backend."
            )

        if memory_id is None:
            if len(ids) != 1:
                raise ValueError(
                    f"Specify the GPU memory_id from these IDs: {ids}"
                )
            memory_id = ids[0]

        summary = allocators[memory_id]["profileSummary"]
        peak = int(summary["peakStats"]["peakBytesInUse"])

    return peak


############################ benchmark one setting #############################
def perform_benchmark(
    func_notyetcompiled, dNs_ana, mode, N_warmups, N_runs_out, key):
    
    # prepare the random keys
    keys = list(jax.random.split(key, N_warmups + N_runs_out))
    jax.block_until_ready(keys)

    # compile the function
    start = time.perf_counter()
    func_compiled = func_notyetcompiled.lower(keys[0]).compile()
    compilation_seconds = time.perf_counter() - start

    # execute a couple of "warm-up" runs
    # initial runs might be a bit slower due to jax/cuda setup steps in the backend
    for warmup_key in keys[:N_warmups]:
        result = func_compiled(warmup_key)
        jax.block_until_ready(result)
        del result

    if mode == 'memory':
        memory_peaks = np.empty(N_runs_out, dtype=np.int64)
        for i, repeat_key in enumerate(keys[N_warmups:]):
            memory_peaks[i] = measure_gpu_memory(
                func_compiled, repeat_key
            )

        record = {"memory_peaks": memory_peaks}  

    elif mode == 'timing':
        
        runtimes = np.empty(N_runs_out)
        dNs_avgs = []
        dNs_stds = []

        for i, repeat_key in enumerate(keys[N_warmups:]):
            start = time.perf_counter()
            result = func_compiled(repeat_key)
            jax.block_until_ready(result)
            runtimes[i] = time.perf_counter() - start

            # Transfer the batch mean to the CPU outside timing.
            dNs_avgs.append(np.array(result[2], copy=True))
            dNs_stds.append(np.array(result[3], copy=True))
            del result

        dNs_avgs = np.array(dNs_avgs)
        dNs_stds = np.array(dNs_stds)
        dNs_avg_avg = np.mean(dNs_avgs, axis=0)
        dNs_avg_std = np.std(dNs_avgs, axis=0)
        dNs_var_avg = np.mean(dNs_stds**2, axis=0)
        mses_o = jnp.mean((dNs_avgs - dNs_ana)**2, axis=0)
        mses_o_v2 = dNs_avg_std**2 + (dNs_avg_avg - dNs_ana)**2
        assert jnp.isclose(mses_o, mses_o_v2)
        mses_i = jnp.mean((dNs_avgs - dNs_ana)**2 + dNs_stds**2, axis=0)
        mses_i_v2 = mses_o + dNs_var_avg
        assert jnp.isclose(mses_i, mses_i_v2)
        
        record = {
            "compilation_seconds": compilation_seconds,
            "runtimes": runtimes,
            "runtime_median": np.median(runtimes),
            "runtime_q10": np.quantile(runtimes, 0.1),
            "runtime_q90": np.quantile(runtimes, 0.9),
            "dNs_ana": dNs_ana,
            "dNs_avgs": dNs_avgs,
            "dNs_stds": dNs_stds,
            "dNs_avg_avg": dNs_avg_avg,
            "dNs_avg_std": dNs_avg_std,
            "dNs_var_avg": dNs_var_avg,
            "mses_o": mses_o,
            "mses_i": mses_i
        }

    return record