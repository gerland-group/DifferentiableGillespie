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

        allocator = allocators[memory_id]
        peak_stats = allocator["profileSummary"]["peakStats"]
        peak_inuse = int(peak_stats["peakBytesInUse"])

        # Sum the requests and allocator-charged blocks active at the peak.
        # XProf may represent unmapped bytes as special allocations, so include
        # both snapshot-backed and special records.
        snapshots = allocator.get("memoryProfileSnapshots", [])
        special_allocations = allocator.get("specialAllocations", [])
        sum_requested = 0
        sum_allocated = 0
        for active in allocator.get("activeAllocations", []):
            snapshot_index = int(active.get("snapshotIndex", -1))
            if snapshot_index >= 0:
                metadata = snapshots[snapshot_index]["activityMetadata"]
            else:
                special_index = int(active.get("specialIndex", -1))
                if special_index < 0:
                    special_index = -special_index - 1
                metadata = special_allocations[special_index]

            occurrences = int(active.get("numOccurrences", 1))
            sum_requested += int(metadata.get("requestedBytes", 0)) * occurrences
            sum_allocated += int(metadata.get("allocationBytes", 0)) * occurrences

    return peak_inuse, sum_requested, sum_allocated


############################ benchmark one setting #############################
def perform_benchmark(
    func_notyetcompiled, dmse_ana, mode, N_warmups, N_runs_out, key,
    N_parameters=None):
    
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
        memory_peakinuse = np.empty(N_runs_out, dtype=np.int64)
        memory_sumrequested = np.empty(N_runs_out, dtype=np.int64)
        memory_sumallocated = np.empty(N_runs_out, dtype=np.int64)
        for i, repeat_key in enumerate(keys[N_warmups:]):
            (memory_peakinuse[i], memory_sumrequested[i],
             memory_sumallocated[i]) = measure_gpu_memory(
                func_compiled, repeat_key
            )

        record = {
            "memory_peakinuse": memory_peakinuse,
            "memory_sumrequested": memory_sumrequested,
            "memory_sumallocated": memory_sumallocated,
        }

    elif mode == 'timing':
        
        runtimes = np.empty(N_runs_out)
        dmse_avgs = []
        
        for i, repeat_key in enumerate(keys[N_warmups:]):
            start = time.perf_counter()
            result = func_compiled(repeat_key)
            jax.block_until_ready(result)
            runtimes[i] = time.perf_counter() - start

            # Transfer the batch mean to the CPU outside timing.
            dmse_avgs.append(np.array(result[1], copy=True))
            del result

        dmse_avgs = np.array(dmse_avgs)
        if N_parameters is None:
            N_parameters = np.asarray(dmse_ana).shape[-1]
        assert dmse_avgs.shape[-1] == N_parameters, (
            f"Gradient dimension {dmse_avgs.shape[-1]} does not match "
            f"parameter dimension {N_parameters}."
        )
        record = {
            "compilation_seconds": compilation_seconds,
            "runtimes": runtimes,
            "runtime_median": np.median(runtimes),
            "runtime_q10": np.quantile(runtimes, 0.1),
            "runtime_q90": np.quantile(runtimes, 0.9),
            "dmse_avgs": dmse_avgs,
        }
        if dmse_ana is not None:
            record["dmse_ana"] = dmse_ana
            record["mses_o"] = np.mean((dmse_avgs - dmse_ana)**2, axis=0)

    return record
