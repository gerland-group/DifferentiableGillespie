"""Helpers for retaining detailed XProf GPU memory profiles."""

import json
from pathlib import Path
import tempfile

import jax
from xprof.convert import raw_to_tool_data


def profile_compiled_function(compiled_function, key, profile_path):
    """Profile one execution and save the complete converted XProf profile."""
    options = jax.profiler.ProfileOptions()
    options.host_tracer_level = 3

    with tempfile.TemporaryDirectory() as directory:
        with jax.profiler.trace(directory, profiler_options=options):
            result = compiled_function(key)
            jax.block_until_ready(result)
            del result

        paths = [
            str(path) for path in Path(directory).rglob("*.xplane.pb")
        ]
        paths += [
            str(path) for path in Path(directory).rglob("*.xplane.riegeli")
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

    # Keep the full converted profile: it contains peak-time active allocations,
    # their sizes/shapes where available, and the memory timeline snapshots.
    profile_path = Path(profile_path)
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    with profile_path.open("w") as handle:
        json.dump(profile, handle, indent=2)

    memory_ids = profile.get("memoryIds", [])
    if len(memory_ids) != 1:
        raise RuntimeError(
            f"Expected one profiled memory ID; found {memory_ids}. "
            f"Full profile saved to {profile_path}."
        )

    memory_id = memory_ids[0]
    allocator = profile["memoryProfilePerAllocator"][memory_id]
    summary = allocator["profileSummary"]
    peak_stats = summary["peakStats"]

    return {
        "memory_id": memory_id,
        "peak_bytes_in_use": int(peak_stats["peakBytesInUse"]),
        "heap_allocated_bytes": int(peak_stats.get("heapAllocatedBytes", 0)),
        "stack_reserved_bytes": int(peak_stats.get("stackReservedBytes", 0)),
        "free_memory_bytes": int(peak_stats.get("freeMemoryBytes", 0)),
        "fragmentation": float(peak_stats.get("fragmentation", 0.0)),
        "profile_path": str(profile_path),
    }
