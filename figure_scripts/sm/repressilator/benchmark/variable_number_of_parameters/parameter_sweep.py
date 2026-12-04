# Parameter maps and initialization for the repressilator dimension sweep.

import jax.numpy as jnp


PARAMETER_MAPS = {
    3: (0, 0, 0, 1, 1, 1, 2, 2, 2),
    4: (0, 1, 1, 2, 2, 2, 3, 3, 3),
    5: (0, 1, 2, 3, 3, 3, 4, 4, 4),
    6: (0, 1, 2, 3, 4, 4, 5, 5, 5),
    7: (0, 1, 2, 3, 4, 5, 6, 6, 6),
    8: (0, 1, 2, 3, 4, 5, 6, 7, 7),
    9: (0, 1, 2, 3, 4, 5, 6, 7, 8),
}


def make_ks_init(ks_reference, n_parameters):
    parameter_map = PARAMETER_MAPS[n_parameters]
    kp, Kd, n = ks_reference
    full_values = jnp.array([kp, kp, kp, Kd, Kd, Kd, n, n, n])
    ks_init = jnp.zeros((n_parameters,), dtype=full_values.dtype)
    return ks_init.at[jnp.asarray(parameter_map)].set(full_values), parameter_map
