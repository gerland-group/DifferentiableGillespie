#!/bin/env python3

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from functools import partial

parameter_map__default = jnp.array(
    [0,0,0,1,1,1,2,2,2], dtype=jnp.int32
)
parameter_map = parameter_map__default
_parameter_map_static = tuple(int(index) for index in parameter_map__default)

def configure(**kwargs):
    global parameter_map, _parameter_map_static
    parameter_map = jnp.asarray(
        kwargs.get("parameter_map", parameter_map),
        dtype=jnp.int32
    )
    if parameter_map.shape != (9,):
        raise ValueError(
            f"parameter_map must have 9 entries; got shape {parameter_map.shape}."
        )
    _parameter_map_static = tuple(int(index) for index in parameter_map)


@partial(jax.jit, static_argnames=['axis'])
def leave_out_mean(values, value_avg, axis=0):
    return (values.shape[axis] * value_avg - values) / (values.shape[axis] - 1)


@jax.custom_jvp
def soft_relu(x, scale=1e-15):
    return jnp.where(x >= 0, \
                     x + scale*jnp.log1p(jnp.exp(-x/scale)) + scale, \
                     scale*jnp.log1p(jnp.exp(x/scale)) + scale)


@soft_relu.defjvp
def soft_relu_jvp(primals, tangents):
    x, scale = primals
    x_dot, _ = tangents
    # compute gradient of soft_relu manually for better numerical stability
    grad = jnp.where(x >= 0,
                     1/(1+jnp.exp(-x/scale)),
                     jnp.exp(x/scale)/(1+jnp.exp(x/scale)))
    return soft_relu(x, scale), grad * x_dot


@partial(jax.jit, static_argnames=["parameter_map"])
def _compute_rates(ks, N, params_common, parameter_map):
    N = soft_relu(N) # ensure non-negative molecule counts
    if max(parameter_map) >= ks.shape[0]:
        raise ValueError(
            f"parameter_map requires at least {max(parameter_map) + 1} free "
            f"parameters, but ks has length {ks.shape[0]}."
        )
    ks_full = ks[jnp.asarray(parameter_map)]
    kp1, kp2, kp3, Kd1, Kd2, Kd3, n1, n2, n3 = ks_full
    V = params_common
    kd = 1 # degradation time is fundamental time unit
    rs = jnp.array(
        [V * kp1 * 1/(1 + (N[2]/(Kd1*V))**n1), \
         kd * N[0], \
         V * kp2 * 1/(1 + (N[0]/(Kd2*V))**n2), \
         kd * N[1], \
         V * kp3 * 1/(1 + (N[1]/(Kd3*V))**n3), \
         kd * N[2]]
    )
    rtot = jnp.sum(rs)
    return rs, rtot


def compute_rates(ks, N, params_common):
    return _compute_rates(ks, N, params_common, _parameter_map_static)


def compute_grad_rates_k(ks, N, params_common):
    drsall = \
        jax.jacfwd(
            lambda ks: (lambda rs, rtot: jnp.array([*rs, rtot]))
            (*compute_rates(ks, N, params_common))
        )(ks)
    drs, drtot = drsall[0:-1], drsall[-1]
    return drs, drtot


def compute_grad_rates_N(ks, N, params_common):
    drsall = \
        jax.jacfwd(
            lambda N: (lambda rs, rtot: jnp.array([*rs, rtot]))
            (*compute_rates(ks, N, params_common))
        )(N)
    drs, drtot = drsall[0:-1], drsall[-1]
    return drs, drtot
