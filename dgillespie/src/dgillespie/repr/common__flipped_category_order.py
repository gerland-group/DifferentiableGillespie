#!/bin/env python3

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from functools import partial

order__default = jnp.array([0,1,2,3,4,5]) # default order
order = jnp.copy(order__default)

def configure(**kwargs):
    global order
    order = kwargs.get("order", order)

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


@jax.jit
def compute_rates(ks, N, params_common):
    N = soft_relu(N) # ensure non-negative molecule counts
    kp, Kd, n = ks
    V = params_common
    kd = 1 # degradation time is fundamental time unit
    rs = jnp.array(
        [V * kp * 1/(1 + (N[2]/(Kd*V))**n), \
         kd * N[0], \
         V * kp * 1/(1 + (N[0]/(Kd*V))**n), \
        kd * N[1], \
         V * kp * 1/(1 + (N[1]/(Kd*V))**n), \
         kd * N[2]]
    )[order]
    rtot = jnp.sum(rs)
    return rs, rtot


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
