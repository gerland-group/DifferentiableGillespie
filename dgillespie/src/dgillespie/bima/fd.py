#!/bin/env python3

from functools import partial
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp

import dgillespie.bima.common as common


@jax.jit
def single_step(k, N, params_common, key):
    # compute rates
    rs, rtot = common.compute_rates(k, N, params_common)
    # compute gradients of the rates
    drs, drtot = common.compute_grad_rates_k(k, N, params_common)
    # sample time
    key, subkey = jax.random.split(key)
    dt = - 1/rtot * jnp.log(jax.random.uniform(subkey))
    # sample reaction
    key, subkey = jax.random.split(key)
    index = jnp.argmax(jax.random.uniform(subkey) < jnp.cumsum(rs/rtot))
    events = jnp.zeros(len(rs)).at[index].set(1)
    # update copy numbers
    dN = events[0] - events[1]
    return dt, dN


def sample_initial_molecule_number(
    k, params_common, key
):
    # compute the steady state distribution
    W, dW = common.construct_Wmatrix(k, params_common)
    ps = common.compute_molecule_number_distribution_steady_state_exact(
        k, W, dW
    )
    # sample the initial molecule number
    key, subkey = jax.random.split(key)
    xi = jax.random.uniform(subkey)
    index = jnp.argmax(xi < jnp.cumsum(ps))
    return index


@partial(jax.jit, static_argnames=["params_common"])
def multiple_steps__times(
    k, ts_eval, N_init, params_common, key
):
    n_eval = ts_eval.shape[0]

    # arrays to store the simulation output at evaluation times
    ts_eval_out = jnp.full((n_eval,), jnp.nan)
    Ns_eval_out = jnp.full((n_eval,), jnp.nan)
    crossed = jnp.zeros((n_eval,), dtype=bool)

    # initial state
    key, subkey = jax.random.split(key)
    i0 = jnp.asarray(0)
    t0 = jnp.asarray(0.0)
    N0 = jnp.asarray(N_init)
    state0 = (i0, t0, N0, \
              ts_eval_out, Ns_eval_out, \
              crossed, subkey
    )

    def cond_func(state):
        all_done = jnp.all(state[5])
        return (~all_done)

    def body_func(state):
        i_step, t, N, \
        ts_eval_out, Ns_eval_out, \
        crossed, key = state

        # previous state
        t_in = t
        N_in = N
        key, subkey = jax.random.split(key)
        dt, dN = single_step(k, N_in, params_common, subkey)

        # update state
        t_out = t_in + dt
        N_out = N_in + dN
        
        # write time and copy number to state vector (if evaluation time crossed)
        just_crossed = (~crossed) & (t_out > ts_eval)
        ts_eval_out = jnp.where(just_crossed, t_in, ts_eval_out)
        Ns_eval_out = jnp.where(just_crossed, N_in, Ns_eval_out)
        crossed = crossed | (t_out > ts_eval)

        return i_step+1, t_out, N_out, \
               ts_eval_out, Ns_eval_out, \
               crossed, key

    _, _, _, ts_eval_out, Ns_eval_out, _, _ = \
        jax.lax.while_loop(cond_func, body_func, state0)
    
    return ts_eval_out, Ns_eval_out


@partial(jax.jit, static_argnames=["params_common"])
def multiple_steps__times__sample_Ninit(
    k, ts_eval, params_common, key
):
    n_eval = ts_eval.shape[0]

    # arrays to store the simulation output at evaluation times
    ts_eval_out = jnp.full((n_eval,), jnp.nan)
    Ns_eval_out = jnp.full((n_eval,), jnp.nan)
    Ns_steps = jnp.full((n_eval,), jnp.nan)
    crossed = jnp.zeros((n_eval,), dtype=bool)

    # initial state
    i0 = jnp.asarray(0)
    t0 = jnp.asarray(0.0)
    N0 = jnp.asarray(0.0)
    
    def cond_func(state):
        all_done = jnp.all(state[6])
        return (~all_done)


    def body_func(state):
        i_step, t, N, \
        ts_eval_out, Ns_eval_out, \
        Ns_steps, crossed, key = state

        # previous state
        t_in = t
        N_in = N
        
        key, subkey = jax.random.split(key)
        dt, dN = single_step(k, N_in, params_common, subkey)

        # update state
        t_out = t_in + dt
        N_out = N_in + dN
        
        # write state update to output vectors if just crossed t_eval
        just_crossed = (~crossed) & (t_out > ts_eval)
        ts_eval_out = jnp.where(just_crossed, t_in, ts_eval_out)
        Ns_eval_out = jnp.where(just_crossed, N_in, Ns_eval_out)
        Ns_steps = jnp.where(
            just_crossed, i_step, Ns_steps
        )
        crossed = crossed | (t_out > ts_eval)

        return i_step+1, t_out, N_out, \
               ts_eval_out, Ns_eval_out, \
               Ns_steps, crossed, key

    # sample the initial copy numbers
    key, subkey = jax.random.split(key)
    N_init = sample_initial_molecule_number(k, params_common, subkey)

    # run the simulation
    key, subkey = jax.random.split(key)
    N0 = jnp.array(N_init, dtype=float)
    state0 = (i0, t0, N0, \
              ts_eval_out, Ns_eval_out, \
              Ns_steps, crossed, subkey
    )
    _, _, _, ts_eval_out, Ns_eval_out, Ns_steps, _, _ = \
        jax.lax.while_loop(cond_func, body_func, state0)
    
    return  ts_eval_out, Ns_eval_out


def compute_Nfinal_and_dNfinal__times__sample_Ninit(
    k, dk, ts_eval, N_runs, params_common, key
):

    # run simulations (at k - dk)
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)

    tss_0, Nss_0 = jax.vmap(
        multiple_steps__times__sample_Ninit,
        in_axes=(None, None, None, 0)
    )(
        k-dk, ts_eval, params_common, subkeys
    )
    Ns_avg_0 = jnp.mean(Nss_0, axis=0)
    Ns_std_0 = jnp.std(Nss_0, axis=0)

    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)
    
    tss_1, Nss_1 = jax.vmap(
        multiple_steps__times__sample_Ninit,
        in_axes=(None, None, None, 0)
    )(
        k+dk, ts_eval, params_common, subkeys
    )
    Ns_avg_1 = jnp.mean(Nss_1, axis=0)
    Ns_std_1 = jnp.std(Nss_1, axis=0)

    dNs_avg = (Ns_avg_1 - Ns_avg_0) / (2 * dk)
    # Gaussian error propagation assuming independence
    dNs_std = jnp.sqrt( (Ns_std_1**2 + Ns_std_0**2) / (4 * dk**2) )

    return Ns_avg_0, Ns_std_0, dNs_avg, dNs_std