#!/bin/env python3

from functools import partial
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from dgillespie.repr.common import compute_rates, compute_grad_rates_k, compute_grad_rates_N

@jax.jit
def single_step(ks, N, params_common, key):
    # compute rates
    rs, rtot = compute_rates(ks, N, params_common)
    # sample time
    key, subkey = jax.random.split(key)
    dt = - 1/rtot * jnp.log(jax.random.uniform(subkey))
    # sample reaction
    key, subkey = jax.random.split(key)
    index = jnp.argmax(jax.random.uniform(subkey) < jnp.cumsum(rs/rtot))
    events = jnp.zeros(len(rs)).at[index].set(1)
    # update copy numbers
    stochiometric_matrix = jnp.array([[1,-1,0,0,0,0], \
                                      [0,0,1,-1,0,0], \
                                      [0,0,0,0,1,-1]])
    dN = jnp.dot(stochiometric_matrix, events)
    return dt, dN


@jax.jit
def multiple_steps__times(
    ks, ts_eval, N_init, params_common, key
):
    n_eval = ts_eval.shape[0]
    n_species = N_init.shape[0]
    n_params = len(ks)
    t_eval_max = ts_eval[-1]

    def cond_func(state):
        i, t, N, ts, Ns, crossed, key = state
        return t < t_eval_max

    def body_func(state):
        i, t_old, N_old, ts, Ns, crossed, key = state

        key, subkey = jax.random.split(key)
        dt, dN = single_step(ks, N_old, params_common, subkey)

        t_new = t_old + dt
        N_new = N_old + dN

        # check whether the new output must be written to the array
        just_crossed = (~crossed) & (t_new > ts_eval)
        ts = jnp.where(just_crossed, t_old, ts)
        Ns = jnp.where(just_crossed.reshape((n_eval, 1)), N_old, Ns)
        crossed = crossed | (t_new > ts_eval)

        return (i+1, t_new, N_new, ts, Ns, crossed, key)

    # arrays for the outputs
    ts = jnp.full((n_eval,), jnp.nan)
    Ns = jnp.full((n_eval, n_species), jnp.nan)
    crossed = jnp.zeros((n_eval,), dtype=bool)

    # run simulation
    key, subkey = jax.random.split(key)
    init_state = (0, jnp.array(0.0), N_init, 
                  ts, Ns, crossed, subkey)
    _, _, _, ts, Ns, _, _ = jax.lax.while_loop(
        cond_func, body_func, init_state
    )

    return ts, Ns


@partial(jax.jit, static_argnames=["N_runs"])
def compute_Nfinal_and_dNfinal__times(
    ks, dks, ts_eval, N_init, N_runs, params_common, key
): 
    # evaluate trajectory at true parameter set
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)
    _, Nss_eval = jax.vmap(
        multiple_steps__times,
        in_axes=(None, None, None, None, 0)
    )(
        ks, ts_eval, N_init, params_common, subkeys
    )
    Ns_avg = jnp.mean(Nss_eval, axis=0)
    Ns_std = jnp.std(Nss_eval, axis=0)

    # evaluate trajectory at shifted parameter sets
    dNs_avg = []
    dNs_std = []
    for i_param in range(len(ks)):
        dks_loc = jnp.zeros(len(ks)).at[i_param].set(dks[i_param])
        
        key, subkey = jax.random.split(key)
        subkeys = jax.random.split(subkey, N_runs)
        _, Nss_eval_0 = jax.vmap(
            multiple_steps__times,
            in_axes=(None, None, None, None, 0)
        )(
            ks-dks_loc, ts_eval, N_init, params_common, subkeys
        )

        key, subkey = jax.random.split(key)
        subkeys = jax.random.split(subkey, N_runs)
        _, Nss_eval_1 = jax.vmap(
            multiple_steps__times,
            in_axes=(None, None, None, None, 0)
        )(
            ks+dks_loc, ts_eval, N_init, params_common, subkeys
        )

        Ns_avg_0 = jnp.mean(Nss_eval_0, axis=0)
        Ns_avg_1 = jnp.mean(Nss_eval_1, axis=0)
        Ns_std_0 = jnp.std(Nss_eval_0, axis=0)
        Ns_std_1 = jnp.std(Nss_eval_1, axis=0)

        dNs_avg_loc = (Ns_avg_1 - Ns_avg_0) / (2 * dks[i_param])
        dNs_std_loc = jnp.sqrt( (Ns_std_0**2 + Ns_std_1**2) / (4 * dks[i_param]**2) )

        dNs_avg.append(dNs_avg_loc)
        dNs_std.append(dNs_std_loc)
    
    dNs_avg = jnp.transpose(jnp.array(dNs_avg), (1,2,0))
    dNs_std = jnp.transpose(jnp.array(dNs_std), (1,2,0))

    return Ns_avg, Ns_std, dNs_avg, dNs_std


@partial(jax.jit, static_argnames=['N_runs'])
def compute_mse_and_grad(
    ks, dks, ts_eval, N_init, Ns_eval_ref_avg, N_runs, params_common, key
):
    key, subkey = jax.random.split(key)
    Ns_avg, _, dNs_avg, _ = compute_Nfinal_and_dNfinal__times(
        ks, dks, ts_eval, N_init, N_runs, params_common, subkey
    )
    n_eval = len(ts_eval)
    n_species = len(N_init)
    mse = jnp.mean( (jnp.log(Ns_avg) - jnp.log(Ns_eval_ref_avg))**2)
    dmse = jnp.einsum(
        'si,sik->k', \
        2* (jnp.log(Ns_avg) - jnp.log(Ns_eval_ref_avg)) / Ns_avg,
        dNs_avg
    )/(n_eval * n_species)
    return mse, dmse
