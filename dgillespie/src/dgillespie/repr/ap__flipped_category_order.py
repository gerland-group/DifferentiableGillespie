#!/bin/env python3

from functools import partial
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import dgillespie.repr.common__flipped_category_order as common

order__default = jnp.array([0,1,2,3,4,5]) # default order
order = jnp.copy(order__default)
stochiometric_matrix__default = jnp.array([[1,-1,0, 0,0, 0], \
                                           [0, 0,1,-1,0, 0], \
                                           [0, 0,0, 0,1,-1]])
stochiometric_matrix = jnp.copy(stochiometric_matrix__default)

def configure(**kwargs):
    global order, stochiometric_matrix

    # set order in this script
    order = kwargs.get("order", order)
    stochiometric_matrix = stochiometric_matrix__default.T[order].T
    
    # propagate the order to the downstream common file
    common.configure(order = order)

@jax.jit
def compute_weights(ks, index, ps, dps_cumsum):
    # empty array to store the weights
    wss = jnp.zeros((2,len(ks)))
    # downward jump
    ws_down = jnp.where(
        index == 0,
        jnp.zeros(len(ks)),
        1/ps[index] * dps_cumsum[index-1] \
        * jnp.where(dps_cumsum[index-1] > 0, 1, 0)
    )
    # upward jump
    ws_up = jnp.where(
        index == len(ps)-1,
        jnp.zeros(len(ks)),
        -1/ps[index] * dps_cumsum[index] \
        * jnp.where(dps_cumsum[index] < 0, 1, 0)
    )
    wss = wss.at[0].set(ws_down)
    wss = wss.at[1].set(ws_up)
    return wss


@jax.jit
def sample_new_primal_path(
    rs_primal, rtot_primal, key
):
    ## sample primal time
    key, subkey = jax.random.split(key)
    xi_tau_primal = jax.random.uniform(subkey)
    dt_primal = -1/rtot_primal * jnp.log(xi_tau_primal)
    ## sample primal reaction
    ps_primal = rs_primal / rtot_primal
    key, subkey = jax.random.split(key)
    xi_react_primal = jax.random.uniform(subkey)
    index_primal = jnp.argmax(xi_react_primal < jnp.cumsum(ps_primal))
    events_primal = jnp.zeros(len(rs_primal)).at[index_primal].set(1)
    return dt_primal, index_primal, events_primal, xi_react_primal, xi_tau_primal


@jax.jit
def sample_new_alternative_path(
    ks, index_primal, ps_primal, dps_primal, key
):
    ## compute weights
    dps_cumsum_primal = jnp.cumsum(dps_primal, axis=0)
    wss = compute_weights(ks, index_primal, ps_primal, dps_cumsum_primal)
    ws = jnp.sum(wss, axis=0)
    ## sample one of the alternative jumps
    key, subkey = jax.random.split(key)
    xis_react_alt = jax.random.uniform(subkey, len(ks))
    jump = jnp.argmax(xis_react_alt < jnp.cumsum(wss / ws, axis=0), axis=0)
    indices_alt = index_primal + (2*jump-1)
    events_alt = jax.nn.one_hot(indices_alt, len(ps_primal))
    return indices_alt, events_alt, ws


@jax.jit
def propagate_existing_alternative_path(
    rs_alt_old, rtot_alt_old, xi_tau_primal, xi_react_primal
):
    ## update inter-event time
    dt_alt_old = -1/rtot_alt_old * jnp.log(xi_tau_primal)
    ## compute probabilities
    ps_alt_old = rs_alt_old / rtot_alt_old
    ## update reaction index
    index_alt_old = jnp.argmax(xi_react_primal < jnp.cumsum(ps_alt_old))
    ## create events array
    events_alt_old = jnp.zeros(len(rs_alt_old)).at[index_alt_old].set(1)
    return dt_alt_old, index_alt_old, events_alt_old


@jax.jit
def single_step(
    ks, t_primal_in, ts_alt_in, \
    N_primal_in, Ns_alt_in, \
    ws_in, params_common, key
):
    # 1. the primal path
    ## compute rates
    rs_primal, rtot_primal = common.compute_rates(ks, N_primal_in, params_common)
    ## sample the path
    key, subkey = jax.random.split(key)
    dt_primal, index_primal, events_primal, xi_react_primal, xi_tau_primal = \
        sample_new_primal_path(rs_primal, rtot_primal, subkey)
    ## update the primal path
    dN_primal = jnp.dot(stochiometric_matrix, events_primal)
    N_primal_out = N_primal_in + dN_primal
    t_primal_out = t_primal_in + dt_primal

    # 2a. propose a new alternative path
    ## compute gradients of rates
    drs_primal, drtot_primal = common.compute_grad_rates_k(ks, N_primal_in, params_common)
    ## compute gradient of the probabilities
    ps_primal = rs_primal / rtot_primal
    dps_primal = drs_primal/rtot_primal - jnp.einsum('r,k->rk', rs_primal/rtot_primal**2, drtot_primal)
    ## sample new alternative path
    key, subkey = jax.random.split(key)
    indices_alt_new, events_alt_new, ws_new = \
        sample_new_alternative_path(ks, index_primal, ps_primal, dps_primal, key)
    dNs_alt_new = jnp.einsum('mr,kr->km', stochiometric_matrix, events_alt_new)
    key, subkey = jax.random.split(key)
    dts_alt_new = -1/rtot_primal * jnp.log(jax.random.uniform(subkey, shape=(len(ks))))

    # 2b. propagate the old alternative path
    ws_old = ws_in
    ## compute rates
    rss_alt_old, rstot_alt_old = jax.vmap(
        common.compute_rates,
        in_axes=(None, 0, None)
    )(ks, Ns_alt_in, params_common)
    ## update old alternative path accordingly
    dts_alt_old, indices_alt_old, events_alt_old = jax.vmap(
        propagate_existing_alternative_path, 
        in_axes=(0, 0, None, None)
    )(
        rss_alt_old, rstot_alt_old, xi_tau_primal, xi_react_primal   
    )
    dNs_alt_old = jnp.einsum('mr,kr->km', stochiometric_matrix, events_alt_old)
    
    # 3. sample one of the alternative paths: old or new
    ws_out = ws_old + ws_new
    key, subkey = jax.random.split(key)
    xi_prune = jax.random.uniform(subkey)

    Ns_alt_out = jnp.where(
        (ws_out == 0)[:,None], \
        jnp.tile(N_primal_out, (len(ks),1)), \
        jnp.where(
            (xi_prune < (ws_new / ws_out))[:,None], \
            N_primal_in + dNs_alt_new, \
            Ns_alt_in + dNs_alt_old
        )
    )
    ts_alt_out = jnp.where(
        ws_out == 0, \
        jnp.tile(t_primal_out, (len(ks),)), \
        jnp.where(
            (xi_prune < (ws_new / ws_out)), \
            t_primal_in + dts_alt_new,
            ts_alt_in + dts_alt_old
        )
    )
    return t_primal_out, ts_alt_out, N_primal_out, Ns_alt_out, \
           ws_out, rtot_primal, drtot_primal


@jax.jit
def multiple_steps__nsteps_given_steps(
    ks, Ns_steps, N_init, params_common, key
):
    Ns_steps = jnp.asarray(Ns_steps)
    n_eval = Ns_steps.shape[0]
    n_species = N_init.shape[0]
    n_params = ks.shape[0]
    max_step = jnp.max(Ns_steps)

    # arrays to store the outputs
    ts_primal_eval = jnp.full((n_eval,), jnp.nan)
    Ns_primal_eval = jnp.full((n_eval, n_species), jnp.nan)
    ts_alt_eval = jnp.full((n_eval, n_params), jnp.nan)
    Ns_alt_eval = jnp.full((n_eval, n_params, n_species), jnp.nan)
    weights = jnp.full((n_eval, n_params), jnp.nan)
    dweights = jnp.full((n_eval, n_params), jnp.nan)

    # initial state
    t_primal0 = jnp.asarray(0.0)
    t_alt0 = jnp.zeros((n_params,))
    N_primal0 = N_init
    N_alt0 = jnp.tile(N_init, (n_params, 1))
    weight0 = jnp.zeros((n_params,))
    dweight0 = jnp.zeros((n_params,))
    step0 = jnp.asarray(0)

    # save the initial state if step 0 is requested
    save_initial = Ns_steps == 0
    save_initial_alt = save_initial[:, None]
    ts_primal_eval = jnp.where(save_initial, t_primal0, ts_primal_eval)
    Ns_primal_eval = jnp.where(save_initial[:, None], N_primal0[None, :], Ns_primal_eval)
    ts_alt_eval = jnp.where(save_initial_alt, t_alt0[None, :], ts_alt_eval)
    Ns_alt_eval = jnp.where(save_initial_alt[:, :, None], N_alt0[None, :, :], Ns_alt_eval)
    weights = jnp.where(save_initial_alt, weight0[None, :], weights)
    dweights = jnp.where(save_initial_alt, dweight0[None, :], dweights)

    state0 = (
        t_primal0, t_alt0, N_primal0, N_alt0, weight0,
        ts_primal_eval, Ns_primal_eval, ts_alt_eval, Ns_alt_eval, weights, dweights,
        step0, key
    )

    def cond_func(state):
        _, _, _, _, _, _, _, _, _, _, _, step, _ = state
        return step < max_step

    def body_func(state):
        t_primal, t_alt, N_primal, N_alt, weight, \
        ts_primal_eval, Ns_primal_eval, ts_alt_eval, Ns_alt_eval, weights, dweights, \
        step, key = state

        key, subkey = jax.random.split(key)

        (t_primal_out, t_alt_out, N_primal_out, N_alt_out,
         weight_out, rtot_primal, drtot_primal) = single_step(
            ks, t_primal, t_alt, N_primal, N_alt,
            weight, params_common, subkey
        )

        step_out = step + 1
        dweight_out = weight_out - weight
        save_primal = step_out == Ns_steps
        save_alt = save_primal[:, None]

        ts_primal_eval = jnp.where(save_primal, t_primal_out, ts_primal_eval)
        Ns_primal_eval = jnp.where(save_primal[:, None], N_primal_out[None, :], Ns_primal_eval)
        ts_alt_eval = jnp.where(save_alt, t_alt_out[None, :], ts_alt_eval)
        Ns_alt_eval = jnp.where(save_alt[:, :, None], N_alt_out[None, :, :], Ns_alt_eval)
        weights = jnp.where(save_alt, weight_out[None, :], weights)
        dweights = jnp.where(save_alt, dweight_out[None, :], dweights)

        return (
            t_primal_out, t_alt_out, N_primal_out, N_alt_out, weight_out,
            ts_primal_eval, Ns_primal_eval, ts_alt_eval, Ns_alt_eval, weights, dweights,
            step_out, key
        )

    final_state = jax.lax.while_loop(cond_func, body_func, state0)

    (t_primal, t_alt, N_primal, N_alt, weight,
     ts_primal_eval, Ns_primal_eval, ts_alt_eval, Ns_alt_eval, weights, dweights,
     step, key) = final_state

    return ts_primal_eval, ts_alt_eval, Ns_primal_eval, Ns_alt_eval, weights, dweights


@jax.jit
def multiple_steps__times(
    ks, ts_eval, N_init, params_common, key
):
    n_eval = ts_eval.shape[0]
    n_species = len(N_init)
    n_params = len(ks)
    t_eval_max = ts_eval[-1]

    # arrays to store the outputs
    ts_primal_eval = jnp.full((n_eval,), jnp.nan)
    Ns_primal_eval = jnp.full((n_eval, n_species), jnp.nan)

    ts_alt_eval = jnp.full((n_eval, n_params), jnp.nan)
    Ns_alt_eval = jnp.full((n_eval, n_params, n_species), jnp.nan)

    weights = jnp.full((n_eval, n_params), jnp.nan)
    
    time_scores = jnp.full((n_eval, n_params), jnp.nan)

    crossed_primal = jnp.zeros((n_eval,), dtype=bool)
    crossed_alt    = jnp.zeros((n_eval, n_params), dtype=bool)

    # initial state
    t_primal0 = jnp.asarray(0.0)
    t_alt0 = jnp.zeros((n_params,))
    N_primal0 = N_init
    N_alt0 = jnp.tile(N_init, (n_params, 1))
    weight0 = jnp.zeros((n_params,))
    sign0 = jnp.ones((n_params,))
    time_score_cum0 = jnp.zeros((n_params,))

    state0 = (
        t_primal0, t_alt0, N_primal0, N_alt0,
        weight0, sign0, time_score_cum0,
        ts_primal_eval, Ns_primal_eval, ts_alt_eval, Ns_alt_eval,
        weights, signs, time_scores,
        crossed_primal, crossed_alt, key
    )

    def cond_func(state):
        (t_primal, t_alt, _, _,
         _, _, _,
         _, _, _, _,
         _, _, _,
         _, _, _
         ) = state

        # stop once t_primal has reached the final time
        return (t_primal < t_eval_max) | jnp.any((t_alt < t_eval_max))


    def body_func(state):
        (t_primal, t_alt, N_primal, N_alt,
         weight, sign, time_score_cum,
         ts_primal_eval, Ns_primal_eval, ts_alt_eval, Ns_alt_eval,
         weights, signs, time_scores,
         crossed_primal, crossed_alt, key) = state

        t_primal_in = t_primal
        t_alt_in = t_alt
        N_primal_in = N_primal
        N_alt_in = N_alt
        weight_in = weight
        sign_in = sign
        time_score_cum_in = time_score_cum

        key, subkey = jax.random.split(key)

        (t_primal_out, t_alt_out,
         N_primal_out, N_alt_out,
         weight_out, sign_out,
         rtot_primal, drtot_primal) = single_step(
            ks,
            t_primal_in, t_alt_in, N_primal_in, N_alt_in,
            weight_in, sign_in, params_common, subkey
        )

        # update running time-score cumulant using the primal step
        dt_primal = t_primal_out - t_primal_in
        time_score_cum_out = time_score_cum_in + (1.0/rtot_primal - dt_primal) * drtot_primal

        # identify whether the primal output needs to be stored in array
        just_crossed_p = (~crossed_primal) & (t_primal_out > ts_eval)
        ts_primal_eval = jnp.where(just_crossed_p, t_primal_in, ts_primal_eval)
        Ns_primal_eval = jnp.where(just_crossed_p[:,None], N_primal_in, Ns_primal_eval)

        # save current accumulated time-score to array if required
        time_scores = jnp.where(just_crossed_p[:, None], time_score_cum_in, time_scores)

        crossed_primal = crossed_primal | (t_primal_out > ts_eval)

        # identify whether the alternative output needs to be stored in array
        alt_gt = t_alt_out[None, :] > ts_eval[:, None] # shape: (n_eval, n_params)
        just_crossed_a = (~crossed_alt) & alt_gt

        # save alternative output to array if reqruied
        ts_alt_eval = jnp.where(just_crossed_a, t_alt_in[None, :], ts_alt_eval)
        Ns_alt_eval = jnp.where(just_crossed_a[:, :, None], N_alt_in[None, :, :], Ns_alt_eval)

        # save weight of the alternative path to the output
        weights = jnp.where(just_crossed_a, weight_in[None, :], weights)
        signs = jnp.where(just_crossed_a, sign_in[None, :], signs)

        crossed_alt = crossed_alt | alt_gt

        return (
            t_primal_out, t_alt_out, N_primal_out, N_alt_out,
            weight_out, sign_out, time_score_cum_out,
            ts_primal_eval, Ns_primal_eval, ts_alt_eval, Ns_alt_eval,
            weights, signs, time_scores,
            crossed_primal, crossed_alt, key
        )

    final_state = jax.lax.while_loop(cond_func, body_func, state0)

    (t_primal, t_alt, N_primal, N_alt,
     weight, sign, time_score_cum,
     ts_primal_eval, Ns_primal_eval, ts_alt_eval, Ns_alt_eval,
     weights, signs, time_scores,
     crossed_primal, crossed_alt, key) = final_state

    return (ts_primal_eval, ts_alt_eval, Ns_primal_eval, Ns_alt_eval,
            weights, signs, time_scores)


@partial(jax.jit, static_argnames=['N_runs'])
def compute_mse_and_grad(
    ks, ts_eval, N_init, Ns_eval_ref_avg, N_runs, params_common, key
):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)
    _, _, Nss_eval_primal, Nss_eval_alt, wss, signss, timescoress = jax.vmap(
        multiple_steps__times,
        in_axes=(None, None, None, None, 0)
    )(
        ks, ts_eval, N_init, params_common, subkeys
    )
    # average molecule numbers along trajectory
    Ns_avg_eval = jnp.mean(Nss_eval_primal, axis=0)
    Ns_avglo_eval = common.leave_out_mean(Nss_eval_primal, Ns_avg_eval, axis=0)
    # contributions to the gradient of the molecule number
    p1 = jnp.einsum(
        'rsk,rski->sik', wss*signss, Nss_eval_alt
    )/N_runs
    p2 = jnp.einsum(
        'rsk,rsi->sik', wss*signss, Nss_eval_primal
    )/N_runs
    p3 = jnp.einsum(
        'rsk,rsi->sik', timescoress, (Nss_eval_primal-Ns_avglo_eval)
    )/N_runs
    # gradient of the molecule numbers along the trajectory
    dNs_avg_eval = p1-p2+p3
    n_eval = len(ts_eval)
    n_species = len(N_init)
    mse = jnp.mean( (jnp.log(Ns_avg_eval) - jnp.log(Ns_eval_ref_avg))**2 )
    dmse = jnp.einsum(
        'si,sik->k', \
        2 * (jnp.log(Ns_avg_eval) - jnp.log(Ns_eval_ref_avg)) / Ns_avg_eval,
        dNs_avg_eval
    )/(n_eval * n_species)
    return mse, dmse