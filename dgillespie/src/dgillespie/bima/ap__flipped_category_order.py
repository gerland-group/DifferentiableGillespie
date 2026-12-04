#!/bin/env python3

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from functools import partial

import dgillespie.bima.common__flipped_category_order as common
import dgillespie.bima.score as score


@jax.jit
def single_step(
    k,
    t_primal_in,
    t_alternative_in,
    N_primal_in,
    N_alternative_in,
    w_in,
    params_common,
    key,
):
    # sample primal path
    ## compute rates
    rs_primal, rtot_primal = common.compute_rates(k, N_primal_in, params_common)
    ## compute gradients of rates
    _, drtot_primal = common.compute_grad_rates_k(k, N_primal_in, params_common)
    ## compute probabilites for possible moves
    ps_primal = rs_primal / rtot_primal
    ## sample primal time
    key, subkey = jax.random.split(key)
    xi_dt_primal = jax.random.uniform(subkey)
    dt_primal = -1 / rtot_primal * jnp.log(xi_dt_primal)
    ## sample reaction
    key, subkey = jax.random.split(key)
    xi_react_primal = jax.random.uniform(subkey)
    index_primal = jnp.argmax(xi_react_primal < jnp.cumsum(ps_primal))
    dN_primal = jnp.where(xi_react_primal < ps_primal[0], -1, 1)
    N_primal_out = N_primal_in + dN_primal
    t_primal_out = t_primal_in + dt_primal

    # propose a new alternative path
    ## construct the weights
    epsilon = 1.0
    dpoff = common.compute_grad_probability_k(k, N_primal_in, params_common)
    dpscumsum = jnp.array([dpoff, 0.0])
    wd = jnp.where(
        epsilon * dpscumsum[index_primal - 1] > 0,
        1 / ps_primal[index_primal] * dpscumsum[index_primal - 1],
        0.0,
    )
    wu = jnp.where(
        epsilon * dpscumsum[index_primal] < 0,
        -1 / ps_primal[index_primal] * dpscumsum[index_primal],
        0.0,
    )
    w_new = wu + wd
    ## sample upwards vs downwards jump
    key, subkey = jax.random.split(key)
    xi_jump = jax.random.uniform(subkey)
    jump = 2 * jnp.argmax(xi_jump < jnp.array([wd, w_new]) / w_new) - 1
    dN_alternative_new = jump
    ## sample time
    # key, subkey = jax.random.split(key)
    # xi_dt_alternative_new = jax.random.uniform(subkey)
    dt_alternative_new = -1 / rtot_primal * jnp.log(xi_dt_primal)

    # propagate the old alternative path
    w_old = w_in
    rs_alternative_old, rtot_alternative_old = common.compute_rates(
        k, N_alternative_in, params_common
    )
    ps_alternative_old = rs_alternative_old / rtot_alternative_old
    dN_alternative_old = jnp.where(xi_react_primal < ps_alternative_old[0], -1, 1)
    dt_alternative_old = -1 / rtot_alternative_old * jnp.log(xi_dt_primal)

    # prune, i.e., pick one of the two alternative paths
    w_out = w_old + w_new
    key, subkey = jax.random.split(key)
    xi2 = jax.random.uniform(subkey)
    N_alternative_out = jnp.where(
        w_out != 0,
        jnp.where(
            xi2 < w_new / w_out,
            N_primal_in + dN_alternative_new,
            N_alternative_in + dN_alternative_old,
        ),
        N_primal_in,
    )
    t_alternative_out = jnp.where(
        w_out != 0.0,
        jnp.where(
            xi2 < w_new / w_out,
            t_primal_in + dt_alternative_new,
            t_alternative_in + dt_alternative_old,
        ),
        t_primal_in,
    )
    accepted_alternative = (xi2 < w_new / w_out)
    return t_primal_out, t_alternative_out, N_primal_out, N_alternative_out, \
           w_out, rtot_primal, drtot_primal, accepted_alternative


@partial(jax.jit, static_argnames=["params_common"])
def sample_initial_molecule_number(k, params_common, key):
    epsilon = 1.0

    # compute steady state distribution
    W, dW = common.construct_Wmatrix(k, params_common)
    ps = common.compute_molecule_number_distribution_steady_state_exact(
        k, W, dW
    )
    dps = jax.jacfwd(
        common.compute_molecule_number_distribution_steady_state_exact,
        argnums=0,
    )(k, W, dW)
    dpscumsum = jnp.cumsum(dps)

    # sample the primal path
    key, subkey = jax.random.split(key)
    xi_primal = jax.random.uniform(subkey)
    index_primal = jnp.argmax(xi_primal < jnp.cumsum(ps))

    # compute the weights
    wu = (
        -1
        / ps[index_primal]
        * dpscumsum[index_primal]
        * jnp.where(epsilon * dpscumsum[index_primal] < 0, 1.0, 0.0)
    )
    wd = (
        1
        / ps[index_primal]
        * dpscumsum[index_primal - 1]
        * jnp.where(epsilon * dpscumsum[index_primal - 1] > 0, 1.0, 0.0)
    )
    w = wu + wd

    # sample the alternative path
    key, subkey = jax.random.split(key)
    xi_alt = jax.random.uniform(subkey)
    index_alt = index_primal + 2 * jnp.argmax(xi_alt < jnp.array([wd, w]) / w) - 1

    return index_primal, index_alt, w


@partial(jax.jit, static_argnames=["N_steps"])
def multiple_steps__nsteps(k, N_steps, N_init, params_common, key):
    # function to perform the loop
    def scan_function(carry, state):
        t_primal_in, t_alternative_in, N_primal_in, N_alternative_in, weight_in, key = carry
        key, subkey = jax.random.split(key)
        t_primal_out, t_alternative_out, N_primal_out, N_alternative_out, \
        weight_out, _, _, _ = single_step(
            k, t_primal_in, t_alternative_in, N_primal_in, N_alternative_in,
            weight_in, params_common, subkey
        )
        return (t_primal_out, t_alternative_out, N_primal_out, N_alternative_out, \
                weight_out, key), \
               (t_primal_out, t_alternative_out, N_primal_out, N_alternative_out, \
                weight_out)

    # perform the Gillespie simulation for N_steps
    _, states = jax.lax.scan(
        scan_function, init=(0.0, 0.0, N_init, N_init, 0.0, key), length=N_steps
    )

    # extract times and molecule numbers
    ts_primal = jnp.concatenate([jnp.array([0.0]), states[0]])
    ts_alternative = jnp.concatenate([jnp.array([0.0]), states[1]])
    Ns_primal = jnp.concatenate([jnp.array([N_init]), states[2]])
    Ns_alternative = jnp.concatenate([jnp.array([N_init]), states[3]])
    weights = jnp.concatenate([jnp.array([0.0]), states[4]])

    # obtain the state at the final time point
    t_final_primal = ts_primal[-1]
    t_final_alternative = ts_alternative[-1]
    N_final_primal = Ns_primal[-1]
    N_final_alternative = Ns_alternative[-1]
    weight_final = weights[-1]
    return t_final_primal, t_final_alternative, N_final_primal, N_final_alternative, \
           weight_final, ts_primal, Ns_primal


@partial(jax.jit, static_argnames=["params_common"])
def multiple_steps__times(k, ts_eval, N_init, params_common, key):
    n_eval = ts_eval.shape[0]

    # output arrays: only values at evaluation times
    ts_primal_eval = jnp.full((n_eval,), jnp.nan)
    ts_alt_eval = jnp.full((n_eval,), jnp.nan)
    Ns_primal_eval = jnp.full((n_eval,), jnp.nan)
    Ns_alt_eval = jnp.full((n_eval,), jnp.nan)
    traj_weights_eval = jnp.full((n_eval,), jnp.nan)
    time_scores_eval = jnp.full((n_eval,), jnp.nan)
    crossed_primal = jnp.zeros((n_eval,), dtype=bool)
    crossed_alt = jnp.zeros((n_eval,), dtype=bool)

    key, subkey = jax.random.split(key)

    # initial state in for-loop
    t_primal0 = jnp.asarray(0.0)
    t_alt0 = jnp.asarray(0.0)
    N_primal0 = jnp.asarray(N_init)
    N_alt0 = jnp.asarray(N_init)
    weight0 = jnp.asarray(0.0)
    time_score_cum0 = jnp.asarray(0.0)
    i_step0 = jnp.asarray(0)
    state0 = i_step0, t_primal0, t_alt0, N_primal0, N_alt0, weight0, \
             time_score_cum0, ts_primal_eval, ts_alt_eval, Ns_primal_eval, \
             Ns_alt_eval, traj_weights_eval, time_scores_eval, crossed_primal, \
             crossed_alt, subkey

    def cond_func(state):
        i_step, t_primal, t_alt, N_primal, N_alt, weight, time_score_cum, \
        ts_primal_eval, ts_alt_eval, Ns_primal_eval, Ns_alt_eval, \
        traj_weights_eval, time_scores_eval, crossed_primal, crossed_alt, key = state

        # stop once primal and alternative have crossed all eval times
        all_done = jnp.all(crossed_primal) & jnp.all(crossed_alt)
        return ~all_done

    def body_func(state):
        i_step, t_primal_in, t_alt_in, N_primal_in, N_alt_in, weight_in, time_score_cum_in, \
        ts_primal_eval, ts_alt_eval, Ns_primal_eval, Ns_alt_eval, \
        traj_weights_eval, time_scores_eval, crossed_primal, crossed_alt, key = state

        both_crossed_before = crossed_primal & crossed_alt

        key, subkey = jax.random.split(key)

        t_primal_out, t_alt_out, N_primal_out, N_alt_out, weight_out, \
        rtot_primal, drtot_primal, accepted_new = single_step(
            k, t_primal_in, t_alt_in, N_primal_in, N_alt_in, weight_in,
            params_common, subkey
        )

        # accumulate time score function
        dt_primal = t_primal_out - t_primal_in
        time_score_cum_out = (
            time_score_cum_in + (1.0 / rtot_primal - dt_primal) * drtot_primal
        )

        # If a new alternative path is selected, replace its saved information
        # at each unfinished evaluation time with the primal's:
        # - if only the alternative had crossed, discard its old snapshot
        #   and reset crossed_alt;
        # - if only the primal had crossed, copy its snapshot and mark
        #   the alternative as crossed;
        # - if neither had crossed, leave the evaluation pending.
        # Keep completed evaluations unchanged.
        replace_alt_history = accepted_new & (~both_crossed_before)
        crossed_alt = jnp.where(
            replace_alt_history, crossed_primal, crossed_alt
        )
        ts_alt_eval = jnp.where(
            replace_alt_history, ts_primal_eval, ts_alt_eval
        )
        Ns_alt_eval = jnp.where(
            replace_alt_history, Ns_primal_eval, Ns_alt_eval
        )

        # Set the ingoing alternative branch: 
        # If a new alternative path is accepted, its pre-state is the pre-state
        # of the primal state. 
        # If an existing alternative path is continued, its pre-state is simply
        # the provided N_alt_in.
        t_alt_in_updated = jnp.where(
            accepted_new, t_primal_in, t_alt_in
        )
        N_alt_in_updated = jnp.where(
            accepted_new, N_primal_in, N_alt_in
        )

        # primal crossings: first time t_primal_out exceeds each eval time
        primal_gt = t_primal_out > ts_eval
        just_crossed_p = (~crossed_primal) & primal_gt

        # store state at evaluation time
        ts_primal_eval = jnp.where(just_crossed_p, t_primal_in, ts_primal_eval)
        Ns_primal_eval = jnp.where(just_crossed_p, N_primal_in, Ns_primal_eval)

        # score at eval is the cumulant before the crossing step
        time_scores_eval = jnp.where(
            just_crossed_p, time_score_cum_out, time_scores_eval
        )

        # alternative crossings, accounting for the potential branch replacement
        alt_gt = t_alt_out > ts_eval
        just_crossed_a = (~crossed_alt) & alt_gt

        ts_alt_eval = jnp.where(just_crossed_a, t_alt_in_updated, ts_alt_eval)
        Ns_alt_eval = jnp.where(just_crossed_a, N_alt_in_updated, Ns_alt_eval)

        # update the crossed indicator arrays        
        crossed_primal = crossed_primal | primal_gt
        crossed_alt = crossed_alt | alt_gt

        # save the weight if primal and alternative both just crossed the evaluation time
        just_both_crossed = (
            ~both_crossed_before 
            & crossed_primal
            & crossed_alt
        )
        traj_weights_eval = jnp.where(
            just_both_crossed, weight_out, traj_weights_eval
        )
        
        return i_step + 1, t_primal_out, t_alt_out, N_primal_out, N_alt_out, \
               weight_out, time_score_cum_out, ts_primal_eval, ts_alt_eval, \
               Ns_primal_eval, Ns_alt_eval, traj_weights_eval, time_scores_eval, \
               crossed_primal, crossed_alt, key

    final_state = jax.lax.while_loop(cond_func, body_func, state0)

    i_step, t_primal, t_alt, N_primal, N_alt, weight, time_score_cum, \
    ts_primal_eval, ts_alt_eval, Ns_primal_eval, Ns_alt_eval, \
    traj_weights_eval, time_scores_eval, crossed_primal, crossed_alt, _ = final_state

    return ts_primal_eval, ts_alt_eval, Ns_primal_eval, Ns_alt_eval, \
           traj_weights_eval, time_scores_eval


@partial(jax.jit, static_argnames=["params_common"])
def multiple_steps__times__sample_Ninit(k, ts_eval, params_common, key):
    n_eval = ts_eval.shape[0]

    # output arrays: only values at evaluation times
    ts_primal_eval = jnp.full((n_eval,), jnp.nan)
    ts_alt_eval = jnp.full((n_eval,), jnp.nan)
    Ns_primal_eval = jnp.full((n_eval,), jnp.nan)
    Ns_alt_eval = jnp.full((n_eval,), jnp.nan)
    step_primal_eval = jnp.full((n_eval,), jnp.nan)
    step_alt_eval = jnp.full((n_eval,), jnp.nan)
    traj_weights_eval = jnp.full((n_eval,), jnp.nan)
    time_scores_eval = jnp.full((n_eval,), jnp.nan)
    crossed_primal = jnp.zeros((n_eval,), dtype=bool)
    crossed_alt = jnp.zeros((n_eval,), dtype=bool)

    def cond_func(state):
        i_step, t_primal, t_alt, N_primal, N_alt, weight, time_score_cum, \
        ts_primal_eval, ts_alt_eval, Ns_primal_eval, Ns_alt_eval, \
        step_primal_eval, step_alt_eval, traj_weights_eval, time_scores_eval, \
        crossed_primal, crossed_alt, key = state

        # stop once primal and alternative have crossed all eval times
        all_done = jnp.all(crossed_primal) & jnp.all(crossed_alt)
        return ~all_done

    def body_func(state):
        i_step, t_primal_in, t_alt_in, N_primal_in, N_alt_in, weight_in, time_score_cum_in, \
        ts_primal_eval, ts_alt_eval, Ns_primal_eval, Ns_alt_eval, \
        step_primal_eval, step_alt_eval, traj_weights_eval, time_scores_eval, \
        crossed_primal, crossed_alt, key = state

        both_crossed_before = crossed_primal & crossed_alt

        key, subkey = jax.random.split(key)

        t_primal_out, t_alt_out, N_primal_out, N_alt_out, weight_out, \
        rtot_primal, drtot_primal, accepted_new = single_step(
            k, t_primal_in, t_alt_in, N_primal_in, N_alt_in, weight_in,
            params_common, subkey
        )

        # accumulate time score function
        dt_primal = t_primal_out - t_primal_in
        time_score_cum_out = (
            time_score_cum_in + (1.0 / rtot_primal - dt_primal) * drtot_primal
        )

        # If a new alternative path is selected, replace its saved information
        # at each unfinished evaluation time with the primal's:
        # - if only the alternative had crossed, discard its old snapshot
        #   and reset crossed_alt;
        # - if only the primal had crossed, copy its snapshot and mark
        #   the alternative as crossed;
        # - if neither had crossed, leave the evaluation pending.
        # Keep completed evaluations unchanged.
        replace_alt_history = accepted_new & (~both_crossed_before)
        crossed_alt = jnp.where(
            replace_alt_history, crossed_primal, crossed_alt
        )
        ts_alt_eval = jnp.where(
            replace_alt_history, ts_primal_eval, ts_alt_eval
        )
        Ns_alt_eval = jnp.where(
            replace_alt_history, Ns_primal_eval, Ns_alt_eval
        )
        step_alt_eval = jnp.where(
            replace_alt_history, step_primal_eval, step_alt_eval
        )
        
        # Set the ingoing alternative branch: 
        # If a new alternative path is accepted, its pre-state is the pre-state
        # of the primal state. 
        # If an existing alternative path is continued, its pre-state is simply
        # the provided N_alt_in.
        t_alt_in_updated = jnp.where(
            accepted_new, t_primal_in, t_alt_in
        )
        N_alt_in_updated = jnp.where(
            accepted_new, N_primal_in, N_alt_in
        )
        
        # primal crossings: first time t_primal_out exceeds each eval time
        primal_gt = t_primal_out > ts_eval
        just_crossed_p = (~crossed_primal) & primal_gt

        # Store the pre-crossing state; step_primal_eval records the crossing step number.
        ts_primal_eval = jnp.where(just_crossed_p, t_primal_in, ts_primal_eval)
        Ns_primal_eval = jnp.where(just_crossed_p, N_primal_in, Ns_primal_eval)
        step_primal_eval = jnp.where(just_crossed_p, i_step + 1, step_primal_eval)

        # score at eval is the cumulant before the crossing step
        time_scores_eval = jnp.where(
            just_crossed_p, time_score_cum_out, time_scores_eval
        )

        # alternative crossings
        alt_gt = t_alt_out > ts_eval
        just_crossed_a = (~crossed_alt) & alt_gt

        ts_alt_eval = jnp.where(just_crossed_a, t_alt_in_updated, ts_alt_eval)
        Ns_alt_eval = jnp.where(just_crossed_a, N_alt_in_updated, Ns_alt_eval)
        step_alt_eval = jnp.where(just_crossed_a, i_step + 1, step_alt_eval)

        # update the crossed indicator arrays        
        crossed_primal = crossed_primal | primal_gt
        crossed_alt = crossed_alt | alt_gt

        # save the weight if primal and alternative both just crossed the evaluation time
        just_both_crossed = (
            ~both_crossed_before 
            & crossed_primal
            & crossed_alt
        )
        traj_weights_eval = jnp.where(
            just_both_crossed, weight_out, traj_weights_eval
        )
        
        return i_step + 1, t_primal_out, t_alt_out, N_primal_out, N_alt_out, \
               weight_out, time_score_cum_out, ts_primal_eval, ts_alt_eval, \
               Ns_primal_eval, Ns_alt_eval, step_primal_eval, step_alt_eval, \
               traj_weights_eval, time_scores_eval, crossed_primal, crossed_alt, key

    # initial state
    t_primal0 = jnp.asarray(0.0)
    t_alt0 = jnp.asarray(0.0)
    time_score_cum0 = jnp.asarray(0.0)
    i_step0 = jnp.asarray(0)

    # sample initial molecule count
    key, subkey = jax.random.split(key)
    N_primal0, N_alt0, weight0 = sample_initial_molecule_number(
        k, params_common, subkey
    )

    key, subkey = jax.random.split(key)
    state0 = i_step0, t_primal0, t_alt0, N_primal0, N_alt0, weight0, \
             time_score_cum0, ts_primal_eval, ts_alt_eval, Ns_primal_eval, \
             Ns_alt_eval, step_primal_eval, step_alt_eval, traj_weights_eval, \
             time_scores_eval, crossed_primal, crossed_alt, subkey

    final_state = jax.lax.while_loop(cond_func, body_func, state0)

    i_step, t_primal, t_alt, N_primal, N_alt, weight, time_score_cum, \
    ts_primal_eval, ts_alt_eval, Ns_primal_eval, Ns_alt_eval, \
    step_primal_eval, step_alt_eval, traj_weights_eval, time_scores_eval, \
    crossed_primal, crossed_alt, _ = final_state

    return ts_primal_eval, ts_alt_eval, Ns_primal_eval, Ns_alt_eval, \
           traj_weights_eval, time_scores_eval, step_primal_eval, step_alt_eval


@partial(jax.jit, static_argnames=["Ns_steps", "params_common"])
def multiple_steps__nsteps_given_steps__sample_Ninit(k, Ns_steps, params_common, key):
    # function to perform the loop
    def scan_function(carry, state):
        t_primal_in, t_alternative_in, N_primal_in, N_alternative_in, weight_in, key = carry
        key, subkey = jax.random.split(key)
        t_primal_out, t_alternative_out, N_primal_out, N_alternative_out, \
        weight_out, _, _, _ = single_step(
            k, t_primal_in, t_alternative_in, N_primal_in, N_alternative_in,
            weight_in, params_common, subkey
        )
        return (t_primal_out, t_alternative_out, N_primal_out, N_alternative_out, \
                weight_out, key), \
               (t_primal_out, t_alternative_out, N_primal_out, N_alternative_out, \
                weight_out)

    # sample the initial copy numbers
    key, subkey = jax.random.split(key)
    N_init_primal, N_init_alternative, weight_init = sample_initial_molecule_number(
        k, params_common, subkey
    )

    # perform the Gillespie simulation for N_steps
    key, subkey = jax.random.split(key)
    _, states = jax.lax.scan(
        scan_function,
        init=(0.0, 0.0, N_init_primal, N_init_alternative, weight_init, subkey),
        length=Ns_steps[-1],
    )

    # extract times and molecule numbers
    ts_primal = jnp.concatenate([jnp.array([0.0]), states[0]])
    ts_alternative = jnp.concatenate([jnp.array([0.0]), states[1]])
    Ns_primal = jnp.concatenate([jnp.array([N_init_primal]), states[2]])
    Ns_alternative = jnp.concatenate([jnp.array([N_init_alternative]), states[3]])
    weights = jnp.concatenate([jnp.array([weight_init]), states[4]])

    # obtain the state at the desired steps
    ts_eval_primal = ts_primal[jnp.array(Ns_steps)]
    ts_eval_alternative = ts_alternative[jnp.array(Ns_steps)]
    Ns_eval_primal = Ns_primal[jnp.array(Ns_steps)]
    Ns_eval_alternative = Ns_alternative[jnp.array(Ns_steps)]
    weights_eval = weights[jnp.array(Ns_steps)]

    return ts_eval_primal, ts_eval_alternative, Ns_eval_primal, \
           Ns_eval_alternative, weights_eval, Ns_primal, Ns_alternative


def compute_Nfinal_and_dNfinal__time(
    k, N_init, t_final, N_runs, params_common, use_time_score, key
):
    # run simulations
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)
    _, _, Nss_primal, Nss_alt, wss, time_scoress = jax.vmap(
        multiple_steps__times, in_axes=(None, None, None, None, 0)
    )(k, jnp.array([t_final]), N_init, params_common, subkeys)

    # compute value (mean and std) and gradient (mean and std)
    # only evaluating at one timestep, i.e., last index
    N_avg = jnp.mean(Nss_primal[:, -1])
    N_avglo = common.leave_out_mean(Nss_primal[:,-1], N_avg)
    N_std = jnp.std(Nss_primal[:, -1])
    dN_avg = jnp.where(
        use_time_score,
        jnp.mean(
            wss[:, -1] * (Nss_alt[:, -1] - Nss_primal[:, -1])
            + time_scoress[:, -1] * (Nss_primal[:, -1] - N_avglo)
        ),
        jnp.mean(wss[:, -1] * (Nss_alt[:, -1] - Nss_primal[:, -1])),
    )
    dN_std = jnp.where(
        use_time_score,
        jnp.std(
            wss[:, -1] * (Nss_alt[:, -1] - Nss_primal[:, -1])
            + time_scoress[:, -1] * (Nss_primal[:, -1] - N_avglo)
        ),
        jnp.std(wss[:, -1] * (Nss_alt[:, -1] - Nss_primal[:, -1])),
    )
    NdN_cov = jnp.where(
        use_time_score,
        jnp.cov(
            wss[:, -1] * (Nss_alt[:, -1] - Nss_primal[:, -1])
            + time_scoress[:, -1] * (Nss_primal[:, -1] - N_avglo),
            Nss_primal[:, -1],
        ),
        jnp.cov(wss[:, -1] * (Nss_alt[:, -1] - Nss_primal[:, -1]), Nss_primal[:, -1]),
    )
    return N_avg, N_std, dN_avg, dN_std, NdN_cov


def compute_Nfinal_and_dNfinal__times(
    k, N_init, ts_eval, N_runs, params_common, use_time_score, key
):
    # run simulations
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)
    _, _, Nss_primal, Nss_alt, wss, time_scoress = jax.vmap(
        multiple_steps__times, 
        in_axes=(None, None, None, None, 0)
    )(k, ts_eval, N_init, params_common, subkeys)

    # compute value (mean and std) and gradient (mean and std)
    Ns_avg = jnp.mean(Nss_primal, axis=0)
    Ns_avglo = common.leave_out_mean(Nss_primal, Ns_avg, axis=0)
    Ns_std = jnp.std(Nss_primal, axis=0)
    dNs_avg = jnp.where(
        use_time_score,
        jnp.mean(
            wss * (Nss_alt - Nss_primal) + time_scoress * (Nss_primal - Ns_avglo), axis=0
        ),
        jnp.mean(wss * (Nss_alt - Nss_primal), axis=0),
    )
    dNs_std = jnp.where(
        use_time_score,
        jnp.std(
            wss * (Nss_alt - Nss_primal) + time_scoress * (Nss_primal - Ns_avglo), axis=0
        ),
        jnp.std(wss * (Nss_alt - Nss_primal), axis=0),
    )
    return Ns_avg, Ns_std, dNs_avg, dNs_std


def compute_Nfinal_and_dNfinal__times__sample_Ninit(
    k, ts_eval, N_runs, params_common, use_time_score, key
):
    # run simulations
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)
    _, _, Nss_primal, Nss_alt, wss, time_scoress, Nstepss_primal, Nstepss_alt = jax.vmap(
        multiple_steps__times__sample_Ninit, in_axes=(None, None, None, 0)
    )(k, ts_eval, params_common, subkeys)

    # compute value (mean and std) and gradient (mean and std)
    Ns_avg = jnp.mean(Nss_primal, axis=0)
    Ns_avglo = common.leave_out_mean(Nss_primal, Ns_avg, axis=0)
    Ns_std = jnp.std(Nss_primal, axis=0)
    dNs_avg = jnp.where(
        use_time_score,
        jnp.mean(
            wss * (Nss_alt - Nss_primal) + time_scoress * (Nss_primal - Ns_avglo), axis=0
        ),
        jnp.mean(wss * (Nss_alt - Nss_primal), axis=0),
    )
    dNs_std = jnp.where(
        use_time_score,
        jnp.std(
            wss * (Nss_alt - Nss_primal) + time_scoress * (Nss_primal - Ns_avglo), axis=0
        ),
        jnp.std(wss * (Nss_alt - Nss_primal), axis=0),
    )
    return Ns_avg, Ns_std, dNs_avg, dNs_std, Nss_alt - Nss_primal, \
           Nstepss_primal, Nstepss_alt, wss


def compute_Nfinal_and_dNfinal__nsteps_given_steps__sample_Ninit(
    k, Ns_steps, N_runs, params_common, key
):
    # run simulations
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)
    _, _, Nss_eval_primal, Nss_eval_alternative, wss_eval, Nss_primal, \
    Nss_alternative = jax.vmap(
        multiple_steps__nsteps_given_steps__sample_Ninit, in_axes=(None, None, None, 0)
    )(k, Ns_steps, params_common, subkeys)

    # compute value (mean and std) and gradient (mean and std)
    Ns_avg = jnp.mean(Nss_eval_primal, axis=0)
    Ns_std = jnp.std(Nss_eval_primal, axis=0)
    dNs_avg = jnp.mean(wss_eval * (Nss_eval_alternative - Nss_eval_primal), axis=0)
    dNs_std = jnp.std(wss_eval * (Nss_eval_alternative - Nss_eval_primal), axis=0)
    return Ns_avg, Ns_std, dNs_avg, dNs_std, jnp.mean(wss_eval**2, axis=0), \
           jnp.mean(wss_eval, axis=0), Nss_eval_alternative - Nss_eval_primal, \
           Nss_primal, Nss_alternative, wss_eval


def compute_Nfinal_and_dNfinal__stationary(
    k, N_init, N_steps, N_runs, params_common, key
):
    # run simulations (two batches at s and s+1 to ensure identical fraction
    # of simulations with odd and even complex counts
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs // 2)
    _, _, Ns_prim_0, Ns_alt_0, ws_0, _, _ = jax.vmap(
        multiple_steps__nsteps, in_axes=(None, None, None, None, 0)
    )(k, N_steps, N_init, params_common, subkeys)
    _, _, Ns_prim_1, Ns_alt_1, ws_1, _, _ = jax.vmap(
        multiple_steps__nsteps, in_axes=(None, None, None, None, 0)
    )(k, N_steps + 1, N_init, params_common, subkeys)
    Ns_prim = jnp.concatenate([Ns_prim_0, Ns_prim_1])
    Ns_alt = jnp.concatenate([Ns_alt_0, Ns_alt_1])
    ws = jnp.concatenate([ws_0, ws_1])

    # evaluate lifetimes and lifetime gradients
    _, rtots_prim = jax.vmap(common.compute_rates, in_axes=(None, 0, None))(
        k, Ns_prim, params_common
    )
    rinvs_prim = 1 / rtots_prim
    _, rtots_alt = jax.vmap(common.compute_rates, in_axes=(None, 0, None))(
        k, Ns_alt, params_common
    )
    rinvs_alt = 1 / rtots_alt
    _, drtotsdk_prim = jax.vmap(common.compute_grad_rates_k, in_axes=(None, 0, None))(
        k, Ns_prim, params_common
    )
    drinvsdk_prim = -(1 / rtots_prim**2) * drtotsdk_prim

    # evaluate stationary average including weighting by lifetime
    A = jnp.mean(Ns_prim * rinvs_prim)
    B = jnp.mean(rinvs_prim)
    dA = jnp.mean((Ns_alt * rinvs_alt - Ns_prim * rinvs_prim) * ws) + jnp.mean(
        Ns_prim * drinvsdk_prim
    )
    dB = jnp.mean((rinvs_alt - rinvs_prim) * ws) + jnp.mean(drinvsdk_prim)

    N_avg = A / B
    dN_avg = dA / B - A / B**2 * dB

    return N_avg, dN_avg


def compute_mse_and_dmse__stationary(
    k, N_init, N_steps, N_ref_avg, N_runs, params_common, key
):
    key, subkey = jax.random.split(key)
    N_avg, dN_avg = compute_Nfinal_and_dNfinal__stationary(
        k, N_init, N_steps, N_runs, params_common, subkey
    )
    mse_avg = (N_avg - N_ref_avg) ** 2 / N_ref_avg**2
    dmse_avg = 2 * (N_avg - N_ref_avg) * dN_avg / N_ref_avg**2
    return mse_avg, dmse_avg


def compute_mse_and_dmse__stationary__multisample(
    k, N_init, N_steps, N_ref_avg, N_runs_in, N_runs_out, params_common, key
):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_out)
    mse_avgs, dmse_avgs = jax.vmap(
        compute_mse_and_dmse__stationary,
        in_axes=(None, None, None, None, None, None, 0),
    )(k, N_init, N_steps, N_ref_avg, N_runs_in, params_common, subkeys)
    mse_avg_avg = jnp.mean(mse_avgs)
    mse_avg_std = jnp.std(mse_avgs)
    dmse_avg_avg = jnp.mean(dmse_avgs)
    dmse_avg_std = jnp.std(dmse_avgs)

    return mse_avg_avg, mse_avg_std, dmse_avg_avg, dmse_avg_std


def compute_mse_and_dmse__time(
    k, N_init, t_final, N_ref_avg, N_runs, params_common, use_time_score, key
):
    key, subkey = jax.random.split(key)
    N_avg, N_std, dN_avg, dN_std, NdN_cov = compute_Nfinal_and_dNfinal__time(
        k, N_init, t_final, N_runs, params_common, use_time_score, subkey
    )
    mse_avg = (N_avg - N_ref_avg) ** 2 / N_ref_avg**2
    mse_std = 2 * jnp.abs(N_avg - N_ref_avg) * N_std / N_ref_avg**2
    dmse_avg = 2 * (N_avg - N_ref_avg) * dN_avg / N_ref_avg**2
    dmse_std = (
        jnp.sqrt(
            4 * dN_avg**2 * N_std**2
            + 4 * (N_avg - N_ref_avg) ** 2 * dN_std**2
            + 4 * (N_avg - N_ref_avg) * dN_avg * NdN_cov
        )
        / N_ref_avg
    )

    return mse_avg, mse_std, dmse_avg, dmse_std


def compute_mse_and_dmse__time__multisample(
    k, N_init, t_final, N_ref_avg, N_runs_in, N_runs_out, params_common, 
    use_time_score, key
):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_out)
    mse_avgs, mse_stds, dmse_avgs, dmse_stds = jax.vmap(
        compute_mse_and_dmse__time,
        in_axes=(None, None, None, None, None, None, None, 0),
    )(k, N_init, t_final, N_ref_avg, N_runs_in, params_common, use_time_score, subkeys)

    mse_avg_avg = jnp.mean(mse_avgs)
    mse_avg_std = jnp.std(mse_avgs)
    mse_var_avg = jnp.mean(mse_stds**2)
    mse_var_std = jnp.std(mse_stds**2)
    dmse_avg_avg = jnp.mean(dmse_avgs)
    dmse_avg_std = jnp.std(dmse_avgs)
    dmse_var_avg = jnp.mean(dmse_stds**2)
    dmse_var_std = jnp.std(dmse_stds**2)

    return mse_avg_avg, mse_avg_std, mse_var_avg, mse_var_std, dmse_avg_avg, \
           dmse_avg_std, dmse_var_avg, dmse_var_std
