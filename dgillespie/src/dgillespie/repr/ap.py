#!/bin/env python3

from functools import partial
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import dgillespie.repr.common as common

@jax.jit
def compute_probabilities__first_branching(rs, rtot):
    psa = jnp.array([rs[0]+rs[1], rs[2]+rs[3], rs[4]+rs[5]])/rtot
    return psa


@jax.jit
def compute_probabilities__second_branching(rs, indexa):
    psb = jnp.array([rs[2*indexa], rs[2*indexa+1]])/(rs[2*indexa]+rs[2*indexa+1])
    return psb


@jax.jit
def compute_grad_probabilities__first_branching(rs, rtot, drs, drtot):
    dps = drs/rtot - jnp.einsum('r,k->rk', rs/rtot**2, drtot)
    dpsa = jnp.array([dps[0]+dps[1], dps[2]+dps[3], dps[4]+dps[5]])
    return dpsa


@jax.jit
def compute_grad_probabilities__second_branching(rs, drs, indexa):
    i, j = 2*indexa, 2*indexa+1
    dpsb = jnp.array([drs[i]/(rs[i]+rs[j]) - rs[i]*(drs[i]+drs[j])/(rs[i]+rs[j])**2,
                      drs[j]/(rs[i]+rs[j]) - rs[j]*(drs[i]+drs[j])/(rs[i]+rs[j])**2])
    return dpsb


@jax.jit
def compute_weights(ks, index, ps, dps_cumsum):
    ## check whether picked category happens to be the subcritical one
    threshold = 0.
    ## NB: for non-zero threshold, the estimator is a modified version of the
    ## standard AP estimator, which "absorbs" some weights of categories with
    ## low-probabilities into categories with higher probabilities, potentially
    ## reducing the estimator variance
    ## for threshold = 0, we recover the standard AP estimator described in the paper
    is_sub_itself = jnp.where(ps[index] < threshold, True, False)
    is_sub_above = jnp.where(index==len(ps)-1, False, jnp.where(ps[index+1] < threshold, True, False))
    is_sub_below = jnp.where(index==0, False, jnp.where(ps[index-1] < threshold, True, False))

    # empty array to store the weights
    wss = jnp.zeros((4,len(ks)))

    # downward jump requiring positive sign
    ws_down_pos = jnp.where(
        index == 0,
        jnp.zeros(len(ks)),
        1/ps[index] * dps_cumsum[index-1] \
        * jnp.where(dps_cumsum[index-1] > 0, 1, 0)
    )
    # downward jump requiring additional negative sign
    # (this is one of the absorbed contributions)
    ws_down_neg = jnp.where(
        index == 0,
        jnp.zeros(len(ks)),
        jnp.where(is_sub_below,
                    - 1/ps[index] * dps_cumsum[index-1] \
                    * jnp.where(dps_cumsum[index-1] < 0, 1, 0),
                    jnp.zeros(len(ks)))
    )
    # upward jump requiring positive sign
    ws_up_pos = jnp.where(
        index == len(ps)-1,
        jnp.zeros(len(ks)),
        -1/ps[index] * dps_cumsum[index] \
        * jnp.where(dps_cumsum[index] < 0, 1, 0)
    )
    # upward jump requiring additional negative sign
    # (this is one of the absorbed contributions)
    ws_up_neg = jnp.where(
        index == len(ps)-1,
        jnp.zeros(len(ks)),
        jnp.where(is_sub_above,
                  1/ps[index] * dps_cumsum[index] \
                  * jnp.where(dps_cumsum[index] > 0, 1, 0),
                  jnp.zeros(len(ks)))
    )
    wss = wss.at[0].set(ws_down_neg)
    wss = wss.at[1].set(ws_down_pos)
    wss = wss.at[2].set(ws_up_neg)
    wss = wss.at[3].set(ws_up_pos)

    # if we picked a subcritical category, its weight needs to be zero to avoid
    # double counting of absorbed gradient contributions
    wss = jnp.where(is_sub_itself, jnp.zeros((4,len(ks))), wss)

    return wss


@jax.jit
def sample_new_primal_path(
    rs_primal, rtot_primal, key
):
    ## sample primal time
    key, subkey = jax.random.split(key)
    xi_tau_primal = jax.random.uniform(subkey)
    dt_primal = -1/rtot_primal * jnp.log(xi_tau_primal)
    ## treat the sampling of the chemical reaction as a decision tree:
    ## first branching: which protein species (1, 2, or 3) is modified
    ## compute probabilities for the first branching
    psa_primal = compute_probabilities__first_branching(rs_primal, rtot_primal)
    ## sample first branch of primal reaction
    key, subkey = jax.random.split(key)
    xi_reacta_primal = jax.random.uniform(subkey)
    indexa_primal = jnp.argmax(xi_reacta_primal < jnp.cumsum(psa_primal))
    ## second branching: is a protein produced or destroyed
    ## compute probabilites for the second branching
    psb_primal = compute_probabilities__second_branching(rs_primal, indexa_primal)
    ## sample second branch of primal reaction
    key, subkey = jax.random.split(key)
    xi_reactb_primal = jax.random.uniform(subkey)
    indexb_primal = jnp.argmax(xi_reactb_primal < jnp.cumsum(psb_primal))
    ## determine reaction from the sample
    index_primal = 2*indexa_primal + indexb_primal
    events_primal = jnp.zeros(len(rs_primal)).at[index_primal].set(1)
    return dt_primal, index_primal, events_primal, \
           psa_primal, psb_primal, \
           indexa_primal, indexb_primal, \
           xi_reacta_primal, xi_reactb_primal, xi_tau_primal


@jax.jit
def sample_new_alternative_path(
    ks, index_primal, indexa_primal, indexb_primal, xi_reactb_primal,
    rs_primal, psa_primal, psb_primal, dpsa_primal, dpsb_primal, key
):
    # draw hierarchical sample
    # 1. alternative path in first branching
    ## compute weights for first branching
    dpsa_cumsum_primal = jnp.cumsum(dpsa_primal, axis=0)
    wssa = compute_weights(ks, indexa_primal, psa_primal, dpsa_cumsum_primal)
    wsa = jnp.sum(wssa, axis=0)
    ## sample one of the alternative jumps for the first branching
    key, subkey = jax.random.split(key)
    xis_reacta_alt = jax.random.uniform(subkey, len(ks))
    jumpa = jnp.argmax(xis_reacta_alt < jnp.cumsum(wssa/wsa, axis=0), axis=0)
    indicesa_alt = indexa_primal + (2*(jumpa//2)-1)
    signsa_alt = 2*(jumpa%2)-1

    # 2. alternative path in second branching
    # 2a. propose new alternative path for second branching
    ## compute weights for second branching
    dpsb_cumsum_primal = jnp.cumsum(dpsb_primal, axis=0)
    wssb = jnp.round(compute_weights(ks, indexb_primal, psb_primal, dpsb_cumsum_primal), 15)
    wsb = jnp.sum(wssb, axis=0)
    ## sample one of the alternative jumps for the second branching
    key, subkey = jax.random.split(key)
    xis_reactb_alt = jax.random.uniform(subkey, len(ks))
    jumpb = jnp.argmax(xis_reactb_alt < jnp.cumsum(wssb/wsb, axis=0), axis=0)
    indicesb_alt = indexb_primal + (2*(jumpb//2)-1)
    signsb_alt = 2*(jumpb%2)-1

    # 2b. continue alternative path from first branching to second branching
    psbva_alt = jax.vmap(
        compute_probabilities__second_branching,
        in_axes=(None, 0))(rs_primal, indicesa_alt)
    indicesbva_alt = jnp.argmax(xi_reactb_primal < jnp.cumsum(psbva_alt, axis=1), axis=1)
    # potentially necessesary to revisit this

    # 2c. pick one of the alternative paths for second branching
    ws_all = wsa + wsb
    key, subkey = jax.random.split(key)
    xi_prune = jax.random.uniform(subkey)

    indices_alt = jnp.where(
        ws_all == 0, \
        index_primal * jnp.ones(len(ks)),
        jnp.where(
            xi_prune < (wsa / ws_all), \
            2*indicesa_alt + indicesbva_alt, \
            2*indexa_primal + indicesb_alt
        )
    )

    signs_alt = jnp.where(
        ws_all == 0, \
        jnp.ones(len(ks)),
        jnp.where(
            xi_prune < (wsa / ws_all), \
            signsa_alt, \
            signsb_alt
        )
    )
    events_alt = jax.nn.one_hot(indices_alt, len(psa_primal)*len(psb_primal))

    return indices_alt, events_alt, ws_all, signs_alt, \
           indicesa_alt, indicesbva_alt, indicesb_alt, wsa, wsb


@jax.jit
def propagate_existing_alternative_path(
    rs_alt_old, rtot_alt_old, xi_tau_primal, xi_reacta_primal, xi_reactb_primal
):
    ## update inter-event time
    dt_alt_old = -1/rtot_alt_old * jnp.log(xi_tau_primal)
    ## compute probabilities for the first branching
    psa_alt_old = compute_probabilities__first_branching(rs_alt_old, rtot_alt_old)
    ## update first branch of primal reaction
    indexa_alt_old = jnp.argmax(xi_reacta_primal < jnp.cumsum(psa_alt_old))
    ## compute probabilites for the second branching
    psb_alt_old = compute_probabilities__second_branching(rs_alt_old, indexa_alt_old)
    ## updatesecond branch of primal reaction
    indexb_alt_old = jnp.argmax(xi_reactb_primal < jnp.cumsum(psb_alt_old))
    ## determine reaction from the sample
    index_alt_old = 2*indexa_alt_old + indexb_alt_old
    events_alt_old = jnp.zeros(len(rs_alt_old)).at[index_alt_old].set(1)
    return dt_alt_old, index_alt_old, events_alt_old


@jax.jit
def single_step(
    ks, t_primal_in, ts_alt_in, \
    N_primal_in, Ns_alt_in, \
    ws_in, signs_in, params_common, key
):
    # 1. the primal path
    ## compute rates
    rs_primal, rtot_primal = common.compute_rates(ks, N_primal_in, params_common)
    ## sample the path
    key, subkey = jax.random.split(key)
    dt_primal, index_primal, events_primal, psa_primal, psb_primal, \
        indexa_primal, indexb_primal, xi_reacta_primal, xi_reactb_primal, xi_tau_primal = \
        sample_new_primal_path(rs_primal, rtot_primal, subkey)
    stochiometric_matrix = jnp.array([[1,-1,0, 0,0, 0], \
                                      [0, 0,1,-1,0, 0], \
                                      [0, 0,0, 0,1,-1]])
    ## update the primal path
    dN_primal = jnp.dot(stochiometric_matrix, events_primal)
    N_primal_out = N_primal_in + dN_primal
    t_primal_out = t_primal_in + dt_primal

    # 2a. propose a new alternative path
    ## compute gradients of rates
    drs_primal, drtot_primal = common.compute_grad_rates_k(ks, N_primal_in, params_common)
    ## compute gradient of probabilities for the first branching
    dpsa_primal = compute_grad_probabilities__first_branching(\
        rs_primal, rtot_primal, drs_primal, drtot_primal
    )
    ## compute gradient of probabilites for the second branching
    dpsb_primal = compute_grad_probabilities__second_branching(\
        rs_primal, drs_primal, indexa_primal
    )
    ## sample new alternative path
    key, subkey = jax.random.split(key)
    indices_alt_new, events_alt_new, ws_new, signs_new, \
        indicesa_alt, indicesbva_alt, indicesb_alt, wsa, wsb = \
        sample_new_alternative_path(
        ks, index_primal, indexa_primal, indexb_primal, xi_reactb_primal,
        rs_primal, psa_primal, psb_primal, dpsa_primal, dpsb_primal, subkey
    )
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
        in_axes=(0, 0, None, None, None)
    )(rss_alt_old, rstot_alt_old, xi_tau_primal, xi_reacta_primal, xi_reactb_primal)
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
    signs_out = jnp.where(
        ws_out == 0, \
        jnp.ones(len(ks)), \
        jnp.where(
            (xi_prune < (ws_new / ws_out)), \
            signs_new,
            signs_in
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
    return t_primal_out, ts_alt_out, \
           N_primal_out, Ns_alt_out, \
           ws_out, signs_out, rtot_primal, drtot_primal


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
    signs   = jnp.full((n_eval, n_params), jnp.nan)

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

        # keep "previous" state for <= semantics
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
    # contributions to the gradient of the molecule number
    p1 = jnp.einsum(
        'rsk,rski->sik', wss*signss, Nss_eval_alt
    )/N_runs
    p2 = jnp.einsum(
        'rsk,rsi->sik', wss*signss, Nss_eval_primal
    )/N_runs
    p3 = jnp.einsum(
        'rsk,rsi->sik', timescoress, (Nss_eval_primal-Ns_avg_eval)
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


@partial(jax.jit, static_argnames=['N_runs', 'lr', 'params_common'])
def optimize_via_sdg(
    kslog_init, ts_eval, N_init, Ns_eval_ref_avg, N_runs, params_common,
    lr, N_steps, key
):
    # compute initial gradient (log-space) once to calibrate learning rates
    key, subkey = jax.random.split(key)
    k0 = jnp.exp(kslog_init)
    mse0, dmse0 = compute_mse_and_grad(
        k0, ts_eval, N_init, Ns_eval_ref_avg, N_runs, params_common, subkey
    )
    mse_upper_threshold = jnp.max(jnp.array([2.0*mse0, 10.]))
    g0_log_init = k0[0] * dmse0[0]
    g1_log_init = k0[1] * dmse0[1]
    lr_eff = lr / jnp.sqrt(g0_log_init**2 + g1_log_init**2)

    # array to store the last mses and parameters
    window_size = 50
    last_kslogs = jnp.full((window_size, len(k0)), jnp.nan)
    last_kslogs = last_kslogs.at[-1].set(kslog_init)
    last_mses = jnp.full(window_size, jnp.nan)
    last_mses = last_mses.at[-1].set(mse0)

    def compute_snr(last_mses):
        # evaluate slope along the sliding window
        zs = jnp.log(last_mses)
        xs = jnp.arange(0,window_size)
        diffz = zs[:,None] - zs[None,:]
        diffx = xs[:,None] - xs[None,:]
        finite = jnp.isfinite(zs)
        contributing = (diffx > 0) & (finite[:, None] & finite[None, :])
        slopes = jnp.where(contributing, diffz / diffx, jnp.nan)
        median_slope = jnp.nanmedian(slopes)
        # evaluate noise
        median_absolut_deviation = jnp.median(jnp.abs(zs-jnp.median(zs)))
        sigma = 1.4826 * median_absolut_deviation
        # evaluate signal-to-noise
        snr = -median_slope/sigma
        return snr

    def cond_func(carry):
        i, last_kslogs, last_mses, number_of_snr_violations, key = carry
        return (number_of_snr_violations <= 3) \
                & (i < N_steps) & (jnp.nanmax(last_mses) < mse_upper_threshold)

    def body_func(carry):
        i, last_kslogs, last_mses, number_of_snr_violations, key = carry

        key, subkey = jax.random.split(key)
        kslog = last_kslogs[-1]
        jax.debug.print('kslog: {kslog}', kslog=kslog)
        k = jnp.exp(kslog)

        mse, dmse = compute_mse_and_grad(
            k, ts_eval, N_init, Ns_eval_ref_avg, N_runs, params_common, subkey
        )
        dmse = jnp.where(jnp.abs(dmse) < 100, dmse, jnp.sign(dmse)*100)

        g0_log = k[0] * dmse[0]
        g1_log = k[1] * dmse[1]

        # plain SGD with calibrated step sizes
        kslog = kslog.at[0].set(kslog[0] - lr_eff * g0_log)
        kslog = kslog.at[1].set(kslog[1] - lr_eff * g1_log)

        last_mses = last_mses.at[0:-1].set(last_mses[1:])
        last_mses = last_mses.at[-1].set(mse)
        last_kslogs = last_kslogs.at[0:-1].set(last_kslogs[1:])
        last_kslogs = last_kslogs.at[-1].set(kslog)

        snr = compute_snr(last_mses)
        number_of_snr_violations = jnp.where((snr < 0.01) & (i > window_size),
                                             number_of_snr_violations+1,
                                             number_of_snr_violations)

        jax.lax.cond(
            (i % 1) == 0,
            lambda _: jax.debug.print("step {i}; mse={mse}; dmse={dmse}, ks={ks}; snr={snr}",
                                      i=i, mse=mse, dmse=dmse, ks=jnp.exp(kslog), snr=snr),
            lambda _: None,
            operand=None
        )

        return (i+1, last_kslogs, last_mses, number_of_snr_violations, key)

    init_carry = (1, last_kslogs, last_mses, 0, key)
    jax.debug.print("step 1; mse={mse}; dmse={dmse}, ks={ks}",
                    mse=mse0, dmse=dmse0, ks=jnp.exp(kslog_init))
    # perform the optimization
    n_steps, last_kslogs, last_mses, _, _ = \
        jax.lax.while_loop(cond_func, body_func, init_carry)
    # find the minimum mse (best fit) within the sliding window
    i = jnp.argmin(last_mses)
    kslog_final = last_kslogs[i]
    jax.debug.print('step final; mse={mse}; ks={ks}',
                    mse=last_mses[i], ks=jnp.exp(kslog_final))
    return n_steps, kslog_final, last_mses[i]
