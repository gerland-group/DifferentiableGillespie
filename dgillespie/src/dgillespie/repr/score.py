#!/bin/env python3

from functools import partial
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import dgillespie.repr.common as common

@jax.jit
def single_step(ks, N, dN_init, params_common, use_timescore, key):
    # compute rates
    rs, rtot = common.compute_rates(ks, N, params_common)
    # compute gradients of the rates wrt the parameters ks
    delrs_delk, delrtot_delk = common.compute_grad_rates_k(ks, N, params_common)
    # compute gradients of the rates wrt the molecule number
    delrs_delN, delrtot_delN = common.compute_grad_rates_N(ks, N, params_common)
    # compute total derivative of rates wrt the parameters ks
    dN_init_used = jnp.where(~jnp.isnan(dN_init), dN_init, jnp.zeros((len(N), len(ks))))
    drsdk = delrs_delk + jnp.einsum('rm,mk->rk', delrs_delN, dN_init_used)
    drtotdk = delrtot_delk + jnp.einsum('m,mk->k', delrtot_delN, dN_init_used)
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
    # evaluate molecule score
    dscoretraj = drsdk[index]/rs[index] - drtotdk/rtot
    # evaluate time score (score due to time stochasticity) if respective flag is true
    def compute_dscoretime():
        dscoretime = (1.0/rtot - dt) * drtotdk
        return dscoretime
    dscoretime = jax.lax.cond(
        use_timescore, compute_dscoretime, lambda: jnp.zeros_like(dscoretraj)
    )
    return dt, dN, dscoretraj+dscoretime


@partial(jax.jit, static_argnames=["Ns_steps"])
def multiple_step__nsteps_given_steps(
    ks, Ns_steps, N_init, dN_init, params_common, use_timescore, key
):
    key, subkey = jax.random.split(key)
    Ns_steps_arr = jnp.array(Ns_steps, dtype=jnp.int32)
    n_save = len(Ns_steps)
    last_step = int(Ns_steps[-1])

    # outputs
    ts = jnp.zeros((n_save,))
    Ns = jnp.zeros((n_save,) + N_init.shape)
    scores = jnp.zeros((n_save,) + ks.shape)

    def body(carry):
        i, t, N, score, key, ts, Ns, scores = carry

        # ---- save if requested ----
        mask = (Ns_steps_arr == i)                # (n_save,)
        ts = jnp.where(mask, t, ts)
        Ns = jnp.where(mask[:, None], N[None, :], Ns)
        scores = jnp.where(mask[:, None], score[None, :], scores)

        # ---- always perform step ----
        key, subkey = jax.random.split(key)
        dt, dN, dscore = single_step(ks, N, dN_init, params_common, use_timescore, subkey)

        return i + 1, t + dt, N + dN, score+dscore, key, ts, Ns, scores

    def cond(carry):
        i, *_ = carry
        return i <= last_step

    init = (0, 0.0, N_init, jnp.zeros(len(ks)), key, ts, Ns, scores)
    _, _, _, _, _, ts, Ns, scores = jax.lax.while_loop(cond, body, init)
    return ts, Ns, scores


@jax.jit
def multiple_steps__times(
    ks, ts_eval, N_init, dN_init, params_common, use_timescore, key
):
    n_eval = ts_eval.shape[0]
    n_species = N_init.shape[0]
    n_params = len(ks)
    t_eval_max = ts_eval[-1]

    def cond_func(state):
        i, t, N, score, ts, Ns, scores, crossed, key = state
        return t < t_eval_max

    def body_func(state):
        i, t_old, N_old, score_old, ts, Ns, scores, crossed, key = state

        key, subkey = jax.random.split(key)
        dt, dN, dscore = single_step(ks, N_old, dN_init, params_common, use_timescore, subkey)

        t_new = t_old + dt
        N_new = N_old + dN
        score_new = score_old + dscore

        # check whether the new output must be written to the array
        just_crossed = (~crossed) & (t_new > ts_eval)
        ts = jnp.where(just_crossed, t_old, ts)
        Ns = jnp.where(just_crossed.reshape((n_eval, 1)), N_old, Ns)
        scores = jnp.where(just_crossed.reshape((n_eval, 1)), score_new, scores)
        crossed = crossed | (t_new > ts_eval)

        return (i+1, t_new, N_new, score_new, ts, Ns, scores, crossed, key)

    # arrays for the outputs
    ts = jnp.full((n_eval,), jnp.nan)
    Ns = jnp.full((n_eval, n_species), jnp.nan)
    scores = jnp.full((n_eval, n_params), jnp.nan)
    crossed = jnp.zeros((n_eval,), dtype=bool)

    # run simulation
    key, subkey = jax.random.split(key)
    init_state = (0, jnp.array(0.0), N_init, jnp.zeros(n_params),
                  ts, Ns, scores, crossed, subkey)
    _, _, _, _, ts, Ns, scores, _, _ = jax.lax.while_loop(
        cond_func, body_func, init_state
    )

    return ts, Ns, scores


@partial(jax.jit, static_argnames=['N_runs'])
def compute_mse_and_grad(
    ks, ts_eval, N_init, Ns_eval_ref_avg, N_runs, params_common, use_timescore, key
):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)
    dN_init = jnp.zeros(len(ks))
    _, Nss_eval, scoress_eval = jax.vmap(
        multiple_steps__times,
        in_axes=(None, None, None, None, None, None, 0)
    )(
        ks, ts_eval, N_init, dN_init, params_common, use_timescore, subkeys
    )
    Ns_avg_eval = jnp.mean(Nss_eval, axis=0)
    Ns_avglo_eval = common.leave_out_mean(Nss_eval, Ns_avg_eval, axis=0)
    Ns_avg_eval = jnp.where(Ns_avg_eval == 0, 1e-25, Ns_avg_eval)
    dNs_avg_eval = jnp.einsum('rsk,rsi->sik', scoress_eval, (Nss_eval - Ns_avglo_eval))/N_runs
    n_eval = len(ts_eval)
    n_species = len(N_init)
    mse = jnp.mean( (jnp.log(Ns_avg_eval) - jnp.log(Ns_eval_ref_avg))**2)
    dmse = jnp.einsum(
        'si,sik->k', \
        2* (jnp.log(Ns_avg_eval) - jnp.log(Ns_eval_ref_avg)) / Ns_avg_eval,
        dNs_avg_eval
    )/(n_eval * n_species)
    return mse, dmse


@partial(jax.jit, static_argnames=['N_runs', 'lr', 'params_common'])
def optimize_via_sdg(
    kslog_init, ts_eval, N_init, Ns_eval_ref_avg, N_runs, params_common, use_timescore,
    lr, N_steps, key
):
    # compute initial gradient (log-space) once to calibrate learning rates
    key, subkey = jax.random.split(key)
    k0 = jnp.exp(kslog_init)
    mse0, dmse0 = compute_mse_and_grad(
        k0, ts_eval, N_init, Ns_eval_ref_avg, N_runs, params_common, use_timescore,
        subkey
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
        # evaluate slope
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
            k, ts_eval, N_init, Ns_eval_ref_avg, N_runs, params_common, use_timescore, subkey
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
    n_steps, last_kslogs, last_mses, _, _ = jax.lax.while_loop(cond_func, body_func, init_carry)
    i = jnp.argmin(last_mses)
    kslog_final = last_kslogs[i]
    jax.debug.print('step final; mse={mse}; ks={ks}',
                    mse=last_mses[i], ks=jnp.exp(kslog_final))
    return n_steps, kslog_final, last_mses[i]


@partial(jax.jit, static_argnames=['N_runs', 'lr', 'params_common', 'N_steps'])
def optimize_via_sdg__full_output(
    kslog_init, ts_eval, N_init, Ns_eval_ref_avg, N_runs, params_common, use_timescore,
    lr, N_steps, key
):
    # compute initial gradient (log-space) once to calibrate learning rates
    key, subkey = jax.random.split(key)
    k0 = jnp.exp(kslog_init)
    mse0, dmse0 = compute_mse_and_grad(
        k0, ts_eval, N_init, Ns_eval_ref_avg, N_runs, params_common, use_timescore,
        subkey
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
    all_kslogs = jnp.full((N_steps, len(k0)), jnp.nan)
    all_kslogs = all_kslogs.at[0].set(kslog_init)
    all_mses = jnp.full(N_steps, jnp.nan)
    all_mses = all_mses.at[0].set(mse0)
    all_dmses = jnp.full((N_steps, len(k0)), jnp.nan)
    all_dmses = all_dmses.at[0].set(dmse0)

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
        i, last_kslogs, last_mses, _, _, _, number_of_snr_violations, key = carry
        return (number_of_snr_violations <= 3) \
                & (i < N_steps) & (jnp.nanmax(last_mses) < mse_upper_threshold)

    def body_func(carry):
        i, last_kslogs, last_mses, all_kslogs, all_mses, all_dmses, number_of_snr_violations, key = carry

        key, subkey = jax.random.split(key)
        kslog = last_kslogs[-1]
        jax.debug.print('kslog: {kslog}', kslog=kslog)
        k = jnp.exp(kslog)

        mse, dmse = compute_mse_and_grad(
            k, ts_eval, N_init, Ns_eval_ref_avg, N_runs, params_common, use_timescore, subkey
        )

        g0_log = k[0] * dmse[0]
        g1_log = k[1] * dmse[1]

        # plain SGD with calibrated step sizes
        kslog = kslog.at[0].set(kslog[0] - lr_eff * g0_log)
        kslog = kslog.at[1].set(kslog[1] - lr_eff * g1_log)

        last_mses = last_mses.at[0:-1].set(last_mses[1:])
        last_mses = last_mses.at[-1].set(mse)
        all_mses = all_mses.at[i].set(mse)
        last_kslogs = last_kslogs.at[0:-1].set(last_kslogs[1:])
        last_kslogs = last_kslogs.at[-1].set(kslog)
        all_kslogs = all_kslogs.at[i].set(kslog)
        all_dmses = all_dmses.at[i].set(dmse)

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

        return (i+1, last_kslogs, last_mses, all_kslogs, all_mses, all_dmses, number_of_snr_violations, key)

    init_carry = (1, last_kslogs, last_mses, all_kslogs, all_mses, all_dmses, 0, key)
    jax.debug.print("step 1; mse={mse}; dmse={dmse}, ks={ks}",
                    mse=mse0, dmse=dmse0, ks=jnp.exp(kslog_init))
    n_steps, last_kslogs, last_mses, all_kslogs, all_mses, all_dmses, _, _ = \
        jax.lax.while_loop(cond_func, body_func, init_carry)
    i = jnp.argmin(last_mses)
    kslog_final = last_kslogs[i]
    jax.debug.print('step final; mse={mse}; ks={ks}',
                    mse=last_mses[i], ks=jnp.exp(kslog_final))
    return n_steps, kslog_final, last_mses[i], all_kslogs, all_mses, all_dmses