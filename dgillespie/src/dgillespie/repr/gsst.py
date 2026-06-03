#!/bin/env python3

from functools import partial
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from dgillespie.repr.common import compute_rates

@jax.jit
def single_step(
    ks, N, params_common, params_gsst, key
):
    tau_mol, tau_time, use_soft, incl_timecontrib = params_gsst
    # compute rates
    rs, rtot = compute_rates(ks, N, params_common)
    # sample time
    key, subkey = jax.random.split(key)
    dt = -1/rtot * jnp.log(jax.random.uniform(subkey))
    # compute log probabilities
    log_probs = jnp.log(rs) - jnp.log(rtot)
    # sample reaction
    key, subkey = jax.random.split(key)
    gumbels = jax.random.gumbel(subkey, shape=(6,))
    events_soft = jax.nn.softmax((log_probs+gumbels)/tau_mol)
    index = jnp.argmax(log_probs+gumbels)
    events_hard = jnp.zeros_like(log_probs, dtype=int).at[index].set(1)
    events_eff = events_soft - jax.lax.stop_gradient(events_soft) + jax.lax.stop_gradient(events_hard)
    # update copy numbers
    stochiometric_matrix = jnp.array([[1,-1,0,0,0,0], \
                                      [0,0,1,-1,0,0], \
                                      [0,0,0,0,1,-1]])
    dN = jnp.where(use_soft, jnp.dot(stochiometric_matrix, events_soft), \
                   jnp.dot(stochiometric_matrix, events_eff))
    return dt, dN


@partial(jax.jit, static_argnames=["Ns_steps"])
def multiple_step__nsteps_given_steps(
    ks, Ns_steps, N_init, params_common, params_gsst, key
):
    key, subkey = jax.random.split(key)
    Ns_steps_arr = jnp.array(Ns_steps, dtype=jnp.int32)
    n_save = len(Ns_steps)
    last_step = int(Ns_steps[-1])

    # array to save the outputs
    ts = jnp.zeros((n_save,), dtype=jnp.float32)
    Ns = jnp.zeros((n_save,) + N_init.shape, dtype=N_init.dtype)

    def body(carry):
        i, t, N, key, ts, Ns = carry

        # save if index i reaches the evaluation point
        mask = (Ns_steps_arr == i)                # (n_save,)
        ts = jnp.where(mask, t, ts)
        Ns = jnp.where(mask[:, None], N[None, :], Ns)

        # perform updat
        key, subkey = jax.random.split(key)
        dt, dN = single_step(ks, N, params_common, params_gsst, subkey)

        return i + 1, t + dt, N + dN, key, ts, Ns

    def cond(carry):
        i, *_ = carry
        return i <= last_step

    init = (0, 0.0, N_init, key, ts, Ns)
    _, _, _, _, ts, Ns = jax.lax.while_loop(cond, body, init)
    return ts, Ns


@jax.jit
def multiple_steps__times(
    ks, ts_eval, N_init, params_common, params_gsst, key
):
    tau_mol, tau_time, use_soft, incl_timecontrib = params_gsst
    n_eval = ts_eval.shape[0]
    n_species = N_init.shape[0]
    t_eval_max = ts_eval[-1]

    # arrays for the effective copy numbers and times
    # i.e., hard mask in forward pass, soft mask in backward pass
    ts_eff = jnp.zeros((n_eval,))
    Ns_eff = jnp.zeros((n_eval, n_species))

    # arrays for the hard copy numbers and times
    #ts_hard = jnp.full((n_eval,), jnp.nan)
    ts_hard = jnp.zeros((n_eval,))
    #Ns_hard = jnp.full((n_eval, n_species), jnp.nan)
    Ns_hard = jnp.zeros((n_eval, n_species))
    crossed = jnp.zeros((n_eval,), dtype=bool)

    def cond_func(state):
        i, t, N, ts_eff, Ns_eff, ts_hard, Ns_hard, crossed, key = state
        return t < t_eval_max

    def body_func(state):
        i, t, N, ts_eff, Ns_eff, ts_hard, Ns_hard, crossed, key = state

        key, subkey = jax.random.split(key)
        dt, dN = single_step(ks, N, params_common, params_gsst, subkey)

        t_new = t + dt
        N_new = N + dN

        # masks for the time-stochasticity
        ws_soft = jax.nn.sigmoid(-(t_new - ts_eval) / tau_time)  # shape (n_eval,)
        ws_hard = (t_new <= ts_eval).astype(ws_soft.dtype)
        ws_eff = ws_soft - jax.lax.stop_gradient(ws_soft) + jax.lax.stop_gradient(ws_hard)

        # evaluate soft update
        ts_eff = ts_eff + dt * ws_eff
        Ns_eff = Ns_eff + ws_eff[:,None] * dN

        # evaluate hard update
        just_crossed = (~crossed) & (t_new > ts_eval)
        ts_hard = jnp.where(just_crossed, t_new, ts_hard)
        Ns_hard = jnp.where(just_crossed.reshape((n_eval,) + (1,) * N_init.ndim), N_new, Ns_hard)
        crossed = crossed | (t_new > ts_eval)

        return (i + 1, t_new, N_new, ts_eff, Ns_eff, ts_hard, Ns_hard, crossed, key)

    # run the simulation
    key, subkey = jax.random.split(key)
    init_state = (0, jnp.array(0.0), N_init, ts_eff, Ns_eff, ts_hard, Ns_hard, crossed, subkey)
    _, _, _, ts_eff, Ns_eff, ts_hard, Ns_hard, _, _ = jax.lax.while_loop(
        cond_func, body_func, init_state
    )

    # extract times and copy numbers
    ts_final = jnp.where(incl_timecontrib, ts_eff, ts_hard)
    Ns_final = jnp.where(
        incl_timecontrib,
        N_init + Ns_eff,
        Ns_hard,
    )

    return ts_final, Ns_final


@jax.jit
def multiple_steps__times___return_all(
    ks, ts_eval, N_init, params_common, params_gsst, key
):
    tau_mol, tau_time, use_soft, incl_timecontrib = params_gsst
    n_eval = ts_eval.shape[0]
    n_species = N_init.shape[0]
    t_eval_max = ts_eval[-1]

    # arrays for the effective copy numbers and times
    # i.e., hard mask in forward pass, soft mask in backward pass
    ts_soft = jnp.zeros((n_eval,))
    Ns_soft = jnp.zeros((n_eval, n_species))

    # arrays for the hard copy numbers and times
    ts_hard = jnp.zeros((n_eval,))
    Ns_hard = jnp.zeros((n_eval, n_species))
    pss = jnp.zeros((n_eval, 6))

    crossed = jnp.zeros((n_eval,), dtype=bool)

    def cond_func(state):
        i, t, N, ts_soft, Ns_soft, ts_hard, Ns_hard, pss, crossed, key = state
        return t < t_eval_max

    def body_func(state):
        i, t, N, ts_soft, Ns_soft, ts_hard, Ns_hard, pss, crossed, key = state

        key, subkey = jax.random.split(key)
        rs, rtot = compute_rates(ks, N, params_common)
        ps = rs/rtot
        dt, dN = single_step(ks, N, params_common, params_gsst, subkey)

        t_new = t + dt
        N_new = N + dN

        # masks for the time-stochasticity
        ws_soft = jax.nn.sigmoid(-(t_new - ts_eval) / tau_time)  # shape (n_eval,)
        ws_hard = (t_new <= ts_eval).astype(ws_soft.dtype)
        ws_eff = ws_soft - jax.lax.stop_gradient(ws_soft) + jax.lax.stop_gradient(ws_hard)

        # evaluate soft update
        ts_soft = ts_soft + dt * ws_eff
        # N_soft = N_soft + (w_eff.reshape((n_eval,) + (1,) * N_init.ndim) * dN)
        Ns_soft = Ns_soft + ws_eff[:,None] * dN

        # evaluate hard update
        just_crossed = (~crossed) & (t_new > ts_eval)
        ts_hard = jnp.where(just_crossed, t_new, ts_hard)
        Ns_hard = jnp.where(just_crossed.reshape((n_eval,) + (1,) * N_init.ndim), N_new, Ns_hard)
        pss = jnp.where(just_crossed.reshape((n_eval, 1)), ps, pss)
        crossed = crossed | (t_new > ts_eval)

        return (i + 1, t_new, N_new, ts_soft, Ns_soft, ts_hard, Ns_hard, pss, crossed, key)

    key, subkey = jax.random.split(key)
    init_state = (0, jnp.array(0.0), N_init, ts_soft, Ns_soft, ts_hard, Ns_hard, pss, crossed, subkey)
    n_steps, _, _, ts_soft, Ns_soft, ts_hard, Ns_hard, pss, _, _ = jax.lax.while_loop(
        cond_func, body_func, init_state
    )
    # return times and copy numbers
    ts_final = jnp.where(incl_timecontrib, ts_soft, ts_hard)
    Ns_final = jnp.where(
        incl_timecontrib,
        N_init + Ns_soft,
        Ns_hard,
    )

    return ts_final, Ns_final, n_steps, pss


@partial(jax.jit, static_argnames=['N_runs'])
def compute_mse(
    ks, ts_eval, N_init, Ns_eval_ref_avg, N_runs, params_common, params_gsst, key
):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)
    _ , Nss_eval = jax.vmap(
        multiple_steps__times,
        in_axes=(None, None, None, None, None, 0)
    )(
        ks, ts_eval, N_init, params_common, params_gsst, subkeys
    )
    Ns_avg_eval = jnp.mean(Nss_eval, axis=0)
    Ns_avg_eval = jnp.where(Ns_avg_eval == 0, 1e-20, Ns_avg_eval)
    mse = jnp.mean( (jnp.log(Ns_avg_eval) - jnp.log(Ns_eval_ref_avg))**2)
    return mse


@partial(jax.jit, static_argnames=['N_runs', 'params_common'])
def compute_mse_and_grad(
    ks, ts_eval, N_init, Ns_eval_ref_avg, N_runs, params_common, params_gsst, key
):
    key, subkey = jax.random.split(key)
    mse = compute_mse(
        ks, ts_eval, N_init, Ns_eval_ref_avg, N_runs, params_common, params_gsst, subkey
    )
    dmse = jax.jacfwd(
        compute_mse,
        argnums=0
    )(
        ks, ts_eval, N_init, Ns_eval_ref_avg, N_runs, params_common, params_gsst, subkey
    )
    return mse, dmse


@partial(jax.jit, static_argnames=['N_runs', 'lr', 'params_common', 'params_gsst'])
def optimize_via_sdg(
    kslog_init, ts_eval, N_init, Ns_eval_ref_avg, N_runs, params_common, params_gsst,
    lr, N_steps, key
):
    # compute initial gradient (log-space) once to calibrate learning rates
    key, subkey = jax.random.split(key)
    k0 = jnp.exp(kslog_init)
    mse0, dmse0 = compute_mse_and_grad(
        k0, ts_eval, N_init, Ns_eval_ref_avg, N_runs, params_common, params_gsst,
        subkey
    )
    mse_upper_threshold = jnp.max(jnp.array([2.0*mse0, 10.]))
    g0_log_init = k0[0] * dmse0[0]
    g1_log_init = k0[1] * dmse0[1]
    lr_eff = lr / jnp.sqrt(g0_log_init**2 + g1_log_init**2)

    # array to store the last mses and parameters
    window_size = 50
    last_kslogs = jnp.full((window_size, len(k0)), jnp.nan, dtype=float)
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
            k, ts_eval, N_init, Ns_eval_ref_avg, N_runs, params_common, params_gsst,
            subkey
        )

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


@partial(jax.jit, static_argnames=['N_runs', 'lr', 'N_steps', 'params_common', 'params_gsst'])
def optimize_via_sdg__full_output(
    kslog_init, ts_eval, N_init, Ns_eval_ref_avg, N_runs, params_common, params_gsst,
    lr, N_steps, key
):
    # compute initial gradient (log-space) once to calibrate learning rates
    key, subkey = jax.random.split(key)
    k0 = jnp.exp(kslog_init)
    mse0, dmse0 = compute_mse_and_grad(
        k0, ts_eval, N_init, Ns_eval_ref_avg, N_runs, params_common, params_gsst,
        subkey
    )
    mse_upper_threshold = jnp.max(jnp.array([2.0*mse0, 10.]))

    g0_log_init = k0[0] * dmse0[0]
    g1_log_init = k0[1] * dmse0[1]
    lr_eff = lr / jnp.sqrt(g0_log_init**2 + g1_log_init**2)

    # array to store the last mses and parameters
    window_size = 50
    last_kslogs = jnp.full((window_size, len(k0)), jnp.nan, dtype=float)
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
        i, _, last_mses, _, _, _, number_of_snr_violations, key = carry
        return (number_of_snr_violations <= 3) \
                & (i < N_steps) & (jnp.nanmax(last_mses) < mse_upper_threshold)

    def body_func(carry):
        i, last_kslogs, last_mses, all_kslogs, all_mses, all_dmses, \
            number_of_snr_violations, key = carry

        key, subkey = jax.random.split(key)
        kslog = last_kslogs[-1]
        jax.debug.print('kslog: {kslog}', kslog=kslog)
        k = jnp.exp(kslog)

        mse, dmse = compute_mse_and_grad(
            k, ts_eval, N_init, Ns_eval_ref_avg, N_runs, params_common, params_gsst,
            subkey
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
