#!/bin/env python3

from functools import partial
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp

import dgillespie.bima.common as common


@jax.jit
def single_step(
    k, N, params_common, params_gsst, key
):
    tau_mol, tau_time, use_soft, incl_timecontrib = params_gsst
    # compute rates
    rs, rtot = common.compute_rates(k, N, params_common)
    # sample time
    key, subkey = jax.random.split(key)
    dt = - 1/rtot * jnp.log(jax.random.uniform(subkey))
    # compute log probabilities
    log_probs = jnp.log(rs) - jnp.log(rtot)
    # sample reaction
    key, subkey = jax.random.split(key)
    gumbels = jax.random.gumbel(subkey, shape=(2,))
    events_soft = jax.nn.softmax((log_probs+gumbels)/tau_mol)
    index = jnp.argmax(log_probs+gumbels)
    events_hard = jnp.zeros_like(log_probs, dtype=int).at[index].set(1)
    # straight-through estimator: hard sample in the primal pass, soft sample in autodiff
    events_eff = events_soft - jax.lax.stop_gradient(events_soft) + jax.lax.stop_gradient(events_hard)
    # update copy numbers
    dN = jnp.where(use_soft, events_soft[0]-events_soft[1], events_eff[0]-events_eff[1])
    return dt, dN


def sample_initial_molecule_number(
    k, params_common, params_gsst, key
):
    tau_mol, tau_time, use_soft, incl_timecontrib = params_gsst

    # compute the steady state distribution
    W, dW = common.construct_Wmatrix(k, params_common)
    ps = common.compute_molecule_number_distribution_steady_state_exact(
        k, W, dW
    )
    log_probs = jnp.log(ps)

    # sample the molecule number
    key, subkey = jax.random.split(key)
    gumbels = jax.random.gumbel(subkey, shape=len(ps))
    events_soft = jax.nn.softmax((log_probs+gumbels)/tau_mol)
    index = jnp.argmax(log_probs+gumbels)
    events_hard = jnp.zeros_like(log_probs, dtype=int).at[index].set(1)
    events_eff = events_soft - jax.lax.stop_gradient(events_soft) + jax.lax.stop_gradient(events_hard)
    index_eff = jnp.sum(jnp.arange(len(ps)) * events_eff)

    return index_eff


@partial(jax.jit, static_argnames=["N_steps"])
def multiple_steps__nsteps(
    k, N_steps, N_init, params_common, params_gsst, key
):
    # function to perform the loop
    def scan_function(carry, state):
        t, N, key = carry
        key, subkey = jax.random.split(key)
        dt, dN = single_step(k, N, params_common, params_gsst, subkey)
        N += dN
        t += dt
        return (t, N, key), (t, N, dN)

    # perform the Gillespie simulation for N_steps
    _, states = jax.lax.scan(scan_function, \
                             init=(0., N_init, key), \
                             length=N_steps)
    # extract times and molecule numbers
    ts = jnp.concatenate([jnp.array([0.]), states[0]])
    Ns = jnp.concatenate([jnp.array([N_init]), states[1]])
    t_final = ts[-1]
    N_final = Ns[-1]

    return t_final, N_final, ts, Ns


@partial(jax.jit, static_argnames=["Ns_steps", "params_common"])
def multiple_steps__nsteps_given_steps__sample_Ninit(
    k, Ns_steps, params_common, params_gsst, key
):
    def scan_function(carry, state):
        t, N, key = carry
        key, subkey = jax.random.split(key)
        dt, dN = single_step(k, N, params_common, params_gsst, subkey)
        N += dN
        t += dt
        return (t, N, key), (t, N)

    # sample the initial copy numbers
    key, subkey = jax.random.split(key)
    N_init = sample_initial_molecule_number(k, params_common, params_gsst, subkey)

    # perform the Gillespie simulation for N_steps
    key, subkey = jax.random.split(key)
    _, states = jax.lax.scan(scan_function, \
                             init=(0., N_init, subkey), \
                             length=Ns_steps[-1])

    # extract times and molecule number
    ts = jnp.concatenate([jnp.array([0.]), states[0]])
    Ns = jnp.concatenate([jnp.array([N_init]), states[1]])
    N0Xs = jnp.concatenate([jnp.array([N_init]), Ns[1:]-Ns[0:-1]]) # N0 and Delta Ns

    # obtain the state at the desired steps
    ts_eval = ts[jnp.array(Ns_steps)]
    Ns_eval = Ns[jnp.array(Ns_steps)]

    return ts_eval, Ns_eval, N0Xs


@partial(jax.jit, static_argnames=["params_common"])
def multiple_steps__times(
    k, ts_eval, N_init, params_common, params_gsst, key
):
    tau_mol, tau_time, use_soft, incl_timecontrib = params_gsst
    n_eval = ts_eval.shape[0]
    t_eval_max = ts_eval[-1]

    # arrays for the "effectively"-masked copy numbers and times
    # i.e., hard-mask in fwd-pass, but soft-mask in backward pass
    # to account for time-stochasticity
    ts_eff = jnp.zeros((n_eval,))
    Ns_eff = jnp.zeros((n_eval,))

    # arrays for the hard-masked copy number and times
    # (not accounting for time-stochasticity)
    ts_hard = jnp.zeros((n_eval,))
    Ns_hard = jnp.zeros((n_eval,))
    crossed = jnp.zeros((n_eval,), dtype=bool)

    def cond_func(state):
        i, t, N, ts_eff, Ns_eff, ts_hard, Ns_hard, crossed, key = state
        return t < t_eval_max

    def body_func(state):
        i, t, N, ts_eff, Ns_eff, ts_hard, Ns_hard, crossed, key = state

        key, subkey = jax.random.split(key)
        dt, dN = single_step(k, N, params_common, params_gsst, subkey)

        t_new = t + dt
        N_new = N + dN

        # masks for the time-stochasticity
        ws_soft = jax.nn.sigmoid((ts_eval - t_new) / tau_time)
        ws_hard = (t_new <= ts_eval).astype(ws_soft.dtype)
        ws_eff = ws_soft - jax.lax.stop_gradient(ws_soft) + jax.lax.stop_gradient(ws_hard)

        # eff uses soft mask in the backward pass, but hard mask in the forward pass
        ts_eff = ts_eff + dt * ws_eff
        Ns_eff = Ns_eff + dN * ws_eff

        just_crossed = (~crossed) & (t_new > ts_eval)
        ts_hard = jnp.where(just_crossed, t_new, ts_hard)
        Ns_hard = jnp.where(just_crossed, N_new, Ns_hard)
        crossed = crossed | (t_new > ts_eval)

        return (i+1, t_new, N_new, ts_eff, Ns_eff, ts_hard, Ns_hard, crossed, subkey)

    # run the simulation
    key, subkey = jax.random.split(key)
    init_state = (0, jnp.array(0.), N_init, \
                  ts_eff, Ns_eff, ts_hard, Ns_hard, \
                  crossed, key)
    N_steps, _, _, ts_eff, Ns_eff, ts_hard, Ns_hard, _, _ = jax.lax.while_loop(
        cond_func, body_func, init_state
    )
    ts_final = jnp.where(incl_timecontrib, ts_eff, ts_hard)
    Ns_final = jnp.where(incl_timecontrib, N_init+Ns_eff, Ns_hard)

    return ts_final, Ns_final, N_steps


@partial(jax.jit, static_argnames=["params_common"])
def multiple_steps__times__sample_Ninit(
    k, ts_eval, params_common, params_gsst, key
):
    tau_mol, tau_time, use_soft, incl_timecontrib = params_gsst
    n_eval = ts_eval.shape[0]
    t_eval_max = ts_eval[-1]

    # arrays for the "effectively"-masked copy numbers and times
    # i.e., hard-mask in fwd-pass, but soft-mask in backward pass
    # to account for time-stochasticity
    ts_eff = jnp.zeros((n_eval,))
    Ns_eff = jnp.zeros((n_eval,))

    # arrays for the hard-masked copy number and times (not accounting for time-stochasticity)
    ts_hard = jnp.zeros((n_eval,))
    Ns_hard = jnp.zeros((n_eval,))
    crossed = jnp.zeros((n_eval,), dtype=bool)

    def cond_func(state):
        i, t, N, ts_eff, Ns_eff, ts_hard, Ns_hard, crossed, key = state
        return t < t_eval_max

    def body_func(state):
        i, t, N, ts_eff, Ns_eff, ts_hard, Ns_hard, crossed, key = state

        key, subkey = jax.random.split(key)
        dt, dN = single_step(k, N, params_common, params_gsst, subkey)

        t_new = t + dt
        N_new = N + dN

        # masks for the time-stochasticity
        ws_soft = jax.nn.sigmoid((ts_eval - t_new) / tau_time)
        ws_hard = (t_new <= ts_eval).astype(ws_soft.dtype)
        ws_eff = ws_soft - jax.lax.stop_gradient(ws_soft) + jax.lax.stop_gradient(ws_hard)

        # eff uses soft mask in the backward pass, but hard mask in the forward pass
        ts_eff = ts_eff + dt * ws_eff
        Ns_eff = Ns_eff + dN * ws_eff

        just_crossed = (~crossed) & (t_new > ts_eval)
        ts_hard = jnp.where(just_crossed, t_new, ts_hard)
        Ns_hard = jnp.where(just_crossed, N_new, Ns_hard)
        crossed = crossed | (t_new > ts_eval)

        return (i+1, t_new, N_new, ts_eff, Ns_eff, ts_hard, Ns_hard, crossed, subkey)

    # sample the initial copy numbers
    key, subkey = jax.random.split(key)
    N_init = sample_initial_molecule_number(k, params_common, params_gsst, subkey)

    # run the simulation
    init_state = (0, jnp.array(0.), N_init, \
                  ts_eff, Ns_eff, ts_hard, Ns_hard, \
                  crossed, key)
    N_steps, _, _, ts_eff, Ns_eff, ts_hard, Ns_hard, _, _ = jax.lax.while_loop(
        cond_func, body_func, init_state
    )
    ts_final = jnp.where(incl_timecontrib, ts_eff, ts_hard)
    Ns_final = jnp.where(incl_timecontrib, N_init+Ns_eff, Ns_hard)

    return ts_final, Ns_final, N_steps


def compute_Nfinal_and_dNfinal__nsteps(\
    k, N_init, N_steps, N_runs, params_common, params_gsst, key
):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)
    Nfins, dNfins = \
        jax.vmap(
            lambda subkey: \
                jax.value_and_grad(
                    lambda k, subkey: (lambda a, N_final, b, c: N_final)(
                        *multiple_steps__nsteps(
                            k, N_steps=N_steps, N_init=N_init, \
                            params_common=params_common, params_gsst=params_gsst, \
                            key=subkey)
                        ), \
                    argnums=0
                )(k, subkey)
            )(
                subkeys
            )
    return jnp.mean(Nfins), jnp.std(Nfins), jnp.mean(dNfins), jnp.std(dNfins), \
           jnp.cov(Nfins, dNfins)


def compute_Nfinal_and_dNfinal__time(
    k, N_init, t_final, N_runs, params_common, params_gsst, key
):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)
    _, Ns, _ = jax.vmap(
        multiple_steps__times,
        in_axes=(None, None, None, None, None, 0)
    )(k, jnp.array([t_final]), N_init, params_common, params_gsst, subkeys)
    Ns = Ns[:,-1]

    _, dNs, _ = jax.vmap(
        jax.jacfwd(multiple_steps__times, argnums=0),
        in_axes=(None, None, None, None, None, 0)
    )(k, jnp.array([t_final]), N_init, params_common, params_gsst, subkeys)
    dNs = dNs[:,-1]

    return jnp.mean(Ns), jnp.std(Ns), jnp.mean(dNs), jnp.std(dNs), \
           jnp.cov(Ns, dNs)


def compute_Nfinal_and_dNfinal__times(
    k, N_init, ts_eval, N_runs, params_common, params_gsst, key
):
    # run simulations
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)

    _, Ns, _ = jax.vmap(
        multiple_steps__times,
        in_axes=(None, None, None, None, None, 0)
    )(k, ts_eval, N_init, params_common, params_gsst, subkeys)

    _, dNs, _ = jax.vmap(
        jax.jacfwd(multiple_steps__times, argnums=0),
        in_axes=(None, None, None, None, None, 0)
    )(k, ts_eval, N_init, params_common, params_gsst, subkeys)

    return  jnp.mean(Ns, axis=0), jnp.std(Ns, axis=0), \
            jnp.mean(dNs, axis=0), jnp.std(dNs, axis=0)


def compute_Nfinal_and_dNfinal__times__sample_Ninit(
    k, ts_eval, N_runs, params_common, params_gsst, key
):
    # run simulations
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)

    _, Ns, _ = jax.vmap(
        multiple_steps__times__sample_Ninit,
        in_axes=(None, None, None, None, 0)
    )(k, ts_eval, params_common, params_gsst, subkeys)

    _, dNs, _ = jax.vmap(
        jax.jacfwd(multiple_steps__times__sample_Ninit, argnums=0),
        in_axes=(None, None, None, None, 0)
    )(k, ts_eval, params_common, params_gsst, subkeys)

    return  jnp.mean(Ns, axis=0), jnp.std(Ns, axis=0), \
            jnp.mean(dNs, axis=0), jnp.std(dNs, axis=0)


@partial(jax.jit, static_argnames=["Ns_steps", "params_common", "N_runs"])
def compute_Nfinal_and_dNfinal__nsteps_given_steps__sample_Ninit(
    k, Ns_steps, N_runs, params_common, params_gsst, key
):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)
    _, Nss, N0Xss_all = jax.vmap(
        multiple_steps__nsteps_given_steps__sample_Ninit,
        in_axes=(None, None, None, None, 0)
    )(
        k, Ns_steps, params_common, params_gsst, subkeys
    )

    _, dNss, dN0Xss_all = jax.vmap(
        jax.jacfwd(
            multiple_steps__nsteps_given_steps__sample_Ninit,
            argnums=0
        ),
        in_axes=(None, None, None, None, 0)
    )(
        k, Ns_steps, params_common, params_gsst, subkeys
    )
    Ns_avg = jnp.mean(Nss, axis=0)
    Ns_std = jnp.std(Nss, axis=0)
    dNs_avg = jnp.mean(dNss, axis=0)
    dNs_std = jnp.std(dNss, axis=0)
    return Ns_avg, Ns_std, dNs_avg, dNs_std, N0Xss_all, dN0Xss_all


def compute_Nfinal_and_dNfinal__stationary(
    k, N_init, N_steps, N_runs, params_common, params_gsst, key
):
    # run simulations (two batches at s and s+1 to ensure identical fraction
    # of simulations with odd and even complex counts
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs//2)
    _, Nfins_0, _, _ = jax.vmap(
        multiple_steps__nsteps,
        in_axes=(None, None, None, None, None, 0)
    )(
        k, N_steps, N_init, params_common, params_gsst, subkeys
    )
    _, dNfins_0, _, _ = jax.vmap(
        jax.jacfwd(
            multiple_steps__nsteps,
            argnums=0
        ),
        in_axes=(None, None, None, None, None, 0)
    )(
        k, N_steps, N_init, params_common, params_gsst, subkeys
    )
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs//2)
    _, Nfins_1, _, _ = jax.vmap(
        multiple_steps__nsteps,
        in_axes=(None, None, None, None, None, 0)
    )(
        k, N_steps+1, N_init, params_common, params_gsst, subkeys
    )
    _, dNfins_1, _, _ = jax.vmap(
        jax.jacfwd(
            multiple_steps__nsteps,
            argnums=0
        ),
        in_axes=(None, None, None, None, None, 0)
    )(
        k, N_steps, N_init+1, params_common, params_gsst, subkeys
    )
    Nfins = jnp.concatenate([Nfins_0, Nfins_1])
    dNfins = jnp.concatenate([dNfins_0, dNfins_1])

    # evaluate lifetimes and lifetime gradients
    _, rtots = jax.vmap(common.compute_rates, in_axes=(None, 0, None))(k, Nfins, params_common)
    _, drtotdNs = jax.vmap(common.compute_grad_rates_k_N, in_axes=(None, 0, None))(k, Nfins, params_common)
    _, drtotdks = jax.vmap(common.compute_grad_rates_k, in_axes=(None, 0, None))(k, Nfins, params_common)
    rinvs = 1/rtots
    drinvdNs = -drtotdNs/rtots**2
    drinvdks = -drtotdks/rtots**2

    # evaluate stationary average including weighting by lifetime
    A = jnp.mean(Nfins/rtots)
    B = jnp.mean(1/rtots)
    N_avg = A / B
    dAdk = jnp.mean(dNfins*rinvs + dNfins*drinvdNs*Nfins + Nfins*drinvdks)
    dBdk = jnp.mean(dNfins*drinvdNs + drinvdks)
    dN_avg = dAdk / B - A/B**2 * dBdk

    return N_avg, dN_avg


def compute_mse_and_dmse__stationary(
    k, N_init, N_steps, N_ref_avg, N_runs, params_common, params_gsst, key
):
    key, subkey = jax.random.split(key)
    N_avg, dN_avg = compute_Nfinal_and_dNfinal__stationary(
        k, N_init, N_steps, N_runs, params_common, params_gsst, subkey
    )
    mse_avg = (N_avg - N_ref_avg)**2 / N_ref_avg**2
    dmse_avg = 2 * (N_avg - N_ref_avg) * dN_avg / N_ref_avg**2
    return mse_avg, dmse_avg


def compute_mse_and_dmse__stationary__multisample(
    k, N_init, N_steps, N_ref_avg, N_runs_in, N_runs_out, params_common, params_gsst,
    key
):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_out)
    mse_avgs, dmse_avgs = jax.vmap(
        compute_mse_and_dmse__stationary,
        in_axes=(None, None, None, None, None, None, None, 0)
    )(
        k, N_init, N_steps, N_ref_avg, N_runs_in, params_common, params_gsst, \
        subkeys
    )
    mse_avg_avg = jnp.mean(mse_avgs)
    mse_avg_std = jnp.std(mse_avgs)
    dmse_avg_avg = jnp.mean(dmse_avgs)
    dmse_avg_std = jnp.std(dmse_avgs)
    return mse_avg_avg, mse_avg_std, dmse_avg_avg, dmse_avg_std


def compute_mse_and_dmse__time(
    k, N_init, t_final, N_ref_avg, N_runs, params_common, params_gsst, key
):
    key, subkey = jax.random.split(key)
    N_avg, N_std, dN_avg, dN_std, NdN_cov = compute_Nfinal_and_dNfinal__time(
        k, N_init, t_final, N_runs, params_common, params_gsst, subkey
    )
    mse_avg = (N_avg - N_ref_avg)**2 / N_ref_avg**2
    mse_std = 2 * jnp.abs(N_avg - N_ref_avg) * N_std / N_ref_avg**2
    dmse_avg = 2 * (N_avg - N_ref_avg) * dN_avg / N_ref_avg**2
    dmse_std = jnp.sqrt(4*dN_avg**2 * N_std**2
                        + 4*(N_avg - N_ref_avg)**2 * dN_std**2
                        + 4*(N_avg - N_ref_avg)*dN_avg * NdN_cov) / N_ref_avg
    return mse_avg, mse_std, dmse_avg, dmse_std


def compute_mse_and_dmse__time__multisample(
    k, N_init, t_final, N_ref_avg, N_runs_in, N_runs_out, params_common, params_gsst,
    key
):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_out)

    mse_avgs, mse_stds, dmse_avgs, dmse_stds = jax.vmap(
        compute_mse_and_dmse__time,
        in_axes=(None, None, None, None, None, None, None, 0)
    )(
        k, N_init, t_final, N_ref_avg, N_runs_in, params_common, params_gsst, subkeys
    )

    mse_avg_avg = jnp.mean(mse_avgs)
    mse_avg_std = jnp.std(mse_avgs)
    mse_var_avg = jnp.mean(mse_stds**2)
    mse_var_std = jnp.std(mse_stds**2)
    dmse_avg_avg = jnp.mean(dmse_avgs)
    dmse_avg_std = jnp.std(dmse_avgs)
    dmse_var_avg = jnp.mean(dmse_stds**2)
    dmse_var_std = jnp.std(dmse_stds**2)

    return mse_avg_avg, mse_avg_std, mse_var_avg, mse_var_std, \
           dmse_avg_avg, dmse_avg_std, dmse_var_avg, dmse_var_std
