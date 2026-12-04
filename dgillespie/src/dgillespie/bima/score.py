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
    # update molecule score function
    dscore = drs[index] / rs[index] - drtot / rtot
    return dt, dN, rtot, drtot, dscore


def sample_initial_molecule_number(
    k, params_common, key
):
    # compute the steady state distribution
    W, dW = common.construct_Wmatrix(k, params_common)
    ps = common.compute_molecule_number_distribution_steady_state_exact(
        k, W, dW
    )
    dps = jax.jacfwd(
        common.compute_molecule_number_distribution_steady_state_exact,
        argnums=0
    )(
        k, W, dW
    )
    # sample the initial molecule number
    key, subkey = jax.random.split(key)
    xi = jax.random.uniform(subkey)
    index = jnp.argmax(xi < jnp.cumsum(ps))
    # exact score (numerically unstable for small probabilities)
    # w = jnp.where(ps > 1e-15, dps[index]/ps[index], 0.)
    # score via Gaussian approximation
    mean = jnp.sum(jnp.arange(len(ps)) * ps)
    dmean = jnp.sum(jnp.arange(len(ps)) * dps)
    var = jnp.sum(jnp.arange(len(ps))**2 * ps) - mean**2
    dvar = jnp.sum(jnp.arange(len(ps))**2 * dps) - 2*mean*dmean
    score = (index-mean)/var * dmean + ( (index-mean)**2 / var - 1) * dvar/var
    return index, score


@partial(jax.jit, static_argnames=["N_steps"])
def multiple_steps__nsteps(
    k, N_steps, N_init, params_common, key
):
    # function to perform the loop
    def scan_function(carry, state):
        t, N, mol_score, key = carry
        key, subkey = jax.random.split(key)

        dt, dN, rtot, drtot, dscore = single_step(k, N, params_common, subkey)
        t += dt
        N += dN
        mol_score += dscore
        return (t, N, mol_score, key), (t, N, mol_score, rtot, drtot)

    # perform the Gillespie simulation for N_steps
    _, states = jax.lax.scan(scan_function, \
                             init=(0., N_init, 0., key), \
                             length=N_steps)

    # extract times and molecule numbers
    ts = jnp.concatenate([jnp.array([0.]), states[0]])
    Ns = jnp.concatenate([jnp.array([N_init]), states[1]])
    mol_scores = jnp.concatenate([jnp.array([0.]), states[2]])

    # obtain the state at the final time point
    t_final = ts[-1]
    N_final = Ns[-1]
    score_final = mol_scores[-1]

    return t_final, N_final, score_final, ts, Ns, mol_scores


@partial(jax.jit, static_argnames=["Ns_steps", "params_common"])
def multiple_steps__nsteps_given_steps(
    k, Ns_steps, N_init, params_common, key
):
    # function to perform the loop
    def scan_function(carry, state):
        t, N, mol_score, key = carry
        key, subkey = jax.random.split(key)
        dt, dN, rtot, drtot, dscore = single_step(k, N, params_common, subkey)
        t += dt
        N += dN
        mol_score += dscore
        return (t, N, mol_score, key), (t, N, mol_score, rtot, drtot)

    # perform the Gillespie simulation for N_steps
    key, subkey = jax.random.split(key)
    _, states = jax.lax.scan(scan_function,
                             init=(0., N_init*1., 0., subkey), \
                             length=Ns_steps[-1])
    # extract times and molecule numbers
    ts = jnp.concatenate([jnp.array([0.]), states[0]])
    Ns = jnp.concatenate([jnp.array([N_init]), states[1]])
    mol_scores = jnp.concatenate([jnp.array([0.]), states[2]])
    # obtain the state at the desired steps
    ts_eval = ts[jnp.array(Ns_steps)]
    Ns_eval = Ns[jnp.array(Ns_steps)]
    mol_scores_eval = mol_scores[jnp.array(Ns_steps)]
    return ts_eval, Ns_eval, mol_scores_eval


@partial(jax.jit, static_argnames=["Ns_steps", "params_common"])
def multiple_steps__nsteps_given_steps__sample_Ninit(
    k, Ns_steps, params_common, key
):
    # function to perform the loop
    def scan_function(carry, state):
        t, N, mol_score, key = carry
        key, subkey = jax.random.split(key)
        dt, dN, rtot, drtot, dscore = single_step(k, N, params_common, subkey)
        t += dt
        N += dN
        mol_score += dscore
        return (t, N, mol_score, key), (t, N, mol_score, rtot, drtot)

    # sample the initial copy numbers
    key, subkey = jax.random.split(key)
    N_init, mol_score_init = sample_initial_molecule_number(k, params_common, subkey)

    # perform the Gillespie simulation for N_steps
    key, subkey = jax.random.split(key)
    _, states = jax.lax.scan(scan_function,
                             init=(0., N_init*1., mol_score_init, subkey), \
                             length=Ns_steps[-1])

    # extract times and molecule numbers
    ts = jnp.concatenate([jnp.array([0.]), states[0]])
    Ns = jnp.concatenate([jnp.array([N_init]), states[1]])
    mol_scores = jnp.concatenate([jnp.array([mol_score_init]), states[2]])

    # obtain the state at the desired steps
    ts_eval = ts[jnp.array(Ns_steps)]
    Ns_eval = Ns[jnp.array(Ns_steps)]
    mol_scores_eval = mol_scores[jnp.array(Ns_steps)]

    return ts_eval, Ns_eval, mol_scores_eval


@partial(jax.jit, static_argnames=["params_common", "use_time_score"])
def multiple_steps__times(
    k, ts_eval, N_init, params_common, use_time_score, key
):
    n_eval = ts_eval.shape[0]

    # arrays to store the simulation output at evaluation times
    ts_eval_out = jnp.full((n_eval,), jnp.nan)
    Ns_eval_out = jnp.full((n_eval,), jnp.nan)
    mol_scores_eval_out = jnp.full((n_eval,), jnp.nan)
    time_scores_eval_out = jnp.full((n_eval,), jnp.nan)
    crossed = jnp.zeros((n_eval,), dtype=bool)

    # initial state
    key, subkey = jax.random.split(key)
    i0 = jnp.asarray(0)
    t0 = jnp.asarray(0.0)
    N0 = jnp.asarray(N_init)
    mol_score0 = jnp.asarray(0.0)
    time_score_cum0 = jnp.asarray(0.0)
    state0 = (i0, t0, N0, \
              mol_score0, time_score_cum0, \
              ts_eval_out, Ns_eval_out, \
              mol_scores_eval_out, time_scores_eval_out, crossed, subkey
    )

    def cond_func(state):
        all_done = jnp.all(state[9])
        return (~all_done)


    def body_func(state):
        i_step, t, N, \
        mol_score, time_score_cum, \
        ts_eval_out, Ns_eval_out, \
        mol_scores_eval_out, time_scores_eval_out, \
        crossed, key = state

        # previous state
        t_in = t
        N_in = N
        mol_score_in = mol_score
        time_score_cum_in = time_score_cum

        key, subkey = jax.random.split(key)
        dt, dN, rtot, drtot, dscore = single_step(k, N_in, params_common, subkey)

        # update state
        t_out = t_in + dt
        N_out = N_in + dN
        mol_score_out = mol_score_in + dscore
        time_score_cum_out = (
            time_score_cum_in + (1.0 / rtot - dt) * drtot
        )
        
        # write time and copy number to state vector (if evaluation time crossed)
        just_crossed = (~crossed) & (t_out > ts_eval)
        ts_eval_out = jnp.where(just_crossed, t_in, ts_eval_out)
        Ns_eval_out = jnp.where(just_crossed, N_in, Ns_eval_out)
        mol_scores_eval_out = jnp.where(
            just_crossed, mol_score_out, mol_scores_eval_out
        )
        time_scores_eval_out = jnp.where(
            just_crossed, time_score_cum_out, time_scores_eval_out
        )
        crossed = crossed | (t_out > ts_eval)

        return i_step+1, t_out, N_out, \
               mol_score_out, time_score_cum_out, \
               ts_eval_out, Ns_eval_out, \
               mol_scores_eval_out, time_scores_eval_out, \
               crossed, key

    _, _, _, _, _, ts_eval_out, Ns_eval_out, \
        mol_scores_eval_out, time_scores_eval_out, _, _ = \
        jax.lax.while_loop(cond_func, body_func, state0)
    scores_final = jnp.where(
        use_time_score,
        mol_scores_eval_out + time_scores_eval_out,
        mol_scores_eval_out,
    )

    return ts_eval_out, Ns_eval_out, scores_final


def multiple_steps__times__sample_Ninit(
    k, ts_eval, params_common, use_time_score, key
):
    n_eval = ts_eval.shape[0]

    # arrays to store the simulation output at evaluation times
    ts_eval_out = jnp.full((n_eval,), jnp.nan)
    Ns_eval_out = jnp.full((n_eval,), jnp.nan)
    mol_scores_eval_out = jnp.full((n_eval,), jnp.nan)
    time_scores_eval_out = jnp.full((n_eval,), jnp.nan)
    dmol_scores_eval_out = jnp.full((n_eval,), jnp.nan)
    dtime_scores_eval_out = jnp.full((n_eval,), jnp.nan)
    Ns_steps = jnp.full((n_eval,), jnp.nan)
    crossed = jnp.zeros((n_eval,), dtype=bool)

    # initial state
    i0 = jnp.asarray(0)
    t0 = jnp.asarray(0.0)
    N0 = jnp.asarray(0.0)
    mol_score0 = jnp.asarray(0.0)
    time_score_cum0 = jnp.asarray(0.0)

    def cond_func(state):
        all_done = jnp.all(state[12])
        return (~all_done)


    def body_func(state):
        i_step, t, N, \
        mol_score, time_score_cum, \
        ts_eval_out, Ns_eval_out, \
        mol_scores_eval_out, time_scores_eval_out, \
        dmol_scores_eval_out, dtime_scores_eval_out, \
        Ns_steps, crossed, key = state

        # previous state
        t_in = t
        N_in = N
        mol_score_in = mol_score
        time_score_cum_in = time_score_cum

        key, subkey = jax.random.split(key)
        dt, dN, rtot, drtot, dscore = single_step(k, N_in, params_common, subkey)

        # update state
        t_out = t_in + dt
        N_out = N_in + dN
        mol_score_out = mol_score_in + dscore
        time_score_cum_out = (
            time_score_cum_in + (1.0 / rtot - dt) * drtot
        )

        # write state update to output vectors if just crossed t_eval
        just_crossed = (~crossed) & (t_out > ts_eval)
        ts_eval_out = jnp.where(just_crossed, t_in, ts_eval_out)
        Ns_eval_out = jnp.where(just_crossed, N_in, Ns_eval_out)
        mol_scores_eval_out = jnp.where(
            just_crossed, mol_score_out, mol_scores_eval_out
        )
        time_scores_eval_out = jnp.where(
            just_crossed, time_score_cum_out, time_scores_eval_out
        )
        dmol_scores_eval_out = jnp.where(
            just_crossed, dscore, dmol_scores_eval_out
        )
        dtime_scores_eval_out = jnp.where(
            just_crossed, (1.0 / rtot - dt) * drtot, dtime_scores_eval_out
        )
        Ns_steps = jnp.where(
            just_crossed, i_step, Ns_steps
        )
        crossed = crossed | (t_out > ts_eval)

        return i_step+1, t_out, N_out, \
               mol_score_out, time_score_cum_out, \
               ts_eval_out, Ns_eval_out, \
               mol_scores_eval_out, time_scores_eval_out, \
               dmol_scores_eval_out, dtime_scores_eval_out, \
               Ns_steps, crossed, key

    # sample the initial copy numbers
    key, subkey = jax.random.split(key)
    N_init, mol_score_init = sample_initial_molecule_number(k, params_common, subkey)

    # run the simulation
    key, subkey = jax.random.split(key)
    N0 = jnp.array(N_init, dtype=float)
    mol_score0 = mol_score_init
    state0 = (i0, t0, N0, \
              mol_score0, time_score_cum0, \
              ts_eval_out, Ns_eval_out, \
              mol_scores_eval_out, time_scores_eval_out, \
              dmol_scores_eval_out, dtime_scores_eval_out, \
              Ns_steps, crossed, subkey
    )
    _, _, _, _, _, ts_eval_out, Ns_eval_out, \
        mol_scores_eval_out, time_scores_eval_out, \
        dmol_scores_eval_out, dtime_scores_eval_out, Ns_steps, _, _ = \
        jax.lax.while_loop(cond_func, body_func, state0)
    scores_final = jnp.where(
        use_time_score,
        mol_scores_eval_out + time_scores_eval_out,
        mol_scores_eval_out,
    )

    return  ts_eval_out, Ns_eval_out, scores_final, \
            mol_scores_eval_out, time_scores_eval_out, \
            dmol_scores_eval_out, dtime_scores_eval_out, Ns_steps


def sample_trajectories__times(
    k, ts_eval, N_init, N_runs, params_common, key
):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)
    use_time_score = False # score function anyways not used here.
    tss_final, Nss_final, _ = jax.vmap(
        multiple_steps__times,
        in_axes=(None, None, None, None, None, 0)
    )(
        k, ts_eval, N_init, params_common, use_time_score, subkeys
    )
    return tss_final, Nss_final


@partial(jax.jit, static_argnames=['Ns_steps', 'params_common', 'N_runs'])
def sample_trajectories__steps(
    k, Ns_steps, N_init, N_runs, params_common, key
):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)
    _, Nss_final, _, = jax.vmap(
        multiple_steps__nsteps_given_steps,
        in_axes=(None, None, None, None, 0)
    )(
        k, Ns_steps, N_init, params_common, subkeys
    )
    return Nss_final


def compute_Nfinal_and_dNfinal__nsteps_given_steps__sample_Ninit(
    k, Ns_steps, N_runs, params_common, key
):
    # run simulations
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)
    _, Nss_eval, scoress_eval = \
        jax.vmap(
            multiple_steps__nsteps_given_steps__sample_Ninit, \
            in_axes=(None, None, None, 0)
        )(
            k, Ns_steps, params_common, subkeys
        )

    # compute value (mean and std) and gradient (mean and std)
    Ns_avg = jnp.mean(Nss_eval, axis=0)
    Ns_avglo = common.leave_out_mean(Nss_eval, Ns_avg, axis=0)
    Ns_std = jnp.std(Nss_eval, axis=0)
    dNs_avg = jnp.mean( (Nss_eval-Ns_avglo) * scoress_eval, axis=0)
    dNs_std = jnp.std( (Nss_eval-Ns_avglo) * scoress_eval, axis=0)
    scores_std = jnp.std( scoress_eval, axis=0)

    return Ns_avg, Ns_std, dNs_avg, dNs_std, scores_std, Nss_eval-Ns_avg, scoress_eval, Nss_eval


def compute_Nfinal_and_dNfinal__time(
    k, N_init, t_final, N_runs, params_common, use_time_score, key
):
    # run simulations
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)
    _, Nss, scoress = jax.vmap(
        multiple_steps__times,
        in_axes=(None, None, None, None, None, 0)
    )(
        k, jnp.array([t_final]), N_init, params_common, use_time_score, subkeys
    )

    # compute value (mean and std) and gradient (mean and std)
    # only evaluating at one timestep, i.e., 0th index
    N_avg = jnp.mean(Nss[:,0])
    N_avglo = common.leave_out_mean(Nss[:,0], N_avg)
    N_std = jnp.std(Nss[:,0])
    dN_avg = jnp.mean( scoress[:,0] * (Nss[:,0] - N_avglo) )
    dN_std = jnp.std( scoress[:,0] * (Nss[:,0] - N_avglo) )
    NdN_cov = jnp.cov(Nss[:,0], scoress[:,0] * (Nss[:,0] - N_avglo))

    return N_avg, N_std, dN_avg, dN_std, NdN_cov


def compute_Nfinal_and_dNfinal__times(
    k, N_init, ts_eval, N_runs, params_common, use_time_score, key
):
    # run simulations
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)

    _, Nss, scoress = jax.vmap(
        multiple_steps__times,
        in_axes=(None, None, None, None, None, 0)
    )(
        k, ts_eval, N_init, params_common, use_time_score, subkeys
    )

    # compute value (mean and std) and gradient (mean and std)
    Ns_avg = jnp.mean(Nss, axis=0)
    Ns_avglo = common.leave_out_mean(Nss, Ns_avg, axis=0)
    Ns_std = jnp.std(Nss, axis=0)
    dNs_avg = jnp.mean( scoress * (Nss - Ns_avglo), axis=0)
    dNs_std = jnp.std( scoress * (Nss - Ns_avglo), axis=0)

    return Ns_avg, Ns_std, dNs_avg, dNs_std


def compute_Nfinal_and_dNfinal__times__sample_Ninit(
    k, ts_eval, N_runs, params_common, use_time_score, key
):
    # run simulations
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)

    tss, Nss, scoress, mol_scoress, time_scoress, dmol_scoress, dtime_scoress, Ns_steps = jax.vmap(
        multiple_steps__times__sample_Ninit,
        in_axes=(None, None, None, None, 0)
    )(
        k, ts_eval, params_common, use_time_score, subkeys
    )

    # compute value (mean and std) and gradient (mean and std)
    Ns_avg = jnp.mean(Nss, axis=0)
    Ns_avglo = common.leave_out_mean(Nss, Ns_avg, axis=0)
    Ns_std = jnp.std(Nss, axis=0)
    dNs_avg = jnp.mean( scoress * (Nss - Ns_avglo), axis=0)
    dNs_std = jnp.std( scoress * (Nss - Ns_avglo), axis=0)

    return  Ns_avg, Ns_std, dNs_avg, dNs_std, \
            scoress, mol_scoress, time_scoress, dmol_scoress, dtime_scoress, Ns_steps


def compute_Nfinal_and_dNfinal__stationary(
    k, N_init, N_steps, N_runs, params_common, key
):
    # run simulations (two batches at s and s+1 to ensure identical fraction
    # of simulations with odd and even complex counts
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs//2)
    _, Ns0, scores0, _, _, _ = jax.vmap(
        multiple_steps__nsteps,
        in_axes=(None, None, None, None, 0)
    )(
        k, N_steps, N_init, params_common, subkeys
    )
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs//2)
    _, Ns1, scores1, _, _, _ = jax.vmap(
        multiple_steps__nsteps,
        in_axes=(None, None, None, None, 0)
    )(
        k, N_steps+1, N_init, params_common, subkeys
    )
    Ns = jnp.concatenate([Ns0, Ns1])
    scores = jnp.concatenate([scores0, scores1])

    _, rtots = jax.vmap(common.compute_rates, in_axes=(None, 0, None))(
        k, Ns, params_common
    )
    rinvs = 1/rtots
    _, drtotsdk = jax.vmap(common.compute_grad_rates_k, in_axes=(None, 0, None))(
        k, Ns, params_common
    )
    drinvsdk = -(1/rtots**2) * drtotsdk

    # evaluate lifetimes and lifetime gradients
    A = jnp.mean(Ns*rinvs)
    A_lo = common.leave_out_mean(Ns*rinvs, A, axis=0)
    B = jnp.mean(rinvs)
    B_lo = common.leave_out_mean(rinvs, B, axis=0)
    dA = jnp.mean( (Ns*rinvs - A_lo) * scores) + jnp.mean(Ns * drinvsdk)
    dB = jnp.mean( (rinvs - B_lo) * scores) + jnp.mean(drinvsdk)

    N_avg = A/B
    dN_avg = dA/B - A/B**2 * dB

    return N_avg, dN_avg


def compute_mse_and_dmse__stationary(
    k, N_init, N_steps, N_ref_avg, N_runs, params_common, key
):
    key, subkey = jax.random.split(key)
    N_avg, dN_avg = compute_Nfinal_and_dNfinal__stationary(
        k, N_init, N_steps, N_runs, params_common, subkey
    )
    mse_avg = (N_avg - N_ref_avg)**2 / N_ref_avg**2
    dmse_avg = 2 * (N_avg - N_ref_avg) * dN_avg / N_ref_avg**2
    return mse_avg, dmse_avg


def compute_mse_and_dmse__stationary__multisample(
    k, N_init, N_steps, N_ref_avg, N_runs_in, N_runs_out, params_common, key
):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_out)
    mse_avgs, dmse_avgs = jax.vmap(
        compute_mse_and_dmse__stationary,
        in_axes=(None, None, None, None, None, None, 0)
    )(
        k, N_init, N_steps, N_ref_avg, N_runs_in, params_common, subkeys
    )
    mse_avg_avg = jnp.mean(mse_avgs)
    mse_avg_std = jnp.std(mse_avgs)
    dmse_avg_avg = jnp.mean(dmse_avgs)
    dmse_avg_std = jnp.std(dmse_avgs)
    return mse_avg_avg, mse_avg_std, dmse_avg_avg, dmse_avg_std


def compute_mse_and_dmse__time(
    k, N_init, t_final, N_ref_avg, N_runs, params_common, use_time_score, key
):
    key, subkey = jax.random.split(key)

    N_avg, N_std, dN_avg, dN_std, NdN_cov = \
        compute_Nfinal_and_dNfinal__time(
            k, N_init, t_final, N_runs, params_common, use_time_score, subkey
        )
    mse_avg = (N_avg - N_ref_avg)**2 / N_ref_avg**2
    mse_std = 2 * jnp.abs(N_avg - N_ref_avg) * N_std / N_ref_avg**2
    dmse_avg = 2 * (N_avg - N_ref_avg) * dN_avg / N_ref_avg**2
    dmse_std = jnp.sqrt(4*dN_avg**2 * N_std**2
                        + 4*(N_avg - N_ref_avg)**2 * dN_std**2
                        + 4*(N_avg - N_ref_avg)*dN_avg * NdN_cov) / N_ref_avg
    return mse_avg, mse_std, dmse_avg, dmse_std


def compute_mse_and_dmse__time__multisample(
    k, N_init, t_final, N_ref_avg, N_runs_in, N_runs_out, params_common, use_time_score,
    key
):
    # compute the mses
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_out)

    mse_avgs, mse_stds, dmse_avgs, dmse_stds = jax.vmap(
        compute_mse_and_dmse__time,
        in_axes=(None,  None, None, None, None, None, None, 0)
    )(
        k, N_init, t_final, N_ref_avg, N_runs_in, params_common, use_time_score,
        subkeys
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
