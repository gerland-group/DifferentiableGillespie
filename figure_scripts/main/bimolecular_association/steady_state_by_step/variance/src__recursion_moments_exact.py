#!/bin/env python3

import jax
import jax.numpy as jnp

import dgillespie.bima as dgllb

def compute_X(y, N, k, params_common, params_gsst):
    tau_mol, _, _, _ = params_gsst
    rs, rtot = dgllb.common.compute_rates(k, N, params_common)
    log_probs = jnp.log(rs) - jnp.log(rtot)
    argument = (y-log_probs[0]+log_probs[1])/tau_mol
    Xp = jax.nn.sigmoid(-argument)
    X = 2*Xp-1
    return X


def compute_dXdk(y, N, k, params_common, params_gsst):
    dXdk = jnp.where(N > 0,
                     jax.grad(compute_X, argnums=2)(y, N, k, params_common, params_gsst),
                     0)
    return dXdk


def compute_dXdN(y, N, k, params_common, params_gsst):
    dXdN = jnp.where(N > 0,
                     jax.grad(compute_X, argnums=1)(y, N, k, params_common, params_gsst),
                     0.)
    return dXdN


def compute_ratio_dXdk_dXdN(y, N, k, params_common, params_gsst):
    dXdk = jax.grad(compute_X, argnums=2)(y, N, k, params_common, params_gsst)
    dXdN = jax.grad(compute_X, argnums=1)(y, N, k, params_common, params_gsst)
    # ratio = jnp.where(~jnp.isnan(dXdk/dXdN), dXdk/dXdN, 0)
    # ratio = dXdk/dXdN
    rs, _ = dgllb.common.compute_rates(k, N, params_common)
    drsdk, _ = dgllb.common.compute_grad_rates_k(k, N, params_common)
    drsdN, _ = dgllb.common.compute_grad_rates_k_N(k, N, params_common)
    ratio = (drsdk[0]/rs[0] - drsdk[1]/rs[1]) / (drsdN[0]/rs[0] - drsdN[1]/rs[1])
    return ratio


def compute_expectation(func, k, params_common, params_gsst):

    W, dW = dgllb.common.construct_Wmatrix(k, params_common)
    ps_ss = dgllb.common.compute_molecule_number_distribution_steady_state_exact(
        k, W, dW
    )
    Ns = jnp.arange(len(ps_ss), dtype=float)
    
    def compute_expectation_logistic(func, N, k, params_common, params_gsst):
        ys = jnp.linspace(-75, 75, 10_000)
        pdfs = jnp.exp(-ys)/(1+jnp.exp(-ys))**2
        vals = jax.vmap(func, in_axes=(0,None, None, None, None))(ys, N, k, params_common, params_gsst)
        return jnp.trapezoid(pdfs * vals, ys)

    funcavgs_logistic = jax.vmap(
        compute_expectation_logistic,
        in_axes=(None, 0, None, None, None)
    )(
        func, jnp.arange(len(ps_ss), dtype=float), k, params_common, params_gsst
    )
    return jnp.sum(ps_ss * funcavgs_logistic)


def compute_recursion_moments(k, params_common, params_gsst):
    EA = compute_expectation(
        lambda y, N, k, params_common, params_gsst: \
            1+compute_dXdN(y, N, k, params_common, params_gsst),
        k, params_common, params_gsst
    )
    EB = compute_expectation(compute_dXdk, k, params_common, params_gsst)

    EA2 = compute_expectation(
        lambda y, N, k, params_common, params_gsst: \
            (1+compute_dXdN(y, N, k, params_common, params_gsst))**2,
        k, params_common, params_gsst
    )
    EAB = compute_expectation(
        lambda y, N, k, params_common, params_gsst:
            (1+compute_dXdN(y, N, k, params_common, params_gsst)) * \
            compute_dXdk(y, N, k, params_common, params_gsst),
        k, params_common, params_gsst
    )
    EB2 = compute_expectation(
        lambda y, N, k, params_common, params_gsst: \
            compute_dXdk(y, N, k, params_common, params_gsst)**2,
        k, params_common, params_gsst
    )
    ElogA = compute_expectation(
        lambda y, N, k, params_common, params_gsst: \
            jnp.log(jnp.abs(1+compute_dXdN(y, N, k, params_common, params_gsst))),
        k, params_common, params_gsst
    )
    Elog2A = compute_expectation(
        lambda y, N, k, params_common, params_gsst: \
            (jnp.log(jnp.abs(1+compute_dXdN(y, N, k, params_common, params_gsst))))**2,
        k, params_common, params_gsst
    )

    return EA, EB, EA2, EAB, EB2, ElogA, Elog2A


def compute_tilted_markov_operator_matrix_elements(
    N, k, params_common, params_gsst
):    
    def compute_expectation_logistic(func, N, k, params_common, params_gsst):
        ys = jnp.linspace(-75, 75, 10_000)
        pdfs = jnp.exp(-ys)/(1+jnp.exp(-ys))**2
        vals = jax.vmap(func, in_axes=(0, None, None, None, None))(
            ys, N, k, params_common, params_gsst
        )
        return jnp.trapezoid(pdfs * vals, ys)
    
    func_p = lambda y, N, k, params_common, params_gsst: \
        (compute_X(y, N, k, params_common, params_gsst) > 0) * \
        (1+compute_dXdN(y, N, k, params_common, params_gsst))**2

    func_m = lambda y, N, k, params_common, params_gsst: \
        (compute_X(y, N, k, params_common, params_gsst) < 0) * \
        (1+compute_dXdN(y, N, k, params_common, params_gsst))**2

    matrixelement_plus = compute_expectation_logistic(
        func_p, N, k, params_common, params_gsst
    )
    matrixelement_minus = compute_expectation_logistic(
        func_m, N, k, params_common, params_gsst
    )

    return matrixelement_minus, matrixelement_plus


def compute_tilted_markov_operator_matrix(k, params_common, params_gsst):
    Ntot = max([params_common[0], params_common[1]])
    matrixelements_minus, matrixelements_plus = jax.vmap(
        compute_tilted_markov_operator_matrix_elements, \
        in_axes=(0, None, None, None)
    )(
        jnp.arange(0, Ntot+1, dtype=float), k, params_common, params_gsst
    )
    K = jnp.zeros((Ntot+1, Ntot+1))
    for i in range(len(K)-1):
        K = K.at[i,i+1].set(matrixelements_plus[i])
    for i in range(1,len(K)):
        K = K.at[i,i-1].set(matrixelements_minus[i])
    return K


def estimate_vector_second_moment_initial_gradient(
    k, params_common, params_gsst, N_runs, key
):
    Ntot = max([params_common[0], params_common[1]])
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)
    Ns_init = jax.vmap(
        dgllb.gsst.sample_initial_molecule_number,
        in_axes = (None, None, None, 0)
    )(
        k, params_common, params_gsst, subkeys
    )
    dNs_init = jax.vmap(
        jax.jacfwd(
            dgllb.gsst.sample_initial_molecule_number, argnums=0
        ),
        in_axes = (None, None, None, 0)
    )(
        k, params_common, params_gsst, subkeys
    )

    dNs_given_N = jnp.array(
        [jnp.mean(dNs_init**2 * (Ns_init == i)) for i in range(0, Ntot+1)]
    )

    return dNs_given_N