#!/bin/env python3

from functools import partial
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp

@partial(jax.jit, static_argnames=['axis'])
def leave_out_mean(values, value_avg, axis=0):
    return (values.shape[axis] * value_avg - values) / (values.shape[axis] - 1)

@jax.custom_jvp
def soft_relu(x, scale=1e-20):
    # map negative values to zero smoothly
    return jnp.where(x >= 0, \
                     x + scale*jnp.log1p(jnp.exp(-x/scale)) + scale, \
                     scale*jnp.log1p(jnp.exp(x/scale)) + scale)


@soft_relu.defjvp
def soft_relu_jvp(primals, tangents):
    x, scale = primals
    x_dot, _ = tangents
    # compute gradient of soft_relu manually for better numerical stability
    grad = jnp.where(x >= 0,
                     1/(1+jnp.exp(-x/scale)),
                     jnp.exp(x/scale)/(1+jnp.exp(x/scale)))
    return soft_relu(x, scale), grad * x_dot


@jax.jit
def compute_rates(k, N, params):
    N_A_tot, N_B_tot, V = params
    N = soft_relu(N) # ensure positivity of copy number to avoid negative rates
    N_A = soft_relu(N_A_tot - N)
    N_B = soft_relu(N_B_tot - N)
    rs = jnp.array([N_A*N_B/V, k*N])
    rtot = rs[0] + rs[1]
    return rs, rtot


@jax.jit
def compute_grad_rates_k(k, N, params_common):
    # evaluate gradient of rates wrt dissociation rate k
    # differentiate the flattened rate vector [rs..., rtot]
    drsall = \
        jax.jacobian(\
            lambda k: (lambda rs, rtot: jnp.array([*rs, rtot]))
            (*compute_rates(k, N, params_common))
        )(k)
    # split flattened vector into gradient of individaul rates and total rate
    drs, drtot = drsall[0:-1], drsall[-1]
    return drs, drtot


@jax.jit
def compute_grad_rates_k_N(k, N, params_common):
    # evaluate gradient of rates wrt count of bimolecular complexes N
    drsall = \
        jax.jacobian(\
            lambda N: (lambda rs, rtot: jnp.array([*rs, rtot]))
            (*compute_rates(k, N, params_common))
        )(N)
    drs, drtot = drsall[0:-1], drsall[-1]
    return drs, drtot


def compute_probability(k, N, params):
    N_A_tot, N_B_tot, V = params
    N = soft_relu(N)
    N_A = soft_relu(N_A_tot-N)
    N_B = soft_relu(N_B_tot-N)
    ron = (N_A)*(N_B)/V
    roff = k*N
    p = ron/(ron+roff) # association probability
    return p


def compute_grad_probability_k(k, N, params_common):
    N_A_tot, N_B_tot, V = params_common
    N = soft_relu(N)
    N_A = soft_relu(N_A_tot-N)
    N_B = soft_relu(N_B_tot-N)
    ron = N_A*N_B/V
    roff = k*N
    # dron = 0.
    droff = N
    dp = -(droff) * ron/(ron+roff)**2
    return dp


@partial(jax.jit, static_argnames=['params_common'])
def construct_Wmatrix(k, params_common):
    # transition matrix W for the bimolecular association process (Appendix A in paper)
    N_A_tot, N_B_tot, V = params_common
    N_tot = min([N_A_tot, N_B_tot])
    W = jnp.zeros((N_tot+1, N_tot+1))
    W = W.at[0,0].add(-N_A_tot*N_B_tot/V)
    W = W.at[0,1].add(k)
    for n in range(1, N_tot):
        W = W.at[n,n-1].add( (N_A_tot-(n-1))*(N_B_tot-(n-1))/V )
        W = W.at[n,n].add( -(N_A_tot-n)*(N_B_tot-n)/V - k*n )
        W = W.at[n,n+1].add( k*(n+1) )
    W = W.at[N_tot,N_tot-1].add( (N_A_tot-(N_tot-1))*(N_B_tot-(N_tot-1))/V )
    W = W.at[N_tot,N_tot].add( -k*N_tot )

    # gradient of the transition matrix
    dW = jnp.zeros((N_tot+1, N_tot+1))
    dW = dW.at[0,1].add(1)
    for n in range(1, N_tot):
        dW = dW.at[n,n].add( -n )
        dW = dW.at[n,n+1].add( (n+1) )
    dW = dW.at[N_tot,N_tot].add( -N_tot )

    return W, dW


def compute_molecule_number_distribution_exact(k, t, params):
    N_A_tot, N_B_tot, V = params
    p_init = jnp.zeros(N_A_tot+1)
    p_init = p_init.at[0].set(1)
    W, _ = construct_Wmatrix(k, params)
    p_t = jax.scipy.linalg.expm(W * t) @ p_init
    N_avg = jnp.sum(jnp.arange(len(p_t)) * p_t)
    N_var = jnp.sum(jnp.arange(len(p_t))**2 * p_t) - N_avg**2
    return N_avg, jnp.sqrt(N_var)


@jax.custom_jvp
@jax.jit
def compute_molecule_number_distribution_steady_state_exact(k, W, dW):
    # perform SVD to find the non-trivial zeros (eigenvectors w/ eigenvalue 0)
    _, D, Vt = jnp.linalg.svd(W)
    ps = Vt.T[:,-1]
    ps = jnp.where(jnp.sum(ps) < 0, -ps, ps)
    ps = soft_relu(ps)
    ps /= jnp.sum(ps)
    return ps


@compute_molecule_number_distribution_steady_state_exact.defjvp
def compute_molecule_number_distribution_steady_state_exact__jvp(primals, tangents):
    k, W, dW = primals
    k_dot, _, _ = tangents
    # compute gradient manually for better numerical stability
    ps = compute_molecule_number_distribution_steady_state_exact(k, W, dW)
    # Solve W dps = -dW ps with the normalization constraint sum(dps) = 0.
    dps_particular = -jnp.einsum('ij,j->i', \
                        jnp.linalg.pinv(W), \
                        jnp.einsum('jk,k->j', dW*k_dot, ps))
    alpha = - jnp.sum(dps_particular)
    dps_homogeneous = alpha * ps
    return ps, dps_particular + dps_homogeneous


def compute_MSE_exact(k, t, N_ref_avg, params):
    N_avg, _ = compute_molecule_number_distribution_exact(k, t, params)
    mse = (N_avg - N_ref_avg)**2 / N_ref_avg**2
    return mse


def compute_MSE_steady_state_exact(k, N_ref_avg, params):
    W, dW = construct_Wmatrix(k, params)
    ps = compute_molecule_number_distribution_steady_state_exact(k, W, dW)
    N_avg = jnp.sum( jnp.arange(len(ps)) * ps )
    mse = (N_avg - N_ref_avg)**2 / N_ref_avg**2
    return mse
