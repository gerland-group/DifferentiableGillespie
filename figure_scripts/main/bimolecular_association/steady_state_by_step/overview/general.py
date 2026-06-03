#!/bin/env python3

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

plt.style.use('../../../../matplotlibrc')

import dgillespie.bima as dgllb
import dgillespie.mycolors as mycolors

########################### properties for plotting ############################
columnwidth_inch = 3.4 # single column width in RevTeX (in inches)
pagewidth_inch = 7.0 # double column width in RevTeX (in inches)
fig_width = pagewidth_inch * 1/3
fig_height = pagewidth_inch * 1/3 * 0.7

############################## system parameters ###############################
N_A_tot = 200
N_B_tot = 200
V = 20.
k_ref = N_A_tot/(2*V)
params_common = (N_A_tot, N_B_tot, V)
N_init = 0.
ks = jnp.logspace(jnp.log10(k_ref/5e2), jnp.log10(k_ref*5e2), 16)
ks_cont = jnp.logspace(jnp.log10(k_ref/5e2), jnp.log10(k_ref*5e2), 50)

############################# sampling parameters ##############################
N_runs = 10_000
Ns_eval = tuple([int(el) for el in jnp.arange(0, 501, 20)])
key = jax.random.PRNGKey(10)

########################### compute reference value ############################
W, dW = dgllb.common.construct_Wmatrix(k_ref, params_common)
ps_ss = dgllb.common.compute_molecule_number_distribution_steady_state_exact(
    k_ref, W, dW
)
Ns_mol = jnp.arange(len(ps_ss))
N_ref_avg = jnp.sum(Ns_mol*ps_ss)

##################################### data #####################################
key, subkey = jax.random.split(key)
Nss_ref_s = dgllb.score.sample_trajectories__steps(
    k_ref, Ns_eval, N_init, N_runs, params_common, subkey
)
Nss_refm_s = dgllb.score.sample_trajectories__steps(
    k_ref/2, Ns_eval, N_init, N_runs, params_common, subkey
)
Nss_refp_s = dgllb.score.sample_trajectories__steps(
    k_ref*2, Ns_eval, N_init, N_runs, params_common, subkey
)
index = jnp.argmax(jnp.array(Ns_eval))


def sample_trajectories__stationary(
    k, N_steps, N_init, N_runs, params_common, key
):
    key, subkey = jax.random.split(key)
    Nss_0 = dgllb.score.sample_trajectories__steps(
        k, (N_steps,), N_init, N_runs//2, params_common, subkey
    )
    Ns_0 = Nss_0[:,-1]
    key, subkey = jax.random.split(key)
    Nss_1 = dgllb.score.sample_trajectories__steps(
        k, (N_steps+1,), N_init, N_runs//2, params_common, subkey
    )
    Ns_1 = Nss_1[:,-1]
    _, rtots_0 = jax.vmap(
        dgllb.common.compute_rates,
        in_axes=(None, 0, None)
    )(
        k, Ns_0, params_common
    )
    _, rtots_1 = jax.vmap(
        dgllb.common.compute_rates,
        in_axes=(None, 0, None)
    )(
        k, Ns_1, params_common
    )
    # compute the lifetime-weighted histogram
    hist_key = jnp.unique(jnp.array([Ns_0, Ns_1]).flatten())
    hist_val = jnp.array(
        [jnp.sum((Ns_0 == N_mol)/rtots_0)+jnp.sum((Ns_1 == N_mol)/rtots_1)\
            for N_mol in hist_key]
    )
    hist_val /= (jnp.sum(1/rtots_0) + jnp.sum(1/rtots_1))

    return hist_key, hist_val


histkey_ref, histval_ref = sample_trajectories__stationary(
    k_ref, Ns_eval[-1], N_init, N_runs, params_common, key
)
histkey_refm, histval_refm = sample_trajectories__stationary(
    k_ref/2, Ns_eval[-1], N_init, N_runs, params_common, key
)
histkey_refp, histval_refp = sample_trajectories__stationary(
    k_ref*2, Ns_eval[-1], N_init, N_runs, params_common, key
)

########################### plot trajectories step #############################
fig = plt.figure(figsize=(fig_width,fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(Ns_eval, jnp.mean(Nss_ref_s, axis=0), color='param1', label=r'$k = k_{\rm ref}$')
ax.fill_between(Ns_eval, \
                jnp.mean(Nss_ref_s, axis=0)-jnp.std(Nss_ref_s, axis=0), \
                jnp.mean(Nss_ref_s, axis=0)+jnp.std(Nss_ref_s, axis=0), \
                alpha=0.3, color='param1')
ax.errorbar(Ns_eval[index], jnp.mean(Nss_ref_s, axis=0)[index],
           jnp.std(Nss_ref_s, axis=0)[index], color='param1', marker='s', capsize=3)

ax.plot(Ns_eval, jnp.mean(Nss_refm_s, axis=0), color='param0', label=r'$k = k_{\rm ref}/2$')
ax.fill_between(Ns_eval, \
                jnp.mean(Nss_refm_s, axis=0)-jnp.std(Nss_refm_s, axis=0), \
                jnp.mean(Nss_refm_s, axis=0)+jnp.std(Nss_refm_s, axis=0), \
                alpha=0.3, color='param0')
ax.errorbar(Ns_eval[index], jnp.mean(Nss_refm_s, axis=0)[index],
           jnp.std(Nss_refm_s, axis=0)[index], color='param0', marker='s', capsize=3)

ax.plot(Ns_eval, jnp.mean(Nss_refp_s, axis=0), color='param2', label=r'$k = 2 k_{\rm ref}$')
ax.fill_between(Ns_eval, \
                jnp.mean(Nss_refp_s, axis=0)-jnp.std(Nss_refp_s, axis=0), \
                jnp.mean(Nss_refp_s, axis=0)+jnp.std(Nss_refp_s, axis=0), \
                alpha=0.3, color='param2')
ax.errorbar(Ns_eval[index], jnp.mean(Nss_refp_s, axis=0)[index],
           jnp.std(Nss_refp_s, axis=0)[index], color='param2', marker='s', capsize=3)

ax.set_xlabel(r'number of Gillespie steps $s$')
ax.set_ylabel(r"count of complex A-B")
ax.legend(loc=4)
fig.savefig('./general_stepevolution.pdf')

######################## plot steady state distribution ########################
fig = plt.figure(figsize=(fig_width,fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.bar(histkey_ref, histval_ref, \
       width=0.5, align='center', color='param1')
ax.plot(Ns_mol[int(histkey_ref[0]):int(histkey_ref[-1]+1)],
        ps_ss[int(histkey_ref[0]):int(histkey_ref[-1]+1)],
        linestyle='dashed', color='black')
ax.set_xlabel("count of complex A-B")
ax.set_ylabel('probability')
fig.savefig('./general_steadystate.pdf')
