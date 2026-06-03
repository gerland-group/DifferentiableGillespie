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
fig_width = pagewidth_inch * 1/4
fig_height = pagewidth_inch * 1/4

############################## system parameters ###############################
N_A_tot = 200
N_B_tot = 200
V = 20.
k_ref = N_A_tot/(2*V)
params_common = (N_A_tot, N_B_tot, V)
N_init = 0

############################# sampling parameters ##############################
N_runs = 10_000
ts_eval = jnp.arange(0., 0.105, 0.005)
key = jax.random.PRNGKey(0)

##################################### data #####################################
key, subkey = jax.random.split(key)
tss_ref, Nss_ref_t = dgllb.score.sample_trajectories__times(
    k_ref, ts_eval, N_init, N_runs, params_common, subkey
)
tss_refm, Nss_refm_t = dgllb.score.sample_trajectories__times(
    k_ref/10, ts_eval, N_init, N_runs, params_common, subkey
)
tss_refp, Nss_refp_t = dgllb.score.sample_trajectories__times(
    k_ref*10, ts_eval, N_init, N_runs, params_common, subkey
)
index = int(jnp.argmax(jnp.array(ts_eval)))

############################ plot trajectories time #############################
fig = plt.figure(figsize=(fig_width,fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(ts_eval, jnp.mean(Nss_refm_t, axis=0), color='param0', label=r'$k_{\rm ref}/10$')
ax.fill_between(ts_eval, \
                jnp.mean(Nss_refm_t, axis=0)-jnp.std(Nss_refm_t, axis=0), \
                jnp.mean(Nss_refm_t, axis=0)+jnp.std(Nss_refm_t, axis=0), \
                alpha=0.3, color='param0')
ax.errorbar(ts_eval[index], jnp.mean(Nss_refm_t, axis=0)[index],
           jnp.std(Nss_refm_t, axis=0)[index], color='param0', marker='s', capsize=3)

ax.plot(ts_eval, jnp.mean(Nss_ref_t, axis=0), color='param1', label=r'$k_{\rm ref}$')
ax.fill_between(ts_eval, \
                jnp.mean(Nss_ref_t, axis=0)-jnp.std(Nss_ref_t, axis=0), \
                jnp.mean(Nss_ref_t, axis=0)+jnp.std(Nss_ref_t, axis=0), \
                alpha=0.3, color='param1')
ax.errorbar(ts_eval[index], jnp.mean(Nss_ref_t, axis=0)[index],
           jnp.std(Nss_ref_t, axis=0)[index], color='param1', marker='s', capsize=3)

ax.plot(ts_eval, jnp.mean(Nss_refp_t, axis=0), color='param2', label=r'$10\,k_{\rm ref}$')
ax.fill_between(ts_eval, \
                jnp.mean(Nss_refp_t, axis=0)-jnp.std(Nss_refp_t, axis=0), \
                jnp.mean(Nss_refp_t, axis=0)+jnp.std(Nss_refp_t, axis=0), \
                alpha=0.3, color='param2')
ax.errorbar(ts_eval[index], jnp.mean(Nss_refp_t, axis=0)[index],
           jnp.std(Nss_refp_t, axis=0)[index], color='param2', marker='s', capsize=3)

ax.set_xlabel(r'time $t$')
ax.set_ylabel(r"count of complex A-B")
ax.legend(loc=2, bbox_to_anchor=(-0.03, 1.03), handlelength=0.8, handletextpad=0.6)
fig.savefig('./general_timeevolution.pdf')
