#!/bin/env python3

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import tqdm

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
ks = jnp.logspace(jnp.log10(k_ref/2.5e2), jnp.log10(k_ref*2.5e2), 16)
ks_cont = jnp.logspace(jnp.log10(k_ref/2.5e2), jnp.log10(k_ref*2.5e2), 50)
t_final = 0.25

############################# sampling parameters ##############################
use_time_score = True
N_runs_in = 50_000
N_runs_out = 100

key = jax.random.PRNGKey(0)

########################### compute reference value ############################
N_ref_avg, _ = \
    dgllb.common.compute_molecule_number_distribution_exact(k_ref, t_final, params_common)

############################# compute analytical N #############################
dNs_ana, _ = jax.vmap(
    jax.jacfwd(
        dgllb.common.compute_molecule_number_distribution_exact,
        argnums=0
    ),
    in_axes=(0, None, None)
)(
    ks_cont, t_final, params_common
)

############################### run simulations ################################
dNs_avg_avg = jnp.zeros_like(ks)
dNs_avg_std = jnp.zeros_like(ks)

for ik, k in tqdm.tqdm(enumerate(ks), total=len(ks)):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_out)
    _, _, dN_avgs, dN_stds = jax.vmap(
        dgllb.score.compute_Nfinal_and_dNfinal__times,
        in_axes=(None, None, None, None, None, None, 0)
    )(
        k, N_init, jnp.array([t_final]), N_runs_in, params_common, use_time_score, subkeys
    )
    dN_avg_avg = jnp.mean(dN_avgs, axis=0)[0]
    dN_avg_std = jnp.std(dN_avgs, axis=0)[0]
    dNs_avg_avg = dNs_avg_avg.at[ik].set(dN_avg_avg)
    dNs_avg_std = dNs_avg_std.at[ik].set(dN_avg_std)

dNs_ana_interp = jnp.interp(ks, ks_cont, dNs_ana)

fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
#ax.plot(ks_cont, dNs_ana, linestyle='dashed', color='black')
ax.errorbar(ks, dNs_avg_avg-dNs_ana_interp, dNs_avg_std, \
            marker='s', capsize=3, linestyle='', color='SF0')
ax.axhline(0., linestyle='dotted', color='black')
ax.set_xscale("log")
ax.set_xlabel('dissociation rate $k$')
ax.set_ylabel(
    r'$\langle G_{\rm SF}(N_t) \rangle - ({\rm d} \langle N(t) \rangle  / {\rm d} k)_{\rm ana.}$'
)
ax.yaxis.set_label_coords(-0.3, 0.45)
plt.savefig('./sf_grad.pdf')