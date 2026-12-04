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
ts_eval = jnp.array([0.02, 0.10, 0.25])

############################# sampling parameters ##############################
use_time_score = True
N_runs_in = 50_000
N_runs_out = 50

key = jax.random.PRNGKey(0)

############################# compute analytical N #############################
dNss_ana_interp = []
for t_eval in ts_eval:
    dNs_ana_interp, _ = jax.vmap(
        jax.jacfwd(
            dgllb.common.compute_molecule_number_distribution_exact,
            argnums=0
        ),
        in_axes=(0, None, None)
    )(
        ks, t_eval, params_common
    )
    dNss_ana_interp.append(dNs_ana_interp)
dNss_ana_interp = jnp.array(dNss_ana_interp).T

############################### run simulations ################################
dNss_avg_avg = jnp.zeros((len(ks), len(ts_eval)))
dNss_avg_std = jnp.zeros((len(ks), len(ts_eval)))

for ik, k in tqdm.tqdm(enumerate(ks), total=len(ks)):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_out)
    _, _, dNs_avgs, _ = jax.vmap(
        dgllb.ap.compute_Nfinal_and_dNfinal__times, 
        in_axes=(None, None, None, None, None, None, 0)
    )(
        k, N_init, ts_eval, N_runs_in, params_common, use_time_score, subkeys
    )
    dNs_avg_avg = jnp.mean(dNs_avgs, axis=0)
    dNs_avg_std = jnp.std(dNs_avgs, axis=0)
    dNss_avg_avg = dNss_avg_avg.at[ik].set(dNs_avg_avg)
    dNss_avg_std = dNss_avg_std.at[ik].set(dNs_avg_std)


fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
for it in range(len(ts_eval)):
    ax.errorbar(ks, dNss_avg_avg[:,it]-dNss_ana_interp[:,it], dNss_avg_std[:,it], \
                marker='s', capsize=3, linestyle='', color='AP0')
ax.axhline(0., linestyle='dotted', color='black')
ax.set_xscale("log")
ax.set_xlabel('dissociation rate $k$')
ax.set_ylabel(
    r'$\langle G_{\rm AP}(N_t) \rangle - ({\rm d} \langle N(t) \rangle  / {\rm d} k)_{\rm ana.}$'
)
ax.yaxis.set_label_coords(-0.3, 0.45)
plt.savefig('./ap_grad.pdf')