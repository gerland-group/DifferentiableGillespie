#!/bin/env python3

import jax
jax.config.update("jax_enable_x64", False)
import jax.numpy as jnp
import matplotlib.pyplot as plt
plt.style.use('../../../matplotlibrc')
import tqdm
import dgillespie.mycolors as mycolors

import dgillespie.bima as dgllb

def sample_dNss(k, Ns_steps, params_common, params_gsst, N_runs_in, key):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_in)
    _, dNss, _ = jax.vmap(
        jax.jacfwd(
            dgllb.gsst.multiple_steps__nsteps_given_steps__sample_Ninit,
            argnums=0
        ),
        in_axes=(None, None, None, None, 0)
    )(
        k, Ns_steps, params_common, params_gsst, subkeys
    )
    return dNss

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
Ns_steps = tuple([0,10,100,750])

############################# sampling parameters ##############################
N_runs_in = 100_000
N_runs_out = 10
tau_mol = 3e-3
tau_time = None
use_soft = False
incl_timecontrib = False
params_gsst = tau_mol, tau_time, use_soft, incl_timecontrib

############################ initialize randomness #############################
key = jax.random.PRNGKey(0)
key, subkey = jax.random.split(key)
subkeys = jax.random.split(subkey, N_runs_out)

dNsss = []
for subkey in tqdm.tqdm(subkeys, total=len(subkeys)):
    dNss = sample_dNss(k_ref, Ns_steps, params_common, params_gsst, N_runs_in, subkey)
    dNsss.append(dNss)
dNsss = jnp.array(dNsss)

dN2sss_sorted = jnp.sort(dNsss**2, axis=1, descending=True)
frac_samples = jnp.arange(1, dNsss.shape[1]+1)/dNsss.shape[1]

fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
for i in range(1,len(Ns_steps)):
    cum_contribss = jnp.cumsum(dN2sss_sorted[:,:,i], axis=1) / jnp.sum(dN2sss_sorted[:,:,i], axis=1)[:,None]
    cum_contribs_avg = jnp.mean(cum_contribss, axis=0)
    cum_contribs_std = jnp.std(cum_contribss, axis=0)
    ax.errorbar(frac_samples, cum_contribs_avg, cum_contribs_std, \
                marker='s', capsize=1, color=f'param{i-1}', \
                label=f's = {Ns_steps[i]}')
ax.set_xscale("log")
ax.set_xlabel("top fraction of samples kept")
ax.set_ylabel(r"fraction of $\langle M_s^2 \rangle$ explained")
ax.set_xlim([ax.get_xlim()[0], 5e-2])
ax.legend(loc=4, bbox_to_anchor=(1.03, -0.03))
fig.savefig('./contribution_rare_events.pdf')
