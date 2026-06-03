#!/bin/env python3

from scipy.signal import find_peaks
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

plt.style.use('../../../matplotlibrc')

import dgillespie.mycolors as mycolors
import dgillespie.repr as dgllr

########################### properties for plotting ############################
columnwidth_inch = 3.4 # single column width in RevTeX (in inches)
pagewidth_inch = 7.0 # double column width in RevTeX (in inches)
fig_width = pagewidth_inch * 1/4 * 1.25
fig_height = pagewidth_inch * 1/4

############################## system parameters ###############################
kp_ref = 100.
Kd_ref = 10.
n_ref = 3.
V_ref = 1.
ks_ref = jnp.array([kp_ref, Kd_ref, n_ref])
params_common = V_ref

############### integration of mean field for initial conditions ###############
ts, phis = dgllr.meanfield.integrate_meanfield(
    ks_ref, np.array([1.,0.,0.]), 100
)

# identify the period of the reference parameter set
peaks, _ = find_peaks(phis[:, 1], height=None, distance=None, prominence=0.1)
period = ts[peaks[-1]]-ts[peaks[-2]]

# identify the inital condition for the Gillespie simulation
N_init_ref = np.round(phis[peaks[-1]] * V_ref, 0)

############################ simulation parameters #############################
t_max = 1.05*period
ts_eval = jnp.linspace(0, t_max, 10)
ts_eval_cont = jnp.linspace(0, t_max, 100)
use_timescore = True
N_runs = 10_000

############################ construct the data set ############################
key = jax.random.PRNGKey(0)
key, subkey = jax.random.split(key)
subkeys = jax.random.split(subkey, N_runs)
dN_init = jnp.zeros((3,3))
tss, Nss, _ = jax.vmap(
    dgllr.score.multiple_steps__times,
    in_axes=(None, None, None, None, None, None, 0)
)(
    ks_ref, ts_eval, N_init_ref, dN_init, params_common, use_timescore, subkeys
)
tss_cont, Nss_cont, _ = jax.vmap(
    dgllr.score.multiple_steps__times,
    in_axes=(None, None, None, None, None, None, 0)
)(
    ks_ref, ts_eval_cont, N_init_ref, dN_init, params_common, use_timescore, subkeys
)

################################ plot the data #################################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
colors = ['param0', 'param1', 'param2']
for i in range(len(N_init_ref)):
    ax.errorbar(ts_eval, jnp.mean(Nss, axis=0)[:,i], jnp.std(Nss, axis=0)[:,i],
                marker='s', capsize=3, color=colors[i], linestyle='')
    ax.fill_between(ts_eval_cont,
                    jnp.mean(Nss_cont, axis=0)[:,i]-jnp.std(Nss_cont, axis=0)[:,i], \
                    jnp.mean(Nss_cont, axis=0)[:,i]+jnp.std(Nss_cont, axis=0)[:,i],
                    color=colors[i], alpha=0.3)
    ax.plot(ts_eval_cont, jnp.mean(Nss_cont, axis=0)[:,i], color=colors[i])
ax.set_xlabel(r'time $t$')
ax.set_ylabel(r'count of proteins')
# ax.legend()
fig.savefig('./timeevolution.pdf')
