#!/bin/env python3

from scipy.signal import find_peaks
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import tqdm

plt.style.use('../../../matplotlibrc')

import dgillespie.mycolors as mycolors
import dgillespie.repr as dgllr

########################### properties for plotting ############################
columnwidth_inch = 3.4 # single column width in RevTeX (in inches)
pagewidth_inch = 7.0 # double column width in RevTeX (in inches)
fig_width = pagewidth_inch * 1/3
fig_height = pagewidth_inch * 1/3 * 0.7

############################ mean field description ############################
kp_ref = 200.
Kd_ref = 200/30
n_ref = 3.
ks_ref = jnp.array([kp_ref, Kd_ref, n_ref])
V_ref = 1.
params_common = V_ref

############################ simulation parameters #############################
N_runs_ref = 50_000
N_runs_in = 10_000
N_runs_out = 100

dN_init = jnp.zeros((3,3))
use_timescore = True

key = jax.random.PRNGKey(0)

############### integration of mean field for initial conditions ###############
ts, phis = dgllr.meanfield.integrate_meanfield(
    ks_ref, np.array([1.,0.,0.]), 100
)

# identify the period of the reference parameter set
peaks, _ = find_peaks(phis[:, 1], height=None, distance=None, prominence=0.1)
period = ts[peaks[-1]]-ts[peaks[-2]]

# identify the inital condition for the Gillespie simulation
N_init_ref = np.round(phis[peaks[-1]] * V_ref, 0)

t_max = period
ts_eval = jnp.linspace(0, t_max, 10)
key, subkey = jax.random.split(key)
subkeys = jax.random.split(subkey, N_runs_ref)
_, Nss_ref, _ = jax.vmap(
    dgllr.score.multiple_steps__times,
    in_axes=(None, None, None, None, None, None, 0)
)(
    ks_ref, ts_eval, N_init_ref, dN_init, params_common, use_timescore, subkeys
)
Ns_eval_ref_avg = jnp.mean(Nss_ref, axis=0)
Ns_eval_ref_avg = jnp.where(Ns_eval_ref_avg==0, 1e-20, Ns_eval_ref_avg)

##################### functions to evaluate the variances ######################
def compute_N_and_dN_for_Nssteps__inner(
    ks, Ns_steps, N_init, N_runs, params_common, use_timescore, key
):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)
    tss, Nss, scoress = jax.vmap(
        dgllr.score.multiple_step__nsteps_given_steps,
        in_axes=(None, None, None, None, None, None, 0)
    )(
        ks, Ns_steps, N_init, dN_init, params_common, use_timescore, subkeys
    )
    Ns_avg = jnp.mean(Nss, axis=0)
    Ns_avglo = dgllr.common.leave_out_mean(Nss, Ns_avg, axis=0)
    dNs_avg = jnp.einsum('rsk,rsi->sik', scoress, (Nss - Ns_avglo))/N_runs
    dNs_var = jnp.einsum('rsk,rsi->sik', scoress**2, (Nss - Ns_avglo)**2)/N_runs \
              - dNs_avg**2
    return jnp.mean(tss, axis=0), jnp.mean(Nss, axis=0), jnp.var(Nss, axis=0), \
           dNs_avg, dNs_var

def compute_N_and_dN_for_Nssteps__outer(
    ks, Ns_steps, N_init, N_runs_out, N_runs_in, params_common, use_timescore, key
):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_out)
    ts_avgs, Ns_avgs, Ns_vars, dNs_avgs, dNs_vars = jax.vmap(
        compute_N_and_dN_for_Nssteps__inner,
        in_axes=(None, None, None, None, None, None, 0)
    )(
        ks, Ns_steps, N_init, N_runs_in, params_common, use_timescore, subkeys
    )
    ts_avg_avg = jnp.mean(ts_avgs, axis=0)
    Ns_avg_avg = jnp.mean(Ns_avgs, axis=0)
    Ns_avg_std = jnp.std(Ns_avgs, axis=0)
    dNs_avg_avg = jnp.mean(dNs_avgs, axis=0)
    dNs_avg_std = jnp.std(dNs_avgs, axis=0)
    dNs_var_avg = jnp.mean(dNs_vars, axis=0)
    dNs_var_std = jnp.std(dNs_vars, axis=0)
    return ts_avg_avg, Ns_avg_avg, Ns_avg_std, dNs_avg_avg, dNs_avg_std, dNs_var_avg, dNs_var_std

############################## generate the data ###############################
Kds = Kd_ref * jnp.logspace(-1, 1, 9)
kp = kp_ref

Ns_steps = (0,1)

ts_avg_avgs = []
Ns_avg_avgs = []
Ns_avg_stds = []
dNs_avg_avgs = []
dNs_avg_stds = []
dNs_var_avgs = []
dNs_var_stds = []

for Kd in tqdm.tqdm(Kds, total=len(Kds)):
    key, subkey = jax.random.split(key)
    ts_avg_avg, Ns_avg_avg, Ns_avg_std, dNs_avg_avg, dNs_avg_std, dNs_var_avg, dNs_var_std = \
        compute_N_and_dN_for_Nssteps__outer(
            jnp.array([kp, Kd, n_ref]), Ns_steps, N_init_ref, N_runs_out, N_runs_in,
            params_common, use_timescore, subkey
        )
    ts_avg_avgs.append(ts_avg_avg)
    Ns_avg_avgs.append(Ns_avg_avg)
    Ns_avg_stds.append(Ns_avg_std)
    dNs_avg_avgs.append(dNs_avg_avg)
    dNs_avg_stds.append(dNs_avg_std)
    dNs_var_avgs.append(dNs_var_avg)
    dNs_var_stds.append(dNs_var_std)

ts_avg_avgs = jnp.array(ts_avg_avgs)
Ns_avg_avgs = jnp.array(Ns_avg_avgs)
Ns_avg_stds = jnp.array(Ns_avg_stds)
dNs_avg_avgs = jnp.array(dNs_avg_avgs)
dNs_avg_stds = jnp.array(dNs_avg_stds)
dNs_var_avgs = jnp.array(dNs_var_avgs)
dNs_var_stds = jnp.array(dNs_var_stds)

######################### plot initial variance vs Kd #########################
fig = plt.figure(figsize=(fig_width,fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.set_title("SF")
for i in range(3):
    ax.errorbar(Kds, dNs_var_avgs[:,1,i,1], dNs_var_stds[:,1,i,1],
                 color=f'param{i}', marker='s', linestyle='',
                 label=f'prot. {i+1}', capsize=3)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(r"dissociation constant $K_{\rm d}$")
ax.set_ylabel(r'$\operatorname{Var}[\,{\rm d} (\Delta N) / {\rm d} K_{\rm d}\,]$')
ax.legend(handletextpad=0.5, handlelength=0.5, bbox_to_anchor=(1.05, 1.1), loc=1)
fig.savefig('./sf__absvar_dNdKd__fixed_kref__varying_Kd.pdf')
plt.show()
