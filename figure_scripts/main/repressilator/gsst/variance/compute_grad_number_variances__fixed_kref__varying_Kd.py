#!/bin/env python3

from scipy.signal import find_peaks
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import tqdm

plt.style.use('../../../../matplotlibrc')

import dgillespie.mycolors as mycolors
import dgillespie.repr as dgllr

########################### properties for plotting ############################
columnwidth_inch = 3.4 # single column width in RevTeX (in inches)
pagewidth_inch = 7.0 # double column width in RevTeX (in inches)
fig_width = pagewidth_inch * 1/3
fig_height = pagewidth_inch * 1/3 * 0.7

############################### system parameters ##############################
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

tau_mol = 0.3
tau_time = 5e-2
incl_timecontrib = True
params_gsst = (tau_mol, tau_time, False, incl_timecontrib)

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
_, Nss_ref = jax.vmap(
    dgllr.gsst.multiple_steps__times,
    in_axes=(None, None, None, None, None, 0)
)(
    ks_ref, ts_eval, N_init_ref, params_common, params_gsst, subkeys
)
Ns_eval_ref_avg = jnp.mean(Nss_ref, axis=0)
Ns_eval_ref_avg = jnp.where(Ns_eval_ref_avg==0, 1e-20, Ns_eval_ref_avg)

##################### functions to evaluate the variances ######################
def compute_N_and_dN_for_Nssteps__inner(
    ks, Ns_steps, N_init, N_runs, params_common, params_gsst, key
):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)
    ts, Ns = jax.vmap(
        dgllr.gsst.multiple_step__nsteps_given_steps,
        in_axes=(None, None, None, None, None, 0)
    )(
        ks, Ns_steps, N_init, params_common, params_gsst, subkeys
    )
    _, dNs = jax.vmap(jax.jacfwd(
        dgllr.gsst.multiple_step__nsteps_given_steps, argnums=0),
        in_axes=(None, None, None, None, None, 0)
    )(
        ks, Ns_steps, N_init, params_common, params_gsst, subkeys
    )
    return jnp.mean(ts, axis=0), jnp.mean(Ns, axis=0), jnp.var(Ns, axis=0), \
           jnp.mean(dNs, axis=0), jnp.var(dNs, axis=0)

def compute_N_and_dN_for_Nssteps__outer(
    ks, Ns_steps, N_init, N_runs_out, N_runs_in, params_common, params_gsst, key
):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_out)
    ts_avgs, Ns_avgs, Ns_vars, dNs_avgs, dNs_vars = jax.vmap(
        compute_N_and_dN_for_Nssteps__inner,
        in_axes=(None, None, None, None, None, None, 0)
    )(
        ks, Ns_steps, N_init, N_runs_in, params_common, params_gsst, subkeys
    )
    ts_avg_avg = jnp.mean(ts_avgs, axis=0)
    Ns_avg_avg = jnp.mean(Ns_avgs, axis=0)
    Ns_avg_std = jnp.std(Ns_avgs, axis=0)
    dNs_avg_avg = jnp.mean(dNs_avgs, axis=0)
    dNs_avg_std = jnp.std(dNs_avgs, axis=0)
    dNs_var_avg = jnp.mean(dNs_vars, axis=0)
    dNs_var_std = jnp.std(dNs_vars, axis=0)
    return ts_avg_avg, Ns_avg_avg, Ns_avg_std, \
           dNs_avg_avg, dNs_avg_std, dNs_var_avg, dNs_var_std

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
            params_common, params_gsst, subkey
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
ax.set_title("GS-ST")
for i in range(3):
    ax.errorbar(Kds, dNs_var_avgs[:,1,i,1], dNs_var_stds[:,1,i,1],
                 color=f'param{i}', marker='s', linestyle='',
                 label=f'prot. {i+1}', capsize=3)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(r"dissociation constant $K_{\rm d}$")
ax.set_ylabel(r'$\operatorname{Var}[\,{\rm d} (\Delta N) / {\rm d} K_{\rm d}\,]$')
ax.legend(handletextpad=0.5, handlelength=0.5, bbox_to_anchor=(1.05, 1.1), loc=1)
fig.savefig('./gsst__absvar_dNdKd__fixed_kref__varying_Kd.pdf')
plt.show()
