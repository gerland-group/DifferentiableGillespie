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

############################### system parameters ##############################
kp_ref = 200.
Kd_ref = 200./30
n_ref = 3.
ks_ref = jnp.array([kp_ref, Kd_ref, n_ref])
V_ref = 1.
params_common = V_ref

############################ simulation parameters #############################
N_runs_ref = 50_000
N_runs_in = 1000
N_runs_out = 50
tau_mol = 0.3
tau_time = 5e-2
incl_timecontrib = True
use_timescore = True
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

################### functions to generate the variance data ####################
def evaluate_grad_loss__gsst(ks, key):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_out)
    mses, dmses = jax.vmap(
        dgllr.gsst.compute_mse_and_grad,
        in_axes=(None, None, None, None, None, None, None, 0)
    )(
        ks, ts_eval, N_init_ref, Ns_eval_ref_avg, N_runs_in, params_common, params_gsst, subkeys
    )
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_in)
    _, Nss, n_steps, pss = jax.vmap(
        dgllr.gsst.multiple_steps__times___return_all,
        in_axes=(None, None, None, None, None, 0)
    )(
        ks, ts_eval, N_init_ref, params_common, params_gsst, subkeys
    )
    Ns_avg = jnp.mean(Nss, axis=0)
    Ns_std = jnp.std(Nss, axis=0)
    ps_avg = jnp.mean(pss, axis=0)
    return  jnp.mean(mses, axis=0), jnp.std(mses, axis=0), \
            jnp.mean(dmses, axis=0), jnp.std(dmses, axis=0), \
            Ns_avg, Ns_std, ps_avg, n_steps

def evaluate_grad_loss__sf(ks, key):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_out)
    mses, dmses = jax.vmap(
        dgllr.score.compute_mse_and_grad,
        in_axes=(None, None, None, None, None, None, None, 0)
    )(
        ks, ts_eval, N_init_ref, Ns_eval_ref_avg, N_runs_in, params_common, use_timescore, subkeys
    )
    return  jnp.mean(mses, axis=0), jnp.std(mses, axis=0), \
            jnp.mean(dmses, axis=0), jnp.std(dmses, axis=0)


############################ generate variance data ############################
Kds = Kd_ref * jnp.logspace(-1, 1, 12)
kp = kp_ref

Ns_avgs = []
Ns_stds = []
ps_avgs = []
ns_steps = []

mse_avgs_gsst = []
mse_stds_gsst = []
dmse_avgs_gsst = []
dmse_stds_gsst = []

mse_avgs_sf = []
mse_stds_sf = []
dmse_avgs_sf = []
dmse_stds_sf = []

for Kd in tqdm.tqdm(Kds, total=len(Kds)):
    key, subkey = jax.random.split(key)
    mse_avg_gsst, mse_std_gsst, dmse_avg_gsst, dmse_std_gsst, Ns_avg, Ns_std, ps_avg, n_steps = \
        evaluate_grad_loss__gsst(jnp.array([kp, Kd, n_ref]), subkey)
    key, subkey = jax.random.split(key)
    mse_avg_sf, mse_std_sf, dmse_avg_sf, dmse_std_sf = \
        evaluate_grad_loss__sf(jnp.array([kp, Kd, n_ref]), subkey)

    Ns_avgs.append(Ns_avg)
    Ns_stds.append(Ns_std)
    ps_avgs.append(ps_avg)
    ns_steps.append(n_steps)

    mse_avgs_gsst.append(mse_avg_gsst)
    mse_stds_gsst.append(mse_std_gsst)
    dmse_avgs_gsst.append(dmse_avg_gsst)
    dmse_stds_gsst.append(dmse_std_gsst)

    mse_avgs_sf.append(mse_avg_sf)
    mse_stds_sf.append(mse_std_sf)
    dmse_avgs_sf.append(dmse_avg_sf)
    dmse_stds_sf.append(dmse_std_sf)


Ns_avgs = jnp.array(Ns_avgs)
Ns_stds = jnp.array(Ns_stds)
ps_avgs = jnp.array(ps_avgs)
ns_steps = jnp.array(ns_steps)

mse_avgs_gsst = jnp.array(mse_avgs_gsst)
mse_stds_gsst = jnp.array(mse_stds_gsst)
dmse_avgs_gsst = jnp.array(dmse_avgs_gsst)
dmse_stds_gsst = jnp.array(dmse_stds_gsst)

mse_avgs_sf = jnp.array(mse_avgs_sf)
mse_stds_sf = jnp.array(mse_stds_sf)
dmse_avgs_sf = jnp.array(dmse_avgs_sf)
dmse_stds_sf = jnp.array(dmse_stds_sf)


############### compare finite difference and estimated gradient ###############
dmse_fd = (mse_avgs_sf[1:]-mse_avgs_sf[0:-1])/(Kds[1:]-Kds[0:-1])
Kds_fd = (Kds[1:]+Kds[0:-1])/2

fig = plt.figure(figsize=(fig_width,fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(Kds_fd, Kds_fd*dmse_fd, label='finite diff.')
ax.plot(Kds, Kds*dmse_avgs_gsst[:,1], label='GSST', linestyle='', marker='s')
ax.plot(Kds, Kds*dmse_avgs_sf[:,1], label='SF', linestyle='', marker='s')
ax.set_xscale("log")
ax.set_xlabel(r'binding affinity $K_{\rm d}$')
ax.set_ylabel(r'${\rm d} \mathcal{L} / {\rm d} K_{\rm d}$')
plt.show()


############################## plot variance data ##############################
# absolute variance
fig = plt.figure(figsize=(fig_width,fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(Kds, dmse_stds_gsst[:,1]**2, marker='s', linestyle='', color='gsst0', \
        label='GS-ST')
ax.plot(Kds, dmse_stds_sf[:,1]**2, marker='s', linestyle='', color='sf', \
        label='SF')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel(r'dissociation constant $K_{\rm d}$')
ax.set_ylabel(r'$\operatorname{Var}[{\rm d} \mathcal{L} / {\rm d} K_{\rm d}]$ ')
ax.legend(handletextpad=0.5, handlelength=0.5, bbox_to_anchor=(1.03,1.03), loc=1)
fig.savefig('./gsst_vs_sf__absvar_dLdKd__fixed_kref__varying_Kd.pdf')
plt.show()
