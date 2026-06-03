#!/bin/env python3

import jax
import jax.numpy as jnp

jax.config.update('jax_enable_x64', True)
import numpy as np
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
plt.style.use('../../../matplotlibrc')
import dgillespie.mycolors as mycolors

import dgillespie.repr as dgllr


########################### properties for plotting ############################
columnwidth_inch = 3.4 # single column width in RevTeX (in inches)
pagewidth_inch = 7.0 # double column width in RevTeX (in inches)
fig_width = pagewidth_inch * 1/4
fig_height = pagewidth_inch * 1/4

############################## system parameters ###############################
kp_ref_0 = 0.
Kd_ref_0 = 0.
n_ref = 3.
V_ref = 1.
params_common = V_ref

############################# estimator parameters #############################
params_gsst_30 = (0.30, 5e-2, False, True)
params_gsst_75 = (0.75, 5e-2, False, True)
use_timescore = True
N_runs = 1000
N_runs_ref = 50_000
key = jax.random.PRNGKey(100)

############################### run optimization ###############################
def perform_fit__GSST(ks_ref, ks_init, params_gsst, key):
    # integrate the mean-field ode for the reference parameter set
    ts, phis = dgllr.meanfield.integrate_meanfield(
        ks_ref, np.array([1.,0.,0.]), 100
    )

    # identify the period of the reference parameter set
    peaks, _ = find_peaks(phis[:, 1], height=None, distance=None, prominence=0.1)
    period = ts[peaks[-1]]-ts[peaks[-2]]

    # identify the inital condition for the Gillespie simulation
    N_init_ref = np.round(phis[peaks[-1]] * V_ref, 0)
    N_init_ref = np.where(N_init_ref == 0, 1, N_init_ref)

    # perform the Gillespie simulation for reference paraemeter set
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

    # perform the curve fit
    lr = 0.10
    N_steps = 500
    key, subkey = jax.random.split(key)
    n_steps, kslog_fin, mse_fin, kslogs_all, mses_all, dmses_all = \
        dgllr.gsst.optimize_via_sdg__full_output(
            jnp.log(ks_init), ts_eval, N_init_ref, Ns_eval_ref_avg, N_runs, \
            params_common, params_gsst, lr, N_steps, key
    )
    ks_fin = jnp.exp(kslog_fin)
    ks_all = jnp.exp(kslogs_all)

    return ks_fin, mse_fin, n_steps, ks_all, mses_all, dmses_all


def perform_fit__SF(ks_ref, ks_init, key):
    # integrate the mean-field ode for the reference parameter set
    ts, phis = dgllr.meanfield.integrate_meanfield(
        ks_ref, np.array([1.,0.,0.]), 100
    )

    # identify the period of the reference parameter set
    peaks, _ = find_peaks(phis[:, 1], height=None, distance=None, prominence=0.1)
    period = ts[peaks[-1]]-ts[peaks[-2]]

    # identify the inital condition for the Gillespie simulation
    N_init_ref = np.round(phis[peaks[-1]] * V_ref, 0)
    N_init_ref = np.where(N_init_ref == 0, 1, N_init_ref)

    # perform the Gillespie simulation for reference paraemeter set
    t_max = period
    ts_eval = jnp.linspace(0, t_max, 10)
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_ref)
    _, Nss_ref, _ = jax.vmap(
        dgllr.score.multiple_steps__times,
        in_axes=(None, None, None, None, None, None, 0)
    )(
        ks_ref, ts_eval, N_init_ref, jnp.zeros((len(N_init_ref),len(ks_ref))), \
        params_common, use_timescore, subkeys
    )
    Ns_eval_ref_avg = jnp.mean(Nss_ref, axis=0)
    Ns_eval_ref_avg = jnp.where(Ns_eval_ref_avg==0, 1e-20, Ns_eval_ref_avg)

    # perform the curve fit
    lr = 0.10
    N_steps = 500
    key, subkey = jax.random.split(key)
    n_steps, kslog_fin, mse_fin, kslogs_all, mses_all, dmses_all = \
        dgllr.score.optimize_via_sdg__full_output(
            jnp.log(ks_init), ts_eval, N_init_ref, Ns_eval_ref_avg, N_runs, \
            params_common, use_timescore, lr, N_steps, key
    )
    ks_fin = jnp.exp(kslog_fin)
    ks_all = jnp.exp(kslogs_all)

    return ks_fin, mse_fin, n_steps, ks_all, mses_all, dmses_all


parameters = jnp.load('../../params__truth_init.py')

for i in [22]:
    ks_ref = jnp.array(parameters[0,i], dtype=jnp.float64)
    ks_init = jnp.array(parameters[1,i], dtype=jnp.float64)
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, 20)
    _, _, _, ksss_30, msess_30, dmsess_30 = jax.vmap(
        perform_fit__GSST, in_axes=(None, None, None, 0)
    )(
        ks_ref, ks_init, params_gsst_30, subkeys
    )
    _, _, _, ksss_75, msess_75, dmsess_75 = jax.vmap(
        perform_fit__GSST, in_axes=(None, None, None, 0)
    )(
        ks_ref, ks_init, params_gsst_75, subkeys
    )
    _, _, _, ksss_sf, msess_sf, dmsess_sf = jax.vmap(
        perform_fit__SF, in_axes=(None, None, 0)
    )(
        ks_ref, ks_init, subkeys
    )

kss_30_avg = jnp.mean(ksss_30, axis=0)
kss_30_std = jnp.std(ksss_30, axis=0)
kss_75_avg = jnp.mean(ksss_75, axis=0)
kss_75_std = jnp.std(ksss_75, axis=0)
kss_sf_avg = jnp.mean(ksss_sf, axis=0)
kss_sf_std = jnp.std(ksss_sf, axis=0)

dmselog_30_avg = jnp.mean(ksss_30[:,:,0:2] * dmsess_30[:,:,0:2], axis=0)
dmselog_30_std = jnp.std( ksss_30[:,:,0:2] * dmsess_30[:,:,0:2], axis=0)
dmselog_75_avg = jnp.mean(ksss_75[:,:,0:2] * dmsess_75[:,:,0:2], axis=0)
dmselog_75_std = jnp.std( ksss_75[:,:,0:2] * dmsess_75[:,:,0:2], axis=0)
dmselog_sf_avg = jnp.mean(ksss_sf[:,:,0:2] * dmsess_sf[:,:,0:2], axis=0)
dmselog_sf_std = jnp.std( ksss_sf[:,:,0:2] * dmsess_sf[:,:,0:2], axis=0)

################################## plot data ###################################
# plot d L / d log kp
fig = plt.figure(figsize=(fig_width,fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(jnp.arange(len(dmselog_30_avg)), dmselog_30_avg[:,0],
        color='gsst0', label='GS-ST\n'+r'@ $\tau = 0.30$')
ax.fill_between(jnp.arange(len(dmselog_30_avg)),
                dmselog_30_avg[:,0]-dmselog_30_std[:,0],
                dmselog_30_avg[:,0]+dmselog_30_std[:,0],
                alpha=0.3, color='gsst0')
ax.plot(jnp.arange(len(dmselog_75_avg)), dmselog_75_avg[:,0],
        color='gsst1', label='GS-ST\n'+r'@ $\tau = 0.75$')
ax.fill_between(jnp.arange(len(dmselog_75_avg)),
                dmselog_75_avg[:,0]-dmselog_75_std[:,0],
                dmselog_75_avg[:,0]+dmselog_75_std[:,0],
                alpha=0.3, color='gsst1')
ax.plot(jnp.arange(len(dmselog_sf_avg)), dmselog_sf_avg[:,0],
        color='sf', label='SF')
ax.fill_between(jnp.arange(len(dmselog_sf_avg)),
                dmselog_sf_avg[:,0]-dmselog_sf_std[:,0],
                dmselog_sf_avg[:,0]+dmselog_sf_std[:,0],
                alpha=0.3, color='sf')
ax.set_xlabel('optimization steps')
ax.set_ylabel(r'${\rm d} \mathcal{L} / {\rm d} \log k_{\rm p}$')
ax.legend(handletextpad=0.75, handlelength=1., loc=1, bbox_to_anchor=(1.03, 1.03))
fig.savefig('./gsst_vs_sf__optimization_trajectory__dLdkp.pdf')

# plot d L / d log Kd
fig = plt.figure(figsize=(fig_width,fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(jnp.arange(len(dmselog_30_avg)), dmselog_30_avg[:,1],
        color='gsst0', label='GS-ST\n'+r'@ $\tau = 0.30$')
ax.fill_between(jnp.arange(len(dmselog_30_avg)),
                dmselog_30_avg[:,1]-dmselog_30_std[:,1],
                dmselog_30_avg[:,1]+dmselog_30_std[:,1],
                alpha=0.3, color='gsst0')
ax.plot(jnp.arange(len(dmselog_75_avg)), dmselog_75_avg[:,1],
        color='gsst1', label='GS-ST\n'+r'@ $\tau = 0.75$')
ax.fill_between(jnp.arange(len(dmselog_75_avg)),
                dmselog_75_avg[:,1]-dmselog_75_std[:,1],
                dmselog_75_avg[:,1]+dmselog_75_std[:,1],
                alpha=0.3, color='gsst1')
ax.plot(jnp.arange(len(dmselog_sf_avg)), dmselog_sf_avg[:,1],
        color='sf', label='SF')
ax.fill_between(jnp.arange(len(dmselog_sf_avg)),
                dmselog_sf_avg[:,1]-dmselog_sf_std[:,1],
                dmselog_sf_avg[:,1]+dmselog_sf_std[:,1],
                alpha=0.3, color='sf')
ax.set_xlabel('optimization steps')
ax.set_ylabel(r'${\rm d} \mathcal{L} / {\rm d} \log K_{\rm d}$')
fig.savefig('./gsst_vs_sf__optimization_trajectory__dLdKd.pdf')

# plot kp
imax = jnp.max(jnp.array([
    jnp.argmax(jnp.isnan(kss_30_avg), axis=0)[0],
    jnp.argmax(jnp.isnan(kss_75_avg), axis=0)[0],
    jnp.argmax(jnp.isnan(kss_sf_avg), axis=0)[0],
]))

fig = plt.figure(figsize=(fig_width,fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(jnp.arange(len(kss_30_avg)), kss_30_avg[:,0],
        color='gsst0', label='GS-ST\n'+r'@ $\tau = 0.30$')
ax.fill_between(jnp.arange(len(kss_30_avg)),
                kss_30_avg[:,0]-kss_30_std[:,0],
                kss_30_avg[:,0]+kss_30_std[:,0],
                alpha=0.3, color='gsst0')
ax.plot(jnp.arange(len(kss_75_avg)), kss_75_avg[:,0],
        color='gsst1', label='GS-ST\n'+r'@ $\tau = 0.75$')
ax.fill_between(jnp.arange(len(kss_75_avg)),
                kss_75_avg[:,0]-kss_75_std[:,0],
                kss_75_avg[:,0]+kss_75_std[:,0],
                alpha=0.3, color='gsst1')
ax.plot(jnp.arange(len(kss_sf_avg)), kss_sf_avg[:,0],
        color='sf', label='SF')
ax.fill_between(jnp.arange(len(kss_sf_avg)),
                kss_sf_avg[:,0]-kss_sf_std[:,0],
                kss_sf_avg[:,0]+kss_sf_std[:,0],
                alpha=0.3, color='sf')
ax.plot(jnp.arange(imax), ks_ref[0]*jnp.ones(imax),
        color='black', linestyle='dotted')
ax.set_xlabel('optimization steps')
ax.set_ylabel(r'production rate $k_{\rm p}$')
fig.savefig('./gsst_vs_sf__optimization_trajectory__kp.pdf')

# plot Kd
fig = plt.figure(figsize=(fig_width,fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(jnp.arange(len(kss_30_avg)), kss_30_avg[:,1], \
        color='gsst0', )
ax.fill_between(jnp.arange(len(kss_30_avg)),
                kss_30_avg[:,1]-kss_30_std[:,1],
                kss_30_avg[:,1]+kss_30_std[:,1],
                alpha=0.3, color='gsst0')
ax.plot(jnp.arange(len(kss_75_avg)), kss_75_avg[:,1], color='gsst1')
ax.fill_between(jnp.arange(len(kss_75_avg)),
                kss_75_avg[:,1]-kss_75_std[:,1],
                kss_75_avg[:,1]+kss_75_std[:,1],
                alpha=0.3, color='gsst1')
ax.plot(jnp.arange(len(kss_sf_avg)), kss_sf_avg[:,1], color='sf')
ax.fill_between(jnp.arange(len(kss_sf_avg)),
                kss_sf_avg[:,1]-kss_sf_std[:,1],
                kss_sf_avg[:,1]+kss_sf_std[:,1],
                alpha=0.3, color='sf')
ax.plot(jnp.arange(imax), ks_ref[1]*jnp.ones(imax),
        color='black', linestyle='dotted')
ax.set_xlabel('optimization steps')
ax.set_ylabel(r'dissociation constant $K_{\rm d}$')
fig.savefig('./gsst_vs_sf__optimization_trajectory__Kd.pdf')
