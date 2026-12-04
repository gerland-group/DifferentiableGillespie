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
fig_width = pagewidth_inch * 1/3
fig_height = pagewidth_inch * 1/3 * 0.7

############################## system parameters ###############################

kp_ref = 200.
Kd_ref = 200./30.
n_ref = 3.
ks_ref = jnp.array([kp_ref, Kd_ref, n_ref])
V_ref = 1.
params_common = V_ref
dN_init = jnp.zeros((3,3))

############################ simulation parameters #############################
N_runs_ref = 50_000
N_runs_in = 10_000
N_runs_out = 100
tau_mol = 0.3
tau_time = 5e-2
incl_timecontrib = False
use_timescore = False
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
def compute_N_and_dN_for_Nssteps__inner__GSST(
    ks, Ns_steps, N_init, N_runs, params_common, params_gsst, key
):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs)
    tss, Nss = jax.vmap(
        dgllr.gsst.multiple_step__nsteps_given_steps,
        in_axes=(None, None, None, None, None, 0)
    )(
        ks, Ns_steps, N_init, params_common, params_gsst, subkeys
    )
    _, dNss = jax.vmap(jax.jacfwd(
        dgllr.gsst.multiple_step__nsteps_given_steps, argnums=0),
        in_axes=(None, None, None, None, None, 0)
    )(
        ks, Ns_steps, N_init, params_common, params_gsst, subkeys
    )
    return  jnp.mean(tss, axis=0), jnp.mean(Nss, axis=0), jnp.var(Nss, axis=0), \
            jnp.mean(dNss, axis=0), jnp.var(dNss, axis=0)


def compute_N_and_dN_for_Nssteps__outer__GSST(
    ks, Ns_steps, N_init, N_runs_out, N_runs_in, params_common, params_gsst, key
):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_out)
    ts_avgs, Ns_avgs, Ns_vars, dNs_avgs, dNs_vars = jax.vmap(
        compute_N_and_dN_for_Nssteps__inner__GSST,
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
    dNs_var_q10 = jnp.percentile(dNs_vars, q=10, axis=0)
    dNs_var_q90 = jnp.percentile(dNs_vars, q=90, axis=0)
    return  ts_avg_avg, Ns_avg_avg, Ns_avg_std, \
            dNs_avg_avg, dNs_avg_std, dNs_var_avg, dNs_var_q10, dNs_var_q90


def compute_N_and_dN_for_Nssteps__inner__SF(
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


def compute_N_and_dN_for_Nssteps__outer__SF(
    ks, Ns_steps, N_init, N_runs_out, N_runs_in, params_common, use_timescore, key
):
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_out)
    ts_avgs, Ns_avgs, Ns_vars, dNs_avgs, dNs_vars = jax.vmap(
        compute_N_and_dN_for_Nssteps__inner__SF,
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
    return  ts_avg_avg, Ns_avg_avg, Ns_avg_std, \
            dNs_avg_avg, dNs_avg_std, dNs_var_avg, dNs_var_std

############################### run simulations ################################
kp = kp_ref
Kdm1 = Kd_ref / 10
Kdp1 = Kd_ref * 10

Ns_steps = tuple([int(el) for el in jnp.array([0., *jnp.round(jnp.logspace(0, 4, 11), 0)])])

print('data for GSSTm1')
key, subkey = jax.random.split(key)
ts_avg_avg_GSm1, Ns_avg_avg_GSm1, Ns_avg_std_GSm1, \
dNs_avg_avg_GSm1, dNs_avg_std_GSm1, dNs_var_avg_GSm1, dNs_var_q10_GSm1, dNs_var_q90_GSm1 = \
    compute_N_and_dN_for_Nssteps__outer__GSST(
        jnp.array([kp, Kdm1, n_ref]), Ns_steps, N_init_ref, N_runs_out, N_runs_in,
        params_common, params_gsst, subkey
    )

print('data for GSSTp1')
key, subkey = jax.random.split(key)
ts_avg_avg_GSp1, Ns_avg_avg_GSp1, Ns_avg_std_GSp1, \
dNs_avg_avg_GSp1, dNs_avg_std_GSp1, dNs_var_avg_GSp1, dNs_var_q10_GSp1, dNs_var_q90_GSp1 = \
    compute_N_and_dN_for_Nssteps__outer__GSST(
        jnp.array([kp, Kdp1, n_ref]), Ns_steps, N_init_ref, N_runs_out, N_runs_in,
        params_common, params_gsst, subkey
    )

print('data for SFm1')
key, subkey = jax.random.split(key)
ts_avg_avg_SFm1, Ns_avg_avg_SFm1, Ns_avg_std_SFm1, \
dNs_avg_avg_SFm1, dNs_avg_std_SFm1, dNs_var_avg_SFm1, dNs_var_std_SFm1 = \
    compute_N_and_dN_for_Nssteps__outer__SF(
        jnp.array([kp, Kdm1, n_ref]), Ns_steps, N_init_ref, N_runs_out, N_runs_in,
        params_common, use_timescore, subkey
    )

i_max = len(Ns_steps)
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.errorbar(jnp.array(Ns_steps)[0:i_max],
            dNs_var_avg_GSm1[:i_max,0,1],
            jnp.array([
                dNs_var_q10_GSm1[:i_max,0,1],
                dNs_var_q90_GSm1[:i_max,0,1],
            ]),
            marker='s', capsize=3, linestyle='', color='gsst0',
            label=r'GS-ST @ $K_{\rm d} = 0.67$')
ax.errorbar(jnp.array(Ns_steps)[0:i_max],
            dNs_var_avg_GSp1[:i_max,0,1],
            jnp.array([
                dNs_var_q10_GSp1[:i_max,0,1],
                dNs_var_q90_GSp1[:i_max,0,1],
            ]),
            marker='s', capsize=3, linestyle='', color='gsst1',
            label=r'GS-ST @ $K_{\rm d} = 66.7$')
ax.errorbar(jnp.array(Ns_steps)[0:i_max], dNs_var_avg_SFm1[:i_max,0,1],
            dNs_var_std_SFm1[:i_max,0,1],
            marker='s', capsize=3, linestyle='', color='sf',
            label=r'SF @ $K_{\rm d} = 0.67$')
ax.set_yscale('log')
ax.set_xscale("log")
ax.set_xlabel(r"\# Gillespie steps $s$")
ax.set_ylabel(r'$\operatorname{Var}\,[{\rm d} N_s / {\rm d} K_{\rm d}]$')
ax.legend(handletextpad=0.6, handlelength=0.6)
fig.savefig('./gsst_vs_sf__var_dNdKd__Gillespie_steps.pdf')
