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
ts_eval = jnp.linspace(0, 3., 12)

############################# sampling parameters ##############################
N_runs_out = 10
N_runs_in = 10_000
taus_mol = jnp.array([3e-3, 3e-2])
tau_time = 2.5e-5
use_soft = False
incl_timecontrib_0 = False
incl_timecontrib_1 = True

############################ initialize randomness #############################
key = jax.random.PRNGKey(0)
key, subkey = jax.random.split(key)

######################### compute analytical gradient ##########################
W, dW = dgllb.common.construct_Wmatrix(k_ref, params_common)
dps_ss = jax.jacfwd(
    dgllb.common.compute_molecule_number_distribution_steady_state_exact,
    argnums=0
)(k_ref, W, dW)
dN_ana = jnp.sum( jnp.arange(0, N_A_tot+1, 1) * dps_ss)

############################# generate GSST data ###############################
Ns_avg_avg_GSSTs_0 = []
Ns_var_avg_GSSTs_0 = []
dNs_avg_avg_GSSTs_0 = []
dNs_avg_std_GSSTs_0 = []
dNs_var_avg_GSSTs_0 = []
dNs_var_std_GSSTs_0 = []
dNs_var_q05_GSSTs_0 = []
dNs_var_q95_GSSTs_0 = []

Ns_avg_avg_GSSTs_1 = []
Ns_var_avg_GSSTs_1 = []
dNs_avg_avg_GSSTs_1 = []
dNs_avg_std_GSSTs_1 = []
dNs_var_avg_GSSTs_1 = []
dNs_var_std_GSSTs_1 = []
dNs_var_q05_GSSTs_1 = []
dNs_var_q95_GSSTs_1 = []

for tau_mol in taus_mol:
    params_gsst_0 = tau_mol, tau_time, use_soft, incl_timecontrib_0
    params_gsst_1 = tau_mol, tau_time, use_soft, incl_timecontrib_1

    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_out)

    Ns_avgs_GSST_0, Ns_stds_GSST_0, dNs_avgs_GSST_0, dNs_stds_GSST_0 = jax.vmap(
        dgllb.gsst.compute_Nfinal_and_dNfinal__times__sample_Ninit,
        in_axes=(None, None, None, None, None, 0)
    )(
        k_ref, ts_eval, N_runs_in, params_common, params_gsst_0, subkeys
    )
    Ns_avg_avg_GSST_0 = jnp.mean(Ns_avgs_GSST_0, axis=0)
    Ns_var_avg_GSST_0 = jnp.mean(Ns_stds_GSST_0**2, axis=0)
    dNs_avg_avg_GSST_0 = jnp.mean(dNs_avgs_GSST_0, axis=0)
    dNs_avg_std_GSST_0 = jnp.std(dNs_avgs_GSST_0, axis=0)
    dNs_var_avg_GSST_0 = jnp.mean(dNs_stds_GSST_0**2, axis=0)
    dNs_var_std_GSST_0 = jnp.std(dNs_stds_GSST_0**2, axis=0)
    dNs_var_q05_GSST_0 = jnp.percentile(dNs_stds_GSST_0**2, q=10, axis=0)
    dNs_var_q95_GSST_0 = jnp.percentile(dNs_stds_GSST_0**2, q=90, axis=0)

    Ns_avg_avg_GSSTs_0.append(Ns_avg_avg_GSST_0)
    Ns_var_avg_GSSTs_0.append(Ns_var_avg_GSST_0)
    dNs_avg_avg_GSSTs_0.append(dNs_avg_avg_GSST_0)
    dNs_avg_std_GSSTs_0.append(dNs_avg_std_GSST_0)
    dNs_var_avg_GSSTs_0.append(dNs_var_avg_GSST_0)
    dNs_var_std_GSSTs_0.append(dNs_var_std_GSST_0)
    dNs_var_q05_GSSTs_0.append(dNs_var_q05_GSST_0)
    dNs_var_q95_GSSTs_0.append(dNs_var_q95_GSST_0)

    Ns_avgs_GSST_1, Ns_stds_GSST_1, dNs_avgs_GSST_1, dNs_stds_GSST_1 = jax.vmap(
        dgllb.gsst.compute_Nfinal_and_dNfinal__times__sample_Ninit,
        in_axes=(None, None, None, None, None, 0)
    )(
        k_ref, ts_eval, N_runs_in, params_common, params_gsst_1, subkeys
    )
    Ns_avg_avg_GSST_1 = jnp.mean(Ns_avgs_GSST_1, axis=0)
    Ns_var_avg_GSST_1 = jnp.mean(Ns_stds_GSST_1**2, axis=0)
    dNs_avg_avg_GSST_1 = jnp.mean(dNs_avgs_GSST_1, axis=0)
    dNs_avg_std_GSST_1 = jnp.std(dNs_avgs_GSST_1, axis=0)
    dNs_var_avg_GSST_1 = jnp.mean(dNs_stds_GSST_1**2, axis=0)
    dNs_var_std_GSST_1 = jnp.std(dNs_stds_GSST_1**2, axis=0)
    dNs_var_q05_GSST_1 = jnp.percentile(dNs_stds_GSST_1**2, q=10, axis=0)
    dNs_var_q95_GSST_1 = jnp.percentile(dNs_stds_GSST_1**2, q=90, axis=0)

    Ns_avg_avg_GSSTs_1.append(Ns_avg_avg_GSST_1)
    Ns_var_avg_GSSTs_1.append(Ns_var_avg_GSST_1)
    dNs_avg_avg_GSSTs_1.append(dNs_avg_avg_GSST_1)
    dNs_avg_std_GSSTs_1.append(dNs_avg_std_GSST_1)
    dNs_var_avg_GSSTs_1.append(dNs_var_avg_GSST_1)
    dNs_var_std_GSSTs_1.append(dNs_var_std_GSST_1)
    dNs_var_q05_GSSTs_1.append(dNs_var_q05_GSST_1)
    dNs_var_q95_GSSTs_1.append(dNs_var_q95_GSST_1)


def perform_fit__exp(xs, ys):
    zs = jnp.log(ys)
    xavg = jnp.mean(xs)
    zavg = jnp.mean(zs)
    l = jnp.mean( (xs-xavg) * (zs-zavg)) / jnp.mean((xs-xavg)**2)
    y0 = jnp.exp(zavg - l*xavg)
    return l, y0

def perform_fit__quad(xs, ys):
    # y = a x^2 + b x + c
    rs = jnp.array([jnp.sum(xs**2 * ys), jnp.sum(xs*ys), jnp.sum(ys)])
    x4sum = jnp.sum(xs**4)
    x3sum = jnp.sum(xs**3)
    x2sum = jnp.sum(xs**2)
    xsum = jnp.sum(xs)
    M = jnp.array([[x4sum, x3sum, x2sum],
                   [x3sum, x2sum, xsum],
                   [x2sum, xsum, len(xs)]])
    (a,b,c) = jnp.linalg.solve(M, rs)
    return (a,b,c)


######################## estimate variance analytically ########################
Ns_mol = jnp.arange(0, N_A_tot+1, 1)
W, dW = dgllb.common.construct_Wmatrix(k_ref, params_common)
ps_ss = dgllb.common.compute_molecule_number_distribution_steady_state_exact(
    k_ref, W, dW
)
_, drtots = jax.vmap(
    dgllb.common.compute_grad_rates_k,
    in_axes=(None, 0, None)
)(k_ref, Ns_mol, params_common)
_, rtots = jax.vmap(
    dgllb.common.compute_rates,
    in_axes=(None, 0, None)
)(k_ref, Ns_mol, params_common)
rtot_avg = jnp.sum(ps_ss * rtots)
drtotdk_avg = jnp.sum(ps_ss * drtots)

ps_ass = jax.vmap(
    dgllb.common.compute_probability,
    in_axes=(None, 0, None)
)(
    k_ref, Ns_mol, params_common
)
DeltaN_var_ana = 4 * jnp.sum(ps_ss * ps_ass * (1-ps_ass))

######################### variance scaling of gradient #########################
l, y0 = perform_fit__exp(jnp.array(ts_eval), dNs_var_avg_GSSTs_0[0])
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.set_title(r'GS-ST @ $\tau = 0.003$')
ax.errorbar(ts_eval, dNs_var_avg_GSSTs_0[0]/dN_ana**2,
            jnp.array([dNs_var_avg_GSSTs_0[0]-dNs_var_q05_GSSTs_0[0],
                       dNs_var_q95_GSSTs_0[0]-dNs_var_avg_GSSTs_0[0]])/dN_ana**2,
            marker='s', linestyle='', capsize=3,
            label='w/o TC', color='gsst1')
ax.errorbar(ts_eval, dNs_var_avg_GSSTs_1[0]/dN_ana**2,
            jnp.array([dNs_var_avg_GSSTs_1[0]-dNs_var_q05_GSSTs_1[0],
                       dNs_var_q95_GSSTs_1[0]-dNs_var_avg_GSSTs_1[0]])/dN_ana**2,
            marker='s', linestyle='', capsize=3,
            label='w/ TC', color='gsst0')
ax.errorbar(ts_eval, dNs_var_avg_GSSTs_0[1]/dN_ana**2,
            jnp.array([dNs_var_avg_GSSTs_0[1]-dNs_var_q05_GSSTs_0[1],
                       dNs_var_q95_GSSTs_0[1]-dNs_var_avg_GSSTs_0[1]])/dN_ana**2,
            marker='s', linestyle='', capsize=3,
            color='black', alpha=0.0)
ax.plot(ts_eval, y0*jnp.exp(l*jnp.array(ts_eval))/dN_ana**2, linestyle='dashed', color='black',
        label=r'$\sim e^{\lambda t}$')
ax.set_xlabel(r'time $t$')
ax.set_ylabel(r'rel. var. of $\mathcal{G}[N(t)]$')
ax.set_yscale('log')
ylims = ax.get_ylim()
handles, labels = ax.get_legend_handles_labels()
indcs = [1,2,0]
ax.legend(
    handles=[handles[idx] for idx in indcs], labels=[labels[idx] for idx in indcs],
    loc=4, bbox_to_anchor=(1.03, -0.03), handletextpad=0.5, handlelength=1.0
)
fig.savefig('./gsst_var_time__low_tau.pdf')

a,b,c = perform_fit__quad(ts_eval, dNs_var_avg_GSSTs_1[1])
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.set_title(r'GS-ST @ $\tau = 0.030$')
ax.errorbar(ts_eval, dNs_var_avg_GSSTs_0[1]/dN_ana**2,
            jnp.array([dNs_var_avg_GSSTs_0[1]-dNs_var_q05_GSSTs_0[1],
                       dNs_var_q95_GSSTs_0[1]-dNs_var_avg_GSSTs_0[1]])/dN_ana**2,
            marker='s', linestyle='', capsize=3,
            label='w/o TC', color='gsst1')
ax.errorbar(ts_eval, dNs_var_avg_GSSTs_1[1]/dN_ana**2,
            jnp.array([dNs_var_avg_GSSTs_1[1]-dNs_var_q05_GSSTs_1[1],
                       dNs_var_q95_GSSTs_1[1]-dNs_var_avg_GSSTs_1[1]])/dN_ana**2,
            marker='s', linestyle='', capsize=3,
            label='w/ TC', color='gsst0')
ax.plot(ts_eval, 3.8e-4 * jnp.ones_like(jnp.array(ts_eval)), linestyle='dashed', color='black')
ax.set_xlabel(r'time $t$')
ax.set_ylabel(r'rel. var. of $\mathcal{G}[N(t)]$')
ax.set_yscale('log')
ax.set_ylim(ylims)
ax.legend(loc=1, bbox_to_anchor=(1.03, 1.03), handletextpad=0.5, handlelength=1.0)
fig.savefig('./gsst_var_time__high_tau.pdf')

def fit_quadratic(xs, ys):
    x4 = jnp.mean(xs**4)
    yx2 = jnp.mean(ys*xs**2)
    return yx2/x4

fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.set_title(r'GS-ST @ $\tau = 0.030$')
ax.errorbar(ts_eval, dNs_var_avg_GSSTs_1[1]/dN_ana**2,
            jnp.array([dNs_var_avg_GSSTs_1[1]-dNs_var_q05_GSSTs_1[1],
                       dNs_var_q95_GSSTs_1[1]-dNs_var_avg_GSSTs_1[1]])/dN_ana**2,
            marker='s', linestyle='', capsize=3,
            label='w/ TC', color='gsst0')
# ax.plot(ts_eval, 1/(6 * tau_time) * drtotdk_avg**2/rtot_avg * ts_eval**2 /dN_ana**2, \
#         color='black', linestyle='dashed', label=r'$\sim t^2$')
ax.plot(ts_eval, fit_quadratic(ts_eval, dNs_var_avg_GSSTs_1[1])*ts_eval**2 / dN_ana**2, \
        color='black', linestyle='dashed', label=r'$\sim t^2$')
ax.set_xlabel(r'time $t$')
ax.set_ylabel(r'rel. var. of $\mathcal{G}[N(t)]$')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_ylim([150, ax.get_ylim()[1]])
handles, labels = ax.get_legend_handles_labels()
indcs = [1,0]
ax.legend(
    handles=[handles[idx] for idx in indcs], labels=[labels[idx] for idx in indcs],
    loc=2, bbox_to_anchor=(-0.03, 1.03), handletextpad=0.5, handlelength=1.0)
fig.savefig('./gsst_var_time__high_tau_doublelog.pdf')

# for verification purposes: check that gradients are unbiased!
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.errorbar(ts_eval, dNs_avg_avg_GSSTs_0[1], dNs_avg_std_GSSTs_0[1], color='gsst1')
ax.errorbar(ts_eval, dNs_avg_avg_GSSTs_1[1], dNs_avg_std_GSSTs_1[1], color='param0')
ax.axhline(dN_ana)
plt.show()
