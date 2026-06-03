#!/bin/env python3

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

plt.style.use('../../../matplotlibrc')

import dgillespie.bima as dgllb
import dgillespie.mycolors as mycolors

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
ts_eval = jnp.logspace(-2, jnp.log10(5), 12)

############################# sampling parameters ##############################
N_runs_out = 10
N_runs_in = 5_000
use_time_score_0 = False
use_time_score_1 = True

############################ initialize randomness #############################
key = jax.random.PRNGKey(0)
key, subkey = jax.random.split(key)

######################### compute analytical gradient ##########################
W, dW = dgllb.common.construct_Wmatrix(k_ref, params_common)
ps_ss = dgllb.common.compute_molecule_number_distribution_steady_state_exact(
    k_ref, W, dW
)
dps_ss = jax.jacfwd(
    dgllb.common.compute_molecule_number_distribution_steady_state_exact,
    argnums=0
)(k_ref, W, dW)
dN_ana = jnp.sum( jnp.arange(0, N_A_tot+1, 1) * dps_ss)
Ns_mol = jnp.arange(len(ps_ss))
_, rtots = jax.vmap(dgllb.common.compute_rates, in_axes=(None, 0, None))(k_ref, Ns_mol, params_common)
rtot_avg = jnp.sum(ps_ss * rtots)
Ns_steps = tuple([int(el) for el in ts_eval * rtot_avg])

################### generate SF data w/o time stochasticity ####################
key, subkey = jax.random.split(key)
subkeys = jax.random.split(subkey, N_runs_out)
Ns_avgs_0, Ns_stds_0, dNs_avgs_0, dNs_stds_0, _, _, deltasss_0, _, _, wsss_0 = \
jax.vmap(
    dgllb.ap.compute_Nfinal_and_dNfinal__nsteps_given_steps__sample_Ninit,
    in_axes=(None, None, None, None, 0)
)(
    k_ref, Ns_steps, N_runs_in, params_common, subkeys
)
Ns_avg_avg_0 = jnp.mean(Ns_avgs_0, axis=0)
Ns_var_avg_0 = jnp.mean(Ns_stds_0**2, axis=0)
dNs_avg_avg_0 = jnp.mean(dNs_avgs_0, axis=0)
dNs_avg_std_0 = jnp.std(dNs_avgs_0, axis=0)
dNs_var_avg_0 = jnp.mean(dNs_stds_0**2, axis=0)
dNs_var_std_0 = jnp.std(dNs_stds_0**2, axis=0)

################### generate AP data w/ time stochasticity #####################
key, subkey = jax.random.split(key)
subkeys = jax.random.split(subkey, N_runs_out)
Ns_avgs_1, Ns_stds_1, dNs_avgs_1, dNs_stds_1, deltasss_1, Nstepsss_prim, Nstepsss_alt, wsss_1 \
= jax.vmap(
    dgllb.ap.compute_Nfinal_and_dNfinal__times__sample_Ninit,
    in_axes=(None, None, None, None, None, 0)
)(
    k_ref, ts_eval, N_runs_in, params_common, use_time_score_1, subkeys
)
Ns_avg_avg_1 = jnp.mean(Ns_avgs_1, axis=0)
Ns_var_avg_1 = jnp.mean(Ns_stds_1**2, axis=0)
dNs_avg_avg_1 = jnp.mean(dNs_avgs_1, axis=0)
dNs_avg_std_1 = jnp.std(dNs_avgs_1, axis=0)
dNs_var_avg_1 = jnp.mean(dNs_stds_1**2, axis=0)
dNs_var_std_1 = jnp.std(dNs_stds_1**2, axis=0)

# fit power law
def fit_linear(xs, ys):
    xy_avg = jnp.mean(xs*ys)
    x2_avg = jnp.mean(xs**2)
    m = xy_avg/x2_avg
    y0 = 0
    return m, y0

##################### plot variance scaling of gradient ########################
m_1, y0_1 = fit_linear(ts_eval[0:5], dNs_var_avg_1[0:5])

fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.errorbar(ts_eval, dNs_var_avg_0/dN_ana**2, dNs_var_std_0/dN_ana**2, \
            marker='s', linestyle='', capsize=3, color='ap1', label='w/o TC')
ax.errorbar(ts_eval, dNs_var_avg_1/dN_ana**2, dNs_var_std_1/dN_ana**2, \
            marker='s', linestyle='', capsize=3, color='ap', label='w/ TC')
ax.plot(ts_eval, (m_1*ts_eval+y0_1)/dN_ana**2,
        linestyle='dashed', color='black', label=r'$\sim t$')
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles=[handles[1], handles[2], handles[0]],
          labels=[labels[1], labels[2], labels[0]],
          loc=2, bbox_to_anchor=(-0.03, 1.03), handletextpad=0.5, handlelength=1.0)
ax.set_xlabel(r'time $t$')
ax.set_ylim([1e-1,1e3])
ax.set_ylabel(r'rel. var. of $\mathcal{G}(N(t))$')
ax.set_xscale("log")
ax.set_yscale("log")
fig.savefig('./variance_scaling.pdf')

################## distribution of number of Gillespie steps ###################
# time evolution
Nstepsss_diff = Nstepsss_alt - Nstepsss_prim
Nsteps_avg_avg = jnp.mean(Nstepsss_diff, axis=(0,1))
Nsteps_std_avg = jnp.mean(jnp.std(Nstepsss_diff, axis=0), axis=0)

fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(ts_eval, Nsteps_avg_avg, color='ap')
ax.fill_between(ts_eval, Nsteps_avg_avg-Nsteps_std_avg,
                Nsteps_avg_avg+Nsteps_std_avg, alpha=0.3, color='ap')
ax.set_xscale('log')
ax.set_xlabel(r"time $t$")
ax.set_ylabel(r'$s^{\rm alt} - s^{\rm prim}$')
fig.savefig('./stepdiff_vs_time.pdf')

# final distribution
labels = jnp.unique(Nstepsss_diff[:,:,-1])
pss_Nstepsdiff = jnp.array([
    jnp.array([jnp.sum(Nstepsss_diff[i,:,-1] == label)/Nstepsss_diff.shape[1]
               for label in labels])
for i in range(Nstepsss_diff.shape[0])])
ps_avg_Nstepsdiff = jnp.mean(pss_Nstepsdiff, axis=0)
ps_std_Nstepsdiff = jnp.std(pss_Nstepsdiff, axis=0)

fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(labels, ps_avg_Nstepsdiff, marker='', linestyle='')
ax.set_yscale("log")
ax.set_ylim()
ax.errorbar(labels, ps_avg_Nstepsdiff, ps_std_Nstepsdiff,
            marker='s', markersize=3, capsize=3, color='ap', linestyle='')
ax.set_xlabel(r'$s^{\rm alt} - s^{\rm prim}$')
ax.set_ylabel('probability')
fig.savefig('./stepdiff_distribution.pdf')

############################## scaling of weight ###############################
w2s_avg_avg_0 = jnp.mean(wsss_0**2, axis=(0,1))
w2s_avg_std_0 = jnp.std(jnp.mean(wsss_0**2, axis=0), axis=0)
w2s_avg_avg_1 = jnp.mean(wsss_1**2, axis=(0,1))
w2s_avg_std_1 = jnp.std(jnp.mean(wsss_1**2, axis=0), axis=0)

# approximate weights analytically
Ns_mol = jnp.arange(len(ps_ss))
ps_ass, dps_ass = jax.vmap(
    jax.value_and_grad(
        dgllb.common.compute_probability,
        argnums=0
    ),
    in_axes=(None, 0, None)
)(
    k_ref, Ns_mol, params_common
)
w02_avg = jnp.sum(ps_ss * (jnp.array([0, *jnp.cumsum(dps_ss)[:-1]]) / ps_ss)**2 )
w0wstep_avg = jnp.sum(ps_ss * (jnp.array([0, *jnp.cumsum(dps_ss)[:-1]]) / ps_ss) * (-dps_ass))
wstep2_avg = jnp.sum(ps_ss * (-dps_ass)**2)

ts_eval_cont = jnp.logspace(jnp.log10(ts_eval[0]), jnp.log10(ts_eval[-1]), 50)
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.errorbar(ts_eval, w2s_avg_avg_1, w2s_avg_std_1,
            marker='s', markersize=3, capsize=3, linestyle='', color='ap', \
            label='data w/ TC')
ax.plot(ts_eval_cont,
        w02_avg + 2*rtot_avg*ts_eval_cont*w0wstep_avg + wstep2_avg*rtot_avg**2*ts_eval_cont**2,
        linestyle='dashed', color='black', label='analytical')
ax.set_xscale("log")
ax.set_yscale('log')
ax.set_xlabel("time $t$")
ax.set_ylabel(r'$\langle w(t)^2 \rangle$')
ax.legend()
fig.savefig('./weightsquared_average.pdf')

####################### compute probability distribution #######################
################## difference between alternative and primal ###################
@jax.jit
def extract_delta_distribution_new(deltass, labels):
    ps = jnp.zeros((len(labels), deltass.shape[1]))
    for il, label in enumerate(labels):
        p = jnp.array([jnp.sum( deltass[:,i] == label)
                       for i in range(deltass.shape[1])])/deltass.shape[0]
        ps = ps.at[il].set(p)
    return ps

labels_0 = jnp.unique(deltasss_0)
pss_0 = jnp.array([extract_delta_distribution_new(deltasss_0[i], labels_0)
                 for i in jnp.arange(N_runs_out)])
ps_avg_0 = jnp.mean(pss_0, axis=0)
ps_std_0 = jnp.std(pss_0, axis=0)

labels_1 = jnp.unique(deltasss_1)
pss_1 = jnp.array([extract_delta_distribution_new(deltasss_1[i], labels_1)
                   for i in jnp.arange(N_runs_out)])
ps_avg_1 = jnp.mean(pss_1, axis=0)
ps_std_1 = jnp.std(pss_1, axis=0)

fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.set_title(r'$t =\,$' + f'{ts_eval[0]:1.2f}')
ax.bar(labels_0-0.2, ps_avg_0[:,0], width=0.35, label='w/o TC', color='ap1')
ax.bar(labels_1+0.2, ps_avg_1[:,0], width=0.35, label='w/ TC', color='ap')
ax.set_xlim([-2.5, 1.5])
ax.legend(handlelength=1.0)
ax.set_xlabel(r"$M(t)$ (w/ TC) and $M_s$ (w/o TC)")
ax.set_ylabel(r'probability')
fig.savefig('./moldiff_distribution_t0.pdf')

fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.set_title(r'$t =\,$' + f'{ts_eval[5]:1.2f}')
ax.bar(labels_0-0.2, ps_avg_0[:,5], width=0.35, label='w/o TC', color='ap1')
ax.bar(labels_1+0.2, ps_avg_1[:,5], width=0.35, label='w/ TC', color='ap')
ax.set_xlim([-5.5, 4.5])
ax.legend(handlelength=1.0, loc=2)
ax.set_xlabel(r"$M(t)$ (w/ TC) and $M_s$ (w/o TC)")
ax.set_ylabel(r'probability')
fig.savefig('./moldiff_distribution_t1.pdf')

fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.set_title(r'$t =\,$' + f'{ts_eval[-1]:1.2f}')
ax.bar(labels_0-0.2, ps_avg_0[:,-1], width=0.35, label='w/o TC', color='ap1')
ax.bar(labels_1+0.2, ps_avg_1[:,-1], width=0.35, label='w/ TC', color='ap')
ax.set_xlim([-5.5, 4.5])
ax.legend(handlelength=1.0, loc=2)
ax.set_xlabel(r"$M(t)$ (w/ TC) and $M_s$ (w/o TC)")
ax.set_ylabel(r'probability')
fig.savefig('./moldiff_distribution_t2.pdf')

fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.set_title('w/ TC')
ax.bar(labels_1-0.2, ps_avg_1[:,-3], width=0.35, label=r'$t =\,$'+f'{ts_eval[-3]:1.2f}',
       color='ap1')
ax.bar(labels_1+0.2, ps_avg_1[:,-1], width=0.35, label=r'$t =\,$'+f'{ts_eval[-1]:1.2f}',
       color='ap')
ax.set_yscale('log')
ax.legend(handlelength=1.0, loc=2, bbox_to_anchor=(-0.03, 1.04))
ax.set_xlabel(r"$M(t)$")
ax.set_ylabel(r'probability')
fig.savefig('./moldiff_distribution_tcomp.pdf')
