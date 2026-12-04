#!/bin/env python3

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import tqdm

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
Ns_steps = (1, 3, 10, 30, 100, 300, 1000, 3000)

############################# sampling parameters ##############################
N_runs_out = 10
N_runs_in = 10_000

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

############################## generate the data ###############################
key, subkey = jax.random.split(key)
subkeys = jax.random.split(subkey, N_runs_out)
Ns_avgs, Ns_stds, dNs_avgs, dNs_stds, ws2_avgs, ws_avgs, deltasss, Nsss_prim, Nsss_alt, wsss = \
jax.vmap(
    dgllb.ap__flipped_category_order.compute_Nfinal_and_dNfinal__nsteps_given_steps__sample_Ninit,
    in_axes=(None, None, None, None, 0)
)(
    k_ref, Ns_steps, N_runs_in, params_common, subkeys
)
Ns_avg_avg = jnp.mean(Ns_avgs, axis=0)
Ns_var_avg = jnp.mean(Ns_stds**2, axis=0)
dNs_avg_avg = jnp.mean(dNs_avgs, axis=0)
dNs_avg_std = jnp.std(dNs_avgs, axis=0)
dNs_var_avg = jnp.mean(dNs_stds**2, axis=0)
dNs_var_std = jnp.std(dNs_stds**2, axis=0)
ws2_avg_avg = jnp.mean(ws2_avgs, axis=0)
ws2_avg_std = jnp.std(ws2_avgs, axis=0)
ws_avg_avg = jnp.mean(ws_avgs, axis=0)
ws_avg_std = jnp.std(ws_avgs, axis=0)

############################### evaluate weights ###############################
def evaluate_weightmoments__single_batch__single_step(deltasss, wsss, deltacond, ims, it):
    mask = (deltasss[ims,:,it] == deltacond)
    w_avg = jnp.sum(wsss[ims,:,it] * mask) / jnp.sum(mask)
    w2_avg = jnp.sum(wsss[ims,:,it]**2 * mask) / jnp.sum(mask)
    return w_avg, w2_avg

def evaluate_weightmoments__single_batch__multiple_steps(deltasss, wsss, deltacond, ims):
    ws_avg, w2s_avg = jax.vmap(
        evaluate_weightmoments__single_batch__single_step,
        in_axes=(None, None, None, None, 0)
    )(
        deltasss, wsss, deltacond, ims, jnp.arange(wsss.shape[-1])
    )
    return ws_avg, w2s_avg

def evaluate_weightmoments__all_batch(deltasss, wsss, deltacond):
    ws_avgs, w2s_avgs = jax.vmap(
        evaluate_weightmoments__single_batch__multiple_steps,
        in_axes=(None, None, None, 0)
    )(
        deltasss, wsss, deltacond, jnp.arange(wsss.shape[0])
    )
    ws_avg_avg = jnp.mean(ws_avgs, axis=0)
    ws_avg_std = jnp.std(ws_avgs, axis=0)
    w2s_avg_avg = jnp.mean(w2s_avgs, axis=0)
    w2s_avg_std = jnp.std(w2s_avgs, axis=0)
    return ws_avg_avg, ws_avg_std, w2s_avg_avg, w2s_avg_std

wsaa_m2, wsas_m2, w2saa_m2, w2sas_m2 = evaluate_weightmoments__all_batch(
    deltasss, wsss, deltacond=-2
)
wsaa_m1, wsas_m1, w2saa_m1, w2sas_m1 = evaluate_weightmoments__all_batch(
    deltasss, wsss, deltacond=-1
)
wsaa_0, wsas_0, w2saa_0, w2sas_0 = evaluate_weightmoments__all_batch(
    deltasss, wsss, deltacond=0
)
wsaa_p1, wsas_p1, w2saa_p1, w2sas_p1 = evaluate_weightmoments__all_batch(
    deltasss, wsss, deltacond=1
)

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

######################### plot scaling of the weights ##########################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.errorbar(Ns_steps, w2saa_m2, w2sas_m2, label=r'$m_s = -2$',
            marker='x', markersize=6, linestyle='', capsize=0, color='ap')
ax.errorbar(Ns_steps, w2saa_m1, w2sas_m1, label=r'$m_s = -1$',
            marker='s', markersize=3, linestyle='', capsize=0, color='ap')
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("number of Gillespie steps $s$")
ax.set_ylabel(r'$\langle w_{\leq s}^2 \mid M_s = m_s \rangle$')
ax.legend()
# fig.savefig('./E[w^2 | M_s = -2, -1].pdf')

fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.errorbar(Ns_steps, w2saa_0, w2sas_0, label=r'$m_s = 0$',
            marker='x', markersize=6, linestyle='', capsize=0, color='ap')
ax.errorbar(Ns_steps, w2saa_p1, w2sas_p1, label=r'$m_s = +1$',
            marker='s', markersize=3, linestyle='', capsize=0, color='ap')
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("number of Gillespie steps $s$")
ax.set_ylabel(r'$\langle w_{\leq s}^2 \mid M_s = m_s \rangle$')
ax.legend()
# fig.savefig('./E[w^2 | M_s = 0, +1].pdf')

Ns_steps_cont = jnp.logspace(jnp.log10(Ns_steps[0]), jnp.log10(Ns_steps[-1]), 50)
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.errorbar(Ns_steps, ws2_avg_avg, ws2_avg_std, marker='s', capsize=3, linestyle='',
            label='data', color='ap')
ax.plot(Ns_steps_cont,
        w02_avg + 2*Ns_steps_cont*w0wstep_avg + wstep2_avg*Ns_steps_cont**2,
        linestyle='dashed', color='black', label='analytical')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('number of Gillespie steps $s$')
ax.set_ylabel(r"$\langle w_{\leq s}^2 \rangle$")
ax.legend()
# fig.savefig('./E[w^2].pdf')

###################### plot variance scaling of gradient #######################
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.errorbar(Ns_steps, dNs_var_avg/dN_ana**2, dNs_var_std/dN_ana**2, \
            marker='s', linestyle='', capsize=3)
ax.plot(jnp.array(Ns_steps), 0.03*jnp.array(Ns_steps), linestyle='dashed', color='grey')
ax.set_xlabel(r'number of Gillespie steps $n$')
ax.set_ylabel(r'${\rm Var}[\partial N / \partial k] \, / \, \mathbb{E}[\partial N / \partial k ]^2$')
ax.set_xscale('log')
ax.set_yscale('log')
# fig.savefig('./scaling__variance.pdf')
# # -> plot not necessary, already shown in main text

######### distribution of the differences between main and alternative #########
def extract_delta_distribution(deltass):
    # nb: deltass = deltasss[i], i.e., one of the entries out of the multi-sample
    pm2 = jnp.array([jnp.sum(jnp.argwhere(deltass == -2)[:,1] == i)
                     for i in range(deltass.shape[1])])/deltass.shape[0]
    pm1 = jnp.array([jnp.sum(jnp.argwhere(deltass == -1)[:,1] == i)
                     for i in range(deltass.shape[1])])/deltass.shape[0]
    p0 = jnp.array([jnp.sum(jnp.argwhere(deltass == 0)[:,1] == i)
                    for i in range(deltass.shape[1])])/deltass.shape[0]
    pp1 = jnp.array([jnp.sum(jnp.argwhere(deltass == 1)[:,1] == i)
                     for i in range(deltass.shape[1])])/deltass.shape[0]
    return pm2, pm1, p0, pp1

out = jnp.array([extract_delta_distribution(deltasss[i]) for i in jnp.arange(N_runs_out)])
pm2s = out[:,0,:]
pm1s = out[:,1,:]
p0s = out[:,2,:]
pp1s = out[:,3,:]

pm2_avg = jnp.mean(pm2s, axis=0)
pm2_std = jnp.std(pm2s, axis=0)
pm1_avg = jnp.mean(pm1s, axis=0)
pm1_std = jnp.std(pm1s, axis=0)
p0_avg = jnp.mean(p0s, axis=0)
p0_std = jnp.std(p0s, axis=0)
pp1_avg = jnp.mean(pp1s, axis=0)
pp1_std = jnp.std(pp1s, axis=0)

fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.errorbar(Ns_steps, pm1_avg, pm1_std, label=r'$m_s = -1$', \
            marker='x', markersize=6, capsize=0, color='ap1', linestyle='')
ax.errorbar(Ns_steps, pm2_avg, pm2_std, label=r'$m_s = -2$',
            marker='x', markersize=6, capsize=0, color='ap', linestyle='')
ax.errorbar(Ns_steps, pp1_avg, pp1_std, label=r'$m_s = +1$',
            marker='s', markersize=3, capsize=0, color='ap1', linestyle='')
ax.errorbar(Ns_steps, p0_avg, p0_std, label=r'$m_s = 0$',
            marker='s', markersize=3, capsize=0, color='ap', linestyle='')
#ax.errorbar(Ns_steps, pp1_avg, pp1_std, label=r'$m_s = 1$', marker='s', capsize=3)
ax.legend(handletextpad=0.35, bbox_to_anchor=(0.95, -0.03), loc=4)
ax.set_xlabel('number of Gillespie steps $s$')
ax.set_ylabel(r'$p(M_s = m_s)$')
ax.set_xscale('log')
ax.set_yscale('log')
# fig.savefig('./P[M_s].pdf')
