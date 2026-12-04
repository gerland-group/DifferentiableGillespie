#!/usr/bin/env python3

import dgillespie.repr as dgllr
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
plt.style.use('../../../../matplotlibrc')
import numpy as np

########################### properties for plotting ############################
columnwidth_inch = 3.4 # single column width in RevTeX (in inches)
pagewidth_inch = 7.0 # double column width in RevTeX (in inches)
fig_width = pagewidth_inch * 1/3
fig_height = pagewidth_inch * 1/3 * 0.7

############################## system parameters ###############################
parameters = jnp.load("../../../../main/repressilator/params__truth_init.npy")
ks_ref = parameters[0, 22]
ks_init = parameters[1, 22]
V_ref = 1.0
params_common = V_ref

############################### load shared info ###############################
data = jnp.load("./shared_info__Nin_5000000__Nout_10.npz")
Ns_eval_ref_avg = data["Ns_eval_ref_avg"]
N_init = data["N_init"]
dmse_avg_SF = data["dmse_avg"]
dmse_std_SF = data["dmse_std"]
ts_eval = data["ts_eval"]

############################# estimator parameters #############################
taus_mol = jnp.logspace(jnp.log10(1e-3), jnp.log10(1e0), 10)
taus_time = jnp.logspace(jnp.log10(1e-3), jnp.log10(1e0), 9)
use_soft = False
incl_timecontrib = True

N_runs_in_values = [100, 300, 1_000, 3_000, 10_000]
N_runs_out = 500

tau_mol_opt = 0.43914925829869994
tau_mol = tau_mol_opt
tau_time_opt = 0.11425838719729246
tau_time = tau_time_opt

params_gsst = (tau_mol, tau_time, use_soft, incl_timecontrib)

############################ variance and bias #################################
key = jax.random.PRNGKey(0)

compute_batch = jax.vmap(
    dgllr.gsst.compute_mse_and_grad,
    in_axes=(None, None, None, None, None, None, None, 0),
)

dmse_avgs = []
dmse_vars = []
dmse_biases = []

for N_runs_in in N_runs_in_values:
    key, subkey = jax.random.split(key)
    subkeys = jax.random.split(subkey, N_runs_out)

    _, dmses = compute_batch(
        ks_init,
        ts_eval,
        N_init,
        Ns_eval_ref_avg,
        N_runs_in,
        params_common,
        params_gsst,
        subkeys,
    )
    dmses.block_until_ready()

    dmse_avg = np.asarray(jnp.mean(dmses, axis=0))
    dmse_var = np.asarray(jnp.var(dmses, axis=0, ddof=1))

    # Estimated bias relative to the SF reference, not the exact gradient.
    dmse_bias = dmse_avg - np.asarray(dmse_avg_SF)

    dmse_avgs.append(dmse_avg)
    dmse_vars.append(dmse_var)
    dmse_biases.append(dmse_bias)

    print(
        f"N_runs_in={N_runs_in:5d}, "
        f"Mean={dmse_avg}, Variance={dmse_var}, Bias={dmse_bias}, "
    )

dmse_avgs = np.stack(dmse_avgs)
dmse_vars = np.stack(dmse_vars)
dmse_biases = np.stack(dmse_biases)

#################################### plot ######################################
labels = [r'${\rm d} \mathcal{L} / {\rm d} k_{\rm p}$', 
          r'${\rm d} \mathcal{L} / {\rm d} K_{\rm d}$']
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
for i in range(2):
    ax.plot(
        N_runs_in_values, dmse_vars[:,i], marker='s', linestyle='',
        color=f'param{2*i}', label=labels[i]
)
ax.plot(N_runs_in_values, 
        0.88e-3/np.array(N_runs_in_values), color='param2', linestyle='dashed')
ax.plot(N_runs_in_values, 
        0.16e-4/np.array(N_runs_in_values), color='param0', linestyle='dashed')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel(r'number of trajectories $N_{\rm traj}$')
ax.legend(handletextpad=0.5, handlelength=0.5)
ax.set_ylabel(r'variance $\operatorname{Var}_{\rm batch}$')
fig.savefig('./var_dL_vs_N_traj.pdf')

fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
for i in range(2):
    ax.plot(
        N_runs_in_values, dmse_biases[:, i]**2,
        marker='s', linestyle='',
        color=f'param{2*i}', label=labels[i]
    )
    ax.plot(
        N_runs_in_values, 
        np.ones_like(N_runs_in_values) * np.mean(dmse_biases[:,i]**2), color=f'param{2*i}',
        linestyle='dashed'
    )
# ax.axhline(0, color='gray', linestyle='dashed')
ax.set_ylim([1e-9, 2e-7])
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel(r'number of trajectories $N_{\rm traj}$')
ax.set_ylabel(r'${\rm bias}^2$')
ax.legend(handletextpad=0.5, handlelength=0.5)
fig.savefig('./bias2_dL_vs_N_traj.pdf')