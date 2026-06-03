#!/bin/env python3

import jax.numpy as jnp
import matplotlib.pyplot as plt

plt.style.use('../../../../matplotlibrc')

import dgillespie.mycolors as mycolors

########################### properties for plotting ############################
columnwidth_inch = 3.4 # single column width in RevTeX (in inches)
pagewidth_inch = 7.0 # double column width in RevTeX (in inches)
fig_width = pagewidth_inch * 1/4
fig_height = pagewidth_inch * 1/4

################################## load data ###################################
N_runs = 1000
lr = 0.10
dir = './data__tau_0.75/'
params = jnp.load(dir+f'params__fit__gsst__lr_{lr:1.2f}__nruns_{N_runs}.npy')
mses = jnp.load(dir+f'mses__fit__gsst__lr_{lr:1.2f}__nruns_{N_runs}.npy')
mask = mses < 1e-2
print('number of excluded parameter sets: ', len(mask)-jnp.sum(mask))

############################ compute quality of fit ############################
ratio_avg_kp = jnp.mean(params[2,mask,0] / params[0,mask,0])
ratio_std_kp = jnp.std(params[2,mask,0] / params[0,mask,0])
ratio_avg_Kd = jnp.mean(params[2,mask,1] / params[0,mask,1])
ratio_std_Kd = jnp.std(params[2,mask,1] / params[0,mask,1])
print(f'N_runs: {N_runs}')
print(f'ratio kp: {ratio_avg_kp:1.4f} +- {ratio_std_kp:1.4f}')
print(f'correlation kp: {jnp.corrcoef(params[2,:,0], params[0,:,0])[0,1]}')
print(f'ratio Kd: {ratio_avg_Kd:1.4f} +- {ratio_std_Kd:1.4f}')
print(f'correlation Kd: {jnp.corrcoef(params[2,:,1], params[0,:,1])[0,1]}')

############################# plot quality of fit ##############################
# plot the correlation between ground truth and fitted parameters
fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.set_title('GS-ST')
ax.scatter(params[0,:,0], params[2,:,0], marker='s', color='gsst0')
ax.plot(jnp.sort(params[0,:,0]), jnp.sort(params[0,:,0]),
        linestyle='dashed', color='black')
ax.scatter(params[0,29,0], params[2,29,0],
            s=50, facecolors='none', edgecolors='param0', linewidths=2, marker='s')
ax.scatter(params[0,38,0], params[2,38,0],
            s=50, facecolors='none', edgecolors='param1', linewidths=2, marker='s')
ax.scatter(params[0,44,0], params[2,44,0],
            s=50, facecolors='none', edgecolors='param2', linewidths=2, marker='s')
ax.scatter(params[0,22,0], params[2,22,0],
            s=50, facecolors='none', edgecolors='black', linewidths=2, marker='s')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel(r'true $k_{\rm p}$')
ax.set_ylabel(r'inferred $k_{\rm p}$')
plt.savefig(f'./gsst__correlation_kp__tau_0.75__nruns_{N_runs}.pdf')
plt.show()

fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.set_title('GS-ST')
ax.scatter(params[0,:,1], params[2,:,1], marker='s', color='gsst0')
ax.plot(jnp.sort(params[0,:,1]),
        jnp.sort(params[0,:,1]),
        linestyle='dashed', color='black')
ax.scatter(params[0,29,1], params[2,29,1],
            s=50, facecolors='none', edgecolors='param0', linewidths=2, marker='s')
ax.scatter(params[0,38,1], params[2,38,1],
            s=50, facecolors='none', edgecolors='param1', linewidths=2, marker='s')
ax.scatter(params[0,44,1], params[2,44,1],
            s=50, facecolors='none', edgecolors='param2', linewidths=2, marker='s')
ax.scatter(params[0,22,1], params[2,22,1],
            s=50, facecolors='none', edgecolors='black', linewidths=2, marker='s')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel(r'true $K_{\rm d}$')
ax.set_ylabel(r'inferred $K_{\rm d}$')
plt.savefig(f'./gsst__correlation_Kd__tau_0.75__nruns_{N_runs}.pdf')
plt.show()
