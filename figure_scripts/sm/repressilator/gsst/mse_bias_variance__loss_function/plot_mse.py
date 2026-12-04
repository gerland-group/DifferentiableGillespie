#!/bin/env python3

import matplotlib.pyplot as plt
plt.style.use('../../../../matplotlibrc')
import numpy as np
import os
from pathlib import Path
import re

########################### properties for plotting ############################
columnwidth_inch = 3.4 # single column width in RevTeX (in inches)
pagewidth_inch = 7.0 # double column width in RevTeX (in inches)
fig_width = pagewidth_inch * 1/3
fig_height = pagewidth_inch * 1/3 * 0.7

############################### helper functions ###############################
def get_taus_from_filename(filename):
    match = re.fullmatch(
        r'data__tau_mol_(\d+\.\d+e[+-]\d+)__tau_time_(\d+\.\d+e[+-]\d+).npz',
        filename
    )
    tau_mol = float(match.group(1))
    tau_time = float(match.group(2))
    return tau_mol, tau_time

def get_taus_from_data(filepath):
    tau_mol = np.load(filepath)['tau_mol']
    tau_time = np.load(filepath)['tau_time']
    return tau_mol, tau_time

################################ read the data #################################
dmse_ana = np.load('./shared_info__Nin_5000000__Nout_10.npz')["dmse_avg"]
data_dir = Path('./data')
filenames = os.listdir(data_dir)

taus_mol = np.array(sorted(list(set(
    [float(get_taus_from_data(data_dir / filename)[0]) for filename in filenames]
))))
taus_time = np.array(sorted(list(set(
    [float(get_taus_from_data(data_dir / filename)[1]) for filename in filenames]
))))

dLs_avg = np.zeros( (len(taus_mol), len(taus_time), 3) )
dLs_biass = np.zeros( (len(taus_mol), len(taus_time), 3) )
dLs_var = np.zeros( (len(taus_mol), len(taus_time), 3) )

for filename in filenames:
    data = np.load(data_dir / filename)
    index_mol = np.argwhere(np.isclose(data['tau_mol'], taus_mol))[0]
    index_time = np.argwhere(np.isclose(data['tau_time'], taus_time))[0]
    dLs_avg[index_mol, index_time] = data['dmse_avg']
    dLs_biass[index_mol, index_time] = data['dmse_avg'] - dmse_ana
    dLs_var[index_mol, index_time] = data['dmse_var']

dLs_mse = dLs_biass**2 + dLs_var

################### hyperparameter choices to be highlighted ###################
tau_mol_used1 = 0.30
tau_time_used1 = 5e-2

tau_mol_used2 = 0.75
tau_time_used2 = 5e-2

# indices_opt = np.unravel_index(np.nanargmin(dLs_mse[:,:,0]), dLs_mse[:,:,0].shape)
indices_opt = np.unravel_index(
    np.nanargmin(np.sum(dLs_mse[:,:,0:2]**2, axis=2)), #euclidean norm of the two relevant gradient components
    dLs_mse[:,:,0].shape
)

tau_mol_opt = taus_mol[indices_opt[0]]
tau_time_opt = taus_time[indices_opt[1]]

######################### plot MSE for dLdkp and dLdKd #########################
# index_param = 0
# fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
# ax = fig.add_subplot()
# p1 = ax.pcolormesh(
#     np.log10(taus_mol[7:-6]), np.log10(taus_time), np.log10(dLs_mse[7:-6,:,index_param]).T, 
#     cmap = 'magma', shading='gouraud'
# )
# ax.scatter( [np.log10(tau_mol_used1),    np.log10(tau_mol_used2)],
#             [np.log10(tau_time_used1),        np.log10(tau_time_used2)], 
#            color='blue')
# ax.scatter( [np.log10(tau_mol_opt)], [np.log10(tau_time_opt)] , color='red')
# xticks = ax.get_xticks()
# ax.set_xticks(
#     xticks[1:-1], [r'$10^{%d}$' %xtick for xtick in xticks[1:-1]]
# )
# ax.set_xlabel(r"'temperature' $\tau$")
# yticks = ax.get_yticks()
# ax.set_yticks(
#     yticks[1:-1], [r'$10^{%d}$' %ytick for ytick in yticks[1:-1]]
# )
# ax.set_ylabel(r'characteristic time $\tau_{\rm time}$')
# cb = fig.colorbar(p1, label=r'${\rm MSE}_{\rm batch}$')
# cbticks = cb.get_ticks()
# cb.set_ticks(
#     cbticks[1:-1], labels=[r'$10^{%d}$' %tick for tick in cbticks[1:-1]]
# )
# plt.savefig('./mse_dLdkp_1000_traj.pdf')
# plt.show()


# index_param = 1
# fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
# ax = fig.add_subplot()
# p1 = ax.pcolormesh(
#     np.log10(taus_mol[7:-6]), np.log10(taus_time), 
#     np.log10(dLs_mse[7:-6,:,index_param]).T, 
#     cmap = 'magma', shading='gouraud'
# )
# ax.scatter( [np.log10(tau_mol_used1),    np.log10(tau_mol_used2)],
#             [np.log10(tau_time_used1),        np.log10(tau_time_used2)], 
#            color='blue')
# ax.scatter( [np.log10(tau_mol_opt)], [np.log10(tau_time_opt)] , color='red')
# xticks = ax.get_xticks()
# ax.set_xticks(
#     xticks[1:-1], [r'$10^{%d}$' %xtick for xtick in xticks[1:-1]]
# )
# ax.set_xlabel(r"'temperature' $\tau$")
# yticks = ax.get_yticks()
# ax.set_yticks(
#     yticks[1:-1], [r'$10^{%d}$' %ytick for ytick in yticks[1:-1]]
# )
# ax.set_ylabel(r'characteristic time $\tau_{\rm time}$')
# cb = fig.colorbar(p1, label=r'${\rm MSE}_{\rm batch}$')
# cbticks = cb.get_ticks()
# cb.set_ticks(
#     cbticks[1:-1], labels=[r'$10^{%d}$' %tick for tick in cbticks[1:-1]]
# )
# plt.savefig('./mse_dLdKd_1000_traj.pdf')
# plt.show()


fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
p1 = ax.pcolormesh(
    np.log10(taus_mol[7:-6]), np.log10(taus_time), 
    np.log10(np.sqrt(np.sum(dLs_mse[7:-6,:,0:2]**2, axis=2)).T), 
    cmap = 'magma', shading='gouraud'
)
ax.scatter( [np.log10(tau_mol_used1),    np.log10(tau_mol_used2)],
            [np.log10(tau_time_used1),        np.log10(tau_time_used2)], 
           color='blue')
ax.scatter( [np.log10(tau_mol_opt)], [np.log10(tau_time_opt)] , color='red')
xticks = ax.get_xticks()
ax.set_xticks(
    xticks[1:-1], [r'$10^{%d}$' %xtick for xtick in xticks[1:-1]]
)
ax.set_xlabel(r"'temperature' $\tau$")
yticks = ax.get_yticks()
ax.set_yticks(
    yticks[1:-1], [r'$10^{%d}$' %ytick for ytick in yticks[1:-1]]
)
ax.set_ylabel(r'characteristic time $\tau_{\rm time}$')
cb = fig.colorbar(p1, label=r'${\rm MSE}_{\rm batch}$')
cbticks = cb.get_ticks()
cb.set_ticks(
    cbticks[1:-1], labels=[r'$10^{%d}$' %tick for tick in cbticks[1:-1]]
)
plt.savefig('./mse_dL_1000_traj.pdf')
plt.show()

############## MSE and bias^2 at the optimum and used hyperparams ##############
indices_used1 = (np.argmin( (taus_mol - tau_mol_used1)**2 ), 
                 np.argmin( (taus_time - tau_time_used1)**2))
indices_used2 = (np.argmin( (taus_mol - tau_mol_used2)**2 ), 
                 np.argmin( (taus_time - tau_time_used2)**2))
print('optimum MSE: ', np.sum(dLs_mse[indices_opt,0:2]**2))
print('used 1 MSE: ', np.sum(dLs_mse[indices_used1,0:2]**2))
print('used 2 MSE: ', np.sum(dLs_mse[indices_used2,0:2]**2))
print('optimum bias^2: ', dLs_biass[indices_opt]**2)
print('used 1 bias^2: ', dLs_biass[indices_used1]**2)
print('used 2 bias^2: ', dLs_biass[indices_used2]**2)
