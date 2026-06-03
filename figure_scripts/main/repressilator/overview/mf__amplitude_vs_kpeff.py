#!/bin/env python3

from functools import partial
from matplotlib import colors
from multiprocessing import Pool
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
import numpy as np
import tqdm

plt.style.use('../../../matplotlibrc')

import dgillespie.mycolors as mycolors
import dgillespie.repr as dgllr

########################### properties for plotting ############################
columnwidth_inch = 3.4 # single column width in RevTeX (in inches)
pagewidth_inch = 7.0 # double column width in RevTeX (in inches)
fig_width = pagewidth_inch * 1/4
fig_height = pagewidth_inch * 1/4

############################### helper functions ###############################
def exponential_fit(xs, ys):
    # y = a * exp(b*x)
    zs = np.log(ys)
    xavg = np.mean(xs)
    zavg = np.mean(zs)
    b = np.sum( ( xs-xavg) * (zs - zavg) ) / np.sum( (xs - xavg)**2 )
    a = np.exp( zavg - b*xavg )
    return a, b


def analyze_trajectory(kp, n):
    ts, phis = dgllr.meanfield.integrate_meanfield__dimensionless(
            np.array([kp, n]), np.array([2.0, 0.0, 0.0])
        )
    peaks, _ = find_peaks(phis[:, 1], height=None, distance=None, prominence=0.1)
    if len(peaks) > 5:
        compute_periods = lambda i, ts, peaks: \
            ts[peaks[-(i+1)]] - ts[peaks[-(i+2)]]
        compute_amplitude = lambda i, phis, peaks: \
            np.max(phis[peaks[-(i+2)] : peaks[-(i+1)]+1, 1]) \
            - np.min(phis[peaks[-(i+2)] : peaks[-(i+1)]+1, 1])
        periods_loc = np.array(
            [compute_periods(i, ts, peaks) for i in range(5)]
        )[::-1]
        amplitudes_loc = np.array(
            [compute_amplitude(i, phis, peaks) for i in range(5)]
        )[::-1]
        # check whether amplitudes are constant (self-sutained)
        _, inv_decay_scale = exponential_fit(np.arange(len(amplitudes_loc)), amplitudes_loc)
        if inv_decay_scale > -0.05:
            return periods_loc[-1], amplitudes_loc[-1]
        else:
            return np.nan, np.nan
    else:
        return np.nan, np.nan

kps = np.logspace(np.log10(0.5), 3, 50)
ns = np.linspace(2, 10, 49)

####################### get overview over the phase space ######################
periods = np.nan * np.ones((len(kps), len(ns)))
amplitudes = np.nan * np.ones((len(kps), len(ns)))

for i in tqdm.tqdm(range(len(kps)), total=len(kps)):
    p = Pool(20)
    periods[i], amplitudes[i] = np.array(p.map(
        partial(analyze_trajectory, kps[i]), ns
    )).T

ns_cont = np.linspace(2,10,425)

################################# plot results #################################
fig = plt.figure(figsize=(2*fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
cmap = plt.colormaps["magma"]
NS, KPS = np.meshgrid(ns, kps)
p1 = ax.pcolormesh(NS, KPS, amplitudes, cmap=cmap,
                   norm=colors.LogNorm(vmin=np.nanmin(amplitudes), vmax=np.nanmax(amplitudes)))
ax.plot(ns_cont,
        ns_cont/2 * (ns_cont/2 -1)**(-(ns_cont+1)/ns_cont), color='param0')
ax.set_xticks([2,4,6,8,10])
ax.set_xlabel("Hill coefficient $h$")
ax.set_ylabel(r"eff. production rate $k_{\rm eff}$")
ax.set_yscale("log")
ax.set_xlim([1.5, 10])
fig.colorbar(p1, ax=ax, label='dimensionless amplitude')
fig.savefig('./mf__amplitude_phase_diagram.pdf')
plt.show()


fig = plt.figure(figsize=(2*fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
cmap = plt.colormaps["magma"]
NS, KPS = np.meshgrid(ns, kps)
p1 = ax.pcolormesh(NS, KPS, periods, cmap=cmap)
ax.plot(ns_cont,
        ns_cont/2 * (ns_cont/2 -1)**(-(ns_cont+1)/ns_cont), color='param0')
ax.set_xticks([2,4,6,8,10])
ax.set_xlabel("Hill coefficient $h$")
ax.set_ylabel(r"eff. production rate $k_{\rm eff}$")
# ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim([1.5, 10])
fig.colorbar(p1, ax=ax, label='dimensionless period')
fig.savefig('./mf__period_phase_diagram.pdf')
plt.show()


fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(kps, amplitudes[:, np.argmin(np.abs(ns - 3))],
        color='param0', label='data')
ax.plot(kps[14:], kps[14:], color='black', linestyle='dashed',
        label=r'$\sim k_{\rm eff}$')
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(r"eff. production rate $k_{\rm eff}$")
ax.set_ylabel(r"dimensionless amplitude")
ax.legend(loc=4, handlelength=1., handletextpad=0.5, bbox_to_anchor=(1.05,-0.03))
fig.savefig('./mf__amplitude_vs_keff.pdf')
plt.show()


fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
ax = fig.add_subplot()
ax.plot(kps, periods[:, np.argmin(np.abs(ns - 3))],
        color='param0', label='data')
ax.plot(kps[16:], 2.17*np.log(kps[16:]), color='black', linestyle='dashed',
        label=r'$\sim \log k_{\rm eff}$')
ax.set_xscale("log")
ax.set_xlabel(r"eff. production rate $k_{\rm eff}$")
ax.set_ylabel(r"dimensionless period $\tilde{T}$")
ax.legend(loc=2, handlelength=1., handletextpad=0.5, bbox_to_anchor=(-0.04,1.05))
fig.savefig('./mf__period_vs_keff.pdf')
plt.show()
