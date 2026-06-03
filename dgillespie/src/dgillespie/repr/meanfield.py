#!/bin/env python3

from functools import partial
from scipy.integrate import RK45
from scipy.signal import find_peaks
import numpy as np

def compute_dphidt(t, phi, ks):
    kp, Kd, n = ks
    kd = 1  # degradation time is fundamental time unit
    rs = np.array(
        [
            kp * 1 / (1 + (phi[2] / Kd) ** n) - kd * phi[0],
            kp * 1 / (1 + (phi[0] / Kd) ** n) - kd * phi[1],
            kp * 1 / (1 + (phi[1] / Kd) ** n) - kd * phi[2],
        ]
    )
    return rs


def integrate_meanfield(ks, phi_init, t_final):
    ts = [0.0]
    phis = [phi_init]
    integrator = RK45(
        lambda t, y: compute_dphidt(t, y, ks),
        t0=0,
        y0=phi_init,
        t_bound=t_final,
        rtol=1e-6,
        atol=1e-9,
    )
    while integrator.status == "running":
        integrator.step()
        ts.append(integrator.t)
        phis.append(integrator.y)
    return np.asarray(ts), np.asarray(phis)


def compute_dphidt__dimensionless(t, phi, ks):
    keff, n = ks
    rs = np.array(
        [
            keff * 1 / (1 + phi[2] ** n) - phi[0],
            keff * 1 / (1 + phi[0] ** n) - phi[1],
            keff * 1 / (1 + phi[1] ** n) - phi[2],
        ]
    )
    return rs


def integrate_meanfield__dimensionless(ks, phi_init, t_final=None):
    ts = [0.0]
    phis = [phi_init]
    compute_dphidt__eff = partial(compute_dphidt__dimensionless, ks=ks)
    if t_final is None:
        integrator = RK45(
            compute_dphidt__eff,
            t0=0,
            y0=phi_init,
            t_bound=100.0,
            rtol=1e-6,
            atol=1e-9,
            max_step=0.05,
        )
        while (
            integrator.status == "running"
            and len(
                find_peaks(
                    np.asarray(phis)[:, 1], height=None, distance=None, prominence=0.1
                )[0]
            )
            < 10
        ):
            integrator.step()
            ts.append(integrator.t)
            phis.append(integrator.y)
    else:
        integrator = RK45(
            compute_dphidt__eff,
            t0=0,
            y0=phi_init,
            t_bound=t_final,
            rtol=1e-6,
            atol=1e-9,
        )
        while integrator.status == "running":
            integrator.step()
            ts.append(integrator.t)
            phis.append(integrator.y)

    return np.asarray(ts), np.asarray(phis)
