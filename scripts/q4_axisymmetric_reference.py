"""Independent float64 full-axisymmetric Q4 finite-element elastic free-body reference.

The reference integrates a 2-D meridional Q4 discretization of the 3-D
compressible neo-Hookean potential.  It does not call any production force,
mass, transfer, or constitutive routine.
"""
from __future__ import annotations

import os
import time

import numpy as np


RADIUS_M = 0.1
LENGTH_M = 0.2
RHO = 7800.0
MU_PA = 8.0e7
LAME_PA = 1.2e8
V0_M_S = 5.0e-3
END_S = float(os.environ.get("Q4_REFERENCE_END_S", "3.0e-4"))
SAMPLE_S = float(os.environ.get("Q4_REFERENCE_SAMPLE_S", "5.0e-6"))


def _mesh(nz: int, nr: int):
    z = np.linspace(0.0, LENGTH_M, nz + 1)
    r = np.linspace(0.0, RADIUS_M, nr + 1)
    zz, rr = np.meshgrid(z, r, indexing="ij")
    nodes = np.column_stack((zz.ravel(), rr.ravel()))
    ids = []
    for iz in range(nz):
        for ir in range(nr):
            a = iz * (nr + 1) + ir
            # Counter-clockwise in (z, r), matching the reference Q4 ordering.
            ids.append((a, a + nr + 1, a + nr + 2, a + 1))
    return nodes, np.asarray(ids, dtype=np.int64)


def _quadrature(nodes: np.ndarray, ids: np.ndarray):
    points, weights = np.polynomial.legendre.leggauss(3)
    shapes, dref, wref = [], [], []
    for xi, wx in zip(points, weights):
        for eta, wy in zip(points, weights):
            shapes.append(.25 * np.array(((1-xi)*(1-eta), (1+xi)*(1-eta),
                                          (1+xi)*(1+eta), (1-xi)*(1+eta))))
            dref.append(.25 * np.array(((-(1-eta), -(1-xi)),
                                        ((1-eta), -(1+xi)),
                                        ((1+eta), (1+xi)),
                                        (-(1+eta), (1-xi)))))
            wref.append(wx * wy)
    N = np.asarray(shapes)
    dN_dxi = np.asarray(dref)
    x0 = nodes[ids]
    jac = np.einsum("eai,qaj->eqij", x0, dN_dxi)
    det = np.linalg.det(jac)
    if np.any(det <= 0.0):
        raise ValueError("reference element has nonpositive Jacobian")
    dN = np.einsum("qaj,eqji->eqai", dN_dxi, np.linalg.inv(jac))
    R = np.einsum("qa,ea->eq", N, x0[:, :, 1])
    if np.any(R <= 0.0):
        raise ValueError("quadrature point lies on or beyond the axis")
    dV = det * np.asarray(wref)[None, :] * (2.0 * np.pi * R)
    return N, dN, R, dV


def _initial_velocity(nodes: np.ndarray, mass: np.ndarray):
    z, r = nodes.T
    # Smooth, non-affine axial and radial fields; remove only net axial COM drift.
    vz = V0_M_S * np.cos(2.0 * np.pi * z / LENGTH_M) * (0.5 + 0.5*np.cos(np.pi*r/RADIUS_M))
    vz -= np.dot(mass, vz) / np.sum(mass)
    vr = V0_M_S * np.sin(np.pi*z/LENGTH_M) * (r/RADIUS_M)
    vr[r == 0.0] = 0.0
    return np.column_stack((vz, vr))


class _AxisymmetricQ4:
    def __init__(self, nz: int, nr: int):
        self.nodes, self.ids = _mesh(nz, nr)
        self.N, self.dN, self.R, self.dV = _quadrature(self.nodes, self.ids)
        local_mass = RHO * np.einsum("eq,qa->ea", self.dV, self.N)
        self.mass = np.zeros(len(self.nodes), dtype=np.float64)
        np.add.at(self.mass, self.ids.ravel(), local_mass.ravel())
        if np.any(self.mass <= 0.0):
            raise ValueError("nonpositive lumped physical mass")
        self.axis = self.nodes[:, 1] == 0.0
        self.velocity0 = _initial_velocity(self.nodes, self.mass)

    def potential_gradient(self, displacement: np.ndarray):
        ue = displacement[self.ids]
        grad_u = np.einsum("eai,eqaj->eqij", ue, self.dN)
        F = grad_u + np.eye(2)[None, None, :, :]
        ur = np.einsum("qa,ea->eq", self.N, ue[:, :, 1])
        theta = 1.0 + ur / self.R
        det2 = np.linalg.det(F)
        J = det2 * theta
        if np.any(det2 <= 0.0) or np.any(theta <= 0.0) or np.any(J <= 0.0):
            raise ValueError("nonpositive accepted axisymmetric deformation determinant")
        logJ = np.log(J)
        invT = np.linalg.inv(F).swapaxes(2, 3)
        P = MU_PA * (F - invT) + LAME_PA * logJ[:, :, None, None] * invT
        Ptheta = MU_PA * (theta - 1.0/theta) + LAME_PA * logJ/theta
        density = (.5*MU_PA*(np.sum(F*F, axis=(2, 3)) + theta*theta - 3.0 - 2.0*logJ)
                   + .5*LAME_PA*logJ*logJ)
        energy = float(np.sum(self.dV * density))
        local = np.einsum("eq,eqaj,eqij->eai", self.dV, self.dN, P)
        local[:, :, 1] += np.einsum("eq,qa,eq->ea", self.dV/self.R, self.N, Ptheta)
        gradient = np.zeros_like(displacement)
        np.add.at(gradient, self.ids.ravel(), local.reshape(-1, 2))
        # The axis is an essential regularity condition: no independent radial DOF.
        gradient[self.axis, 1] = 0.0
        return energy, gradient, float(np.min(J))

    def kinetic(self, velocity: np.ndarray):
        return .5 * float(np.sum(self.mass[:, None] * velocity * velocity))

    def integrate(self, dt: float, sample_every_s: float):
        steps = round(END_S / dt)
        if not np.isclose(steps * dt, END_S, rtol=0.0, atol=1e-18):
            raise ValueError("dt must divide the fixed physical endpoint")
        u = np.zeros_like(self.nodes)
        v = self.velocity0.copy()
        v[self.axis, 1] = 0.0
        U, grad, minJ = self.potential_gradient(u)
        K0 = self.kinetic(v)
        energy0 = K0 + U
        times_per_sample = round(sample_every_s / dt)
        if times_per_sample < 1 or not np.isclose(times_per_sample*dt, sample_every_s):
            raise ValueError("sample interval must be an integer multiple of dt")
        rows = []
        fields = []
        max_axial_internal_force_N = 0.0
        start = time.perf_counter()
        for step in range(steps + 1):
            if step % times_per_sample == 0 or step == steps:
                K = self.kinetic(v)
                rows.append(dict(step=step, time_s=step*dt, K_trans_J=K,
                                 U_elastic_J=U, E_phys_J=K+U,
                                 energy_residual_J=K+U-energy0,
                                 axial_momentum_Ns=float(np.dot(self.mass, v[:, 0])),
                                 radial_momentum_diagnostic_Ns=float(np.dot(self.mass, v[:, 1])),
                                 minimum_J=minJ, external_work_J=0.0, contact_work_J=0.0))
                fields.append((u.copy(), v.copy()))
            if step == steps:
                break
            a = -grad / self.mass[:, None]
            max_axial_internal_force_N = max(
                max_axial_internal_force_N, abs(float(np.sum(grad[:, 0])))
            )
            a[self.axis, 1] = 0.0
            vh = v + .5*dt*a
            un = u + dt*vh
            Un, gradn, minJn = self.potential_gradient(un)
            an = -gradn / self.mass[:, None]
            max_axial_internal_force_N = max(
                max_axial_internal_force_N, abs(float(np.sum(gradn[:, 0])))
            )
            an[self.axis, 1] = 0.0
            v = vh + .5*dt*an
            u, U, grad, minJ = un, Un, gradn, minJn
        return dict(rows=rows, fields=fields, runtime_s=time.perf_counter()-start,
                    max_axial_internal_force_N=max_axial_internal_force_N,
                    initial_energy_J=energy0, initial_kinetic_J=K0,
                    max_relative_energy_drift=max(abs(x["energy_residual_J"]) for x in rows)
                    / max(abs(energy0), 1e-300))


def _common_observation(model: _AxisymmetricQ4, field: np.ndarray):
    # Fixed tensor product observation points, independent of all FE meshes.
    z = np.linspace(0.0, LENGTH_M, 25)
    r = np.linspace(0.0, RADIUS_M, 17)[1:]
    zz, rr = np.meshgrid(z, r, indexing="ij")
    q = np.column_stack((zz.ravel(), rr.ravel()))
    # Bilinear interpolation in the structured nodal grid.
    nz = len(np.unique(model.nodes[:, 0])) - 1
    nr = len(np.unique(model.nodes[:, 1])) - 1
    hz, hr = LENGTH_M/nz, RADIUS_M/nr
    iz = np.minimum((q[:, 0]/hz).astype(int), nz-1)
    ir = np.minimum((q[:, 1]/hr).astype(int), nr-1)
    a = iz*(nr+1)+ir
    tz, tr = q[:, 0]/hz-iz, q[:, 1]/hr-ir
    N = np.column_stack(((1-tz)*(1-tr), (1-tz)*tr, tz*tr, tz*(1-tr)))
    cell = np.column_stack((a, a+1, a+nr+2, a+nr+1))
    return np.einsum("qa,qai->qi", N, field[cell])
