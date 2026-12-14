"""Policy and closed-loop constants of Appendix 'Constants' (Eqs. LPi, kPieta, kPizeta, Lcl, keta, CH, CHcon, CHzeta)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ..plants.base import PlantConstants
from ..policies.graphon import GraphonNetwork, GraphonSpec, _cap


def _norm(w: np.ndarray) -> float:
    return float(np.linalg.norm(w, 2))


@dataclass
class PolicyConstants:
    L_enc_s: float
    L_enc_xi: float
    L_enc_x: float
    L_dec_h: float
    L_dec_xi: float
    L_dec_x: float
    norm_U: List[float]
    norm_V: List[float]
    L_W: float
    R_W: float
    L_beta: float
    beta_max: float
    R0: float

    @property
    def layers(self) -> int:
        return len(self.norm_U)

    def layer_norms(self, zeta: float = 0.0) -> List[float]:
        """Lambda_l(zeta) = ||U_l|| + (1 + zeta) ||V_l||."""
        return [u + (1.0 + zeta) * v for u, v in zip(self.norm_U, self.norm_V)]

    def Lambda(self, zeta: float = 0.0) -> float:
        return float(np.prod(self.layer_norms(zeta)))

    def Lambda_after(self, l: int, zeta: float = 0.0) -> float:
        norms = self.layer_norms(zeta)
        return float(np.prod(norms[l + 1:])) if l + 1 < len(norms) else 1.0

    def activation_bounds(self) -> List[float]:
        """R_0, ..., R_{L-1}: R_l = Lambda_l(0) R_{l-1} + beta_max."""
        norms = self.layer_norms(0.0)
        out = [self.R0]
        for l in range(len(norms) - 1):
            out.append(norms[l] * out[-1] + self.beta_max)
        return out

    def L_Pi(self) -> float:
        return self.L_dec_h * self.L_enc_s * self.Lambda(0.0)

    def kappa_Pi_eta(self, L_xi: float, zeta: float = 0.0) -> float:
        R = self.activation_bounds()
        inner = self.Lambda(zeta) * (self.L_enc_xi * L_xi + self.L_enc_x)
        for l in range(self.layers):
            inner += self.Lambda_after(l, zeta) * (2.0 * self.L_W * self.norm_V[l] * R[l] + self.L_beta)
        return self.L_dec_h * inner + self.L_dec_xi * L_xi + self.L_dec_x

    def kappa_Pi_zeta(self, zeta: float = 1.0) -> float:
        R = self.activation_bounds()
        return self.L_dec_h * sum(self.Lambda_after(l, zeta) * self.norm_V[l] * R[l] for l in range(self.layers))

    def budget_excess(self, lambda_max: float) -> float:
        return float(sum(max(v - lambda_max, 0.0) for v in self.layer_norms(0.0)))


def policy_constants(network: GraphonNetwork, params: Dict[str, np.ndarray], cond_bound: float,
                     batch_index: int = 0) -> PolicyConstants:
    sp = network.spec
    on = sp.budget == "spectral"
    p = {k: np.asarray(v)[batch_index:batch_index + 1] for k, v in params.items()}
    eff = lambda name, cap: _cap(p[name], cap, on)[0]
    w1, w2 = eff("enc_w1", sp.enc_cap), eff("enc_w2", sp.enc_cap)
    n2 = _norm(w2)
    ds, px = sp.d_s, sp.xi_dim
    L_enc_s = _norm(w1[:ds]) * n2
    L_enc_xi = _norm(w1[ds:ds + px]) * n2
    L_enc_x = _norm(w1[ds + px:]) * n2
    d1, d2 = eff("dec_w1", sp.dec_cap), eff("dec_w2", sp.dec_cap)
    nd2 = _norm(d2)
    L_dec_h = _norm(d1[:sp.d_h]) * nd2
    L_dec_xi = _norm(d1[sp.d_h:sp.d_h + px]) * nd2
    L_dec_x = _norm(d1[sp.d_h + px:]) * nd2
    nu, nv, lw, rw, lb, bm = [], [], 0.0, 0.0, 0.0, 0.0
    for l in range(sp.layers):
        nu.append(_norm(eff(f"U{l}", sp.u_cap)))
        nv.append(_norm(eff(f"V{l}", sp.v_cap)))
        wb = eff(f"bw{l}", sp.beta_cap)
        lb = max(lb, _norm(wb))
        bm = max(bm, _norm(wb) * cond_bound + float(np.linalg.norm(p[f"bb{l}"])))
        if sp.kernel == "radial":
            le = _norm(eff(f"ew1_{l}", sp.embed_cap)) * _norm(eff(f"ew2_{l}", sp.embed_cap))
            tau = float(np.clip(np.exp(p[f"logtau{l}"]), sp.tau_min, sp.tau_max).ravel()[0])
            amp = float(np.abs(np.tanh(p[f"amp{l}"])).ravel()[0])
            lw = max(lw, amp * le / tau)
            rw = max(rw, amp)
        else:
            lu = _norm(eff(f"fw1_{l}", sp.embed_cap)) * _norm(eff(f"fw2_{l}", sp.embed_cap))
            lam = np.abs(np.tanh(p[f"lam{l}"])) / sp.rank
            lw = max(lw, float(np.linalg.norm(lam)) * lu)
            rw = max(rw, float(lam.sum()))
    r0 = n2 * np.sqrt(sp.enc_hidden) + float(np.linalg.norm(p["enc_b2"]))
    return PolicyConstants(L_enc_s, L_enc_xi, L_enc_x, L_dec_h, L_dec_xi, L_dec_x, nu, nv, lw, rw, lb, bm, r0)


@dataclass
class TransferConstants:
    L_cl: float
    L_Pi: float
    kappa_eta: float
    kappa_zeta: float
    kappa_Pi_eta: float
    kappa_Pi_zeta: float
    C_H: float
    C_H_con: Optional[float]
    C_H_plus: float
    C_H_zeta: float
    amplification: float

    def as_dict(self) -> Dict[str, float]:
        return {k: v for k, v in self.__dict__.items() if v is not None}


def _exp_factor(L_cl: float, tau: float, delta: float) -> float:
    return float(np.expm1(L_cl * tau) / (delta * L_cl))


def _C_H(plant: PlantConstants, L_Pi, L_cl, k_eta, k_Pi_eta, tau, delta, horizon) -> float:
    first = plant.L_ell * (1.0 + L_Pi) * (plant.L_0 + k_eta / L_cl) * _exp_factor(L_cl, tau, delta)
    second = horizon * (plant.L_ell * k_Pi_eta + plant.L_ell_xi * plant.L_xi)
    return float(first + second)


def transfer_constants(plant: PlantConstants, pol: PolicyConstants, delta: float, horizon: int,
                       contraction_rate: Optional[float] = None) -> TransferConstants:
    """Constants of Theorems 1 and 2 for dense (zeta = 0) and sparse (zeta = 1) wiring."""
    tau = delta * horizon
    L_Pi = pol.L_Pi()
    L_cl = plant.L_F_s + plant.L_F_a * L_Pi + 2.0 * plant.k_max * plant.L_G
    kPe0 = pol.kappa_Pi_eta(plant.L_xi, 0.0)
    k_eta = plant.L_F_a * kPe0 + plant.L_F_xi * plant.L_xi + 2.0 * plant.L_K * plant.G_max
    C_H = _C_H(plant, L_Pi, L_cl, k_eta, kPe0, tau, delta, horizon)
    C_con = None
    if contraction_rate is not None and contraction_rate > 0:
        lam = contraction_rate
        C_con = float(plant.L_ell * (1.0 + L_Pi) * (plant.L_0 / (delta * lam) + horizon * k_eta / lam)
                      + horizon * (plant.L_ell * kPe0 + plant.L_ell_xi * plant.L_xi))
    kPe1 = pol.kappa_Pi_eta(plant.L_xi, 1.0)
    k_eta1 = plant.L_F_a * kPe1 + plant.L_F_xi * plant.L_xi + 2.0 * plant.L_K * plant.G_max
    C_plus = _C_H(plant, L_Pi, L_cl, k_eta1, kPe1, tau, delta, horizon)
    kPz = pol.kappa_Pi_zeta(1.0)
    k_zeta = plant.L_F_a * kPz
    C_zeta = float(plant.L_ell * (1.0 + L_Pi) * (k_zeta / L_cl) * _exp_factor(L_cl, tau, delta)
                   + horizon * plant.L_ell * kPz)
    return TransferConstants(L_cl, L_Pi, k_eta, k_zeta, kPe0, kPz, C_H, C_con, C_plus, C_zeta,
                             float(np.exp(L_cl * tau)))
