from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
from numpy.linalg import lstsq

from io_utils import RPCCoeffs

logger = logging.getLogger(__name__)

EARTH_RADIUS = 6_371_000.0


def _poly20(coeffs: np.ndarray, P: np.ndarray, L: np.ndarray, H: np.ndarray) -> np.ndarray:
    # GDAL / RPC00B term order. don't reshuffle
    c = coeffs
    return (
        c[0]
        + c[1] * L
        + c[2] * P
        + c[3] * H
        + c[4] * L * P
        + c[5] * L * H
        + c[6] * P * H
        + c[7] * L * L
        + c[8] * P * P
        + c[9] * H * H
        + c[10] * P * L * H
        + c[11] * L * L * L
        + c[12] * L * P * P
        + c[13] * L * H * H
        + c[14] * L * L * P
        + c[15] * P * P * P
        + c[16] * P * H * H
        + c[17] * L * L * H
        + c[18] * P * P * H
        + c[19] * H * H * H
    )


def _design_matrix(P: np.ndarray, L: np.ndarray, H: np.ndarray) -> np.ndarray:
    N = P.size
    P = P.ravel()
    L = L.ravel()
    H = H.ravel()
    A = np.column_stack(
        [
            np.ones(N),
            L, P, H,
            L * P, L * H, P * H,
            L * L, P * P, H * H,
            P * L * H,
            L ** 3, L * P ** 2, L * H ** 2, L ** 2 * P,
            P ** 3, P * H ** 2, L ** 2 * H, P ** 2 * H,
            H ** 3,
        ]
    )
    return A


class RPCModel:
    def __init__(self, rpc: RPCCoeffs) -> None:
        self.rpc = rpc
        self.affine = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 1.0])

    def _norm_obj(
        self, lat: np.ndarray, lon: np.ndarray, h: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        r = self.rpc
        P = (np.asarray(lat, dtype=np.float64) - r.lat_off) / r.lat_scale
        L = (np.asarray(lon, dtype=np.float64) - r.lon_off) / r.lon_scale
        H = (np.asarray(h, dtype=np.float64) - r.height_off) / r.height_scale
        return P, L, H

    def _denorm_img(
        self, line_n: np.ndarray, samp_n: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        r = self.rpc
        line = np.asarray(line_n, dtype=np.float64) * r.line_scale + r.line_off
        samp = np.asarray(samp_n, dtype=np.float64) * r.samp_scale + r.samp_off
        return line, samp

    def _norm_img(
        self, line: np.ndarray, samp: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        r = self.rpc
        line_n = (np.asarray(line, dtype=np.float64) - r.line_off) / r.line_scale
        samp_n = (np.asarray(samp, dtype=np.float64) - r.samp_off) / r.samp_scale
        return line_n, samp_n

    def forward(
        self,
        lat: np.ndarray,
        lon: np.ndarray,
        h: np.ndarray,
        apply_affine: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        P, L, H = self._norm_obj(lat, lon, h)
        r = self.rpc
        line_n = _poly20(r.line_num_coeff, P, L, H) / _poly20(r.line_den_coeff, P, L, H)
        samp_n = _poly20(r.samp_num_coeff, P, L, H) / _poly20(r.samp_den_coeff, P, L, H)
        line, samp = self._denorm_img(line_n, samp_n)
        if apply_affine:
            a = self.affine
            line_c = a[0] + a[1] * line + a[2] * samp
            samp_c = a[3] + a[4] * line + a[5] * samp
            return line_c, samp_c
        return line, samp

    def inverse(
        self,
        line: np.ndarray,
        samp: np.ndarray,
        h: np.ndarray,
        max_iter: int = 20,
        tol: float = 1e-10,
    ) -> Tuple[np.ndarray, np.ndarray]:
        line = np.asarray(line, dtype=np.float64)
        samp = np.asarray(samp, dtype=np.float64)
        h = np.asarray(h, dtype=np.float64) * np.ones_like(line)
        lat = np.full_like(line, self.rpc.lat_off)
        lon = np.full_like(line, self.rpc.lon_off)

        for _ in range(max_iter):
            pred_line, pred_samp = self.forward(lat, lon, h, apply_affine=True)
            dl = line - pred_line
            ds = samp - pred_samp
            if np.max(np.abs(dl)) < tol and np.max(np.abs(ds)) < tol:
                break
            eps_lat = self.rpc.lat_scale * 1e-6
            eps_lon = self.rpc.lon_scale * 1e-6
            l1, s1 = self.forward(lat + eps_lat, lon, h, apply_affine=True)
            l2, s2 = self.forward(lat, lon + eps_lon, h, apply_affine=True)
            dl_dlat = (l1 - pred_line) / eps_lat
            ds_dlat = (s1 - pred_samp) / eps_lat
            dl_dlon = (l2 - pred_line) / eps_lon
            ds_dlon = (s2 - pred_samp) / eps_lon
            det = dl_dlat * ds_dlon - dl_dlon * ds_dlat
            det = np.where(np.abs(det) < 1e-30, 1e-30, det)
            d_lat = (dl * ds_dlon - ds * dl_dlon) / det
            d_lon = (ds * dl_dlat - dl * ds_dlat) / det
            lat = lat + d_lat
            lon = lon + d_lon
        return lat, lon

    def viewing_direction(
        self, lat: float, lon: float, h: float, delta_h: float = 50.0
    ) -> np.ndarray:
        h_low = h
        h_high = h + delta_h
        # same pixel, two heights, difference gives the ray
        line, samp = self.forward(lat, lon, h_low, apply_affine=True)
        lat2, lon2 = self.inverse(line, samp, h_high)
        lat2 = float(lat2)
        lon2 = float(lon2)
        dlat = lat2 - lat
        dlon = lon2 - lon
        cos_lat = np.cos(np.radians(lat))
        dE = dlon * np.radians(1) * EARTH_RADIUS * cos_lat
        dN = dlat * np.radians(1) * EARTH_RADIUS
        dU = delta_h
        vec = np.array([dE, dN, dU])
        norm = np.linalg.norm(vec)
        if norm < 1e-12:
            return np.array([0.0, 0.0, 1.0])
        return vec / norm

    def incidence_angle(
        self, lat: float, lon: float, h: float, delta_h: float = 50.0
    ) -> float:
        v = self.viewing_direction(lat, lon, h, delta_h)
        cos_inc = np.abs(v[2])
        return float(np.degrees(np.arccos(np.clip(cos_inc, -1, 1))))

    def set_affine(self, affine: np.ndarray) -> None:
        self.affine = np.asarray(affine, dtype=np.float64)

    def reset_affine(self) -> None:
        self.affine = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 1.0])

    def generate_virtual_control_points(
        self,
        n_lat: int = 20,
        n_lon: int = 20,
        n_h: int = 10,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r = self.rpc
        lat_range = np.linspace(
            r.lat_off - r.lat_scale, r.lat_off + r.lat_scale, n_lat
        )
        lon_range = np.linspace(
            r.lon_off - r.lon_scale, r.lon_off + r.lon_scale, n_lon
        )
        h_range = np.linspace(
            r.height_off - r.height_scale,
            r.height_off + r.height_scale,
            n_h,
        )
        LAT, LON, H = np.meshgrid(lat_range, lon_range, h_range, indexing="ij")
        lat_flat = LAT.ravel()
        lon_flat = LON.ravel()
        h_flat = H.ravel()
        # affine baked in here so the refit picks it up
        line_flat, samp_flat = self.forward(
            lat_flat, lon_flat, h_flat, apply_affine=True
        )
        return lat_flat, lon_flat, h_flat, line_flat, samp_flat

    def refit_forward_rpc(
        self,
        n_lat: int = 20,
        n_lon: int = 20,
        n_h: int = 10,
    ) -> RPCCoeffs:
        lat, lon, h, line, samp = self.generate_virtual_control_points(
            n_lat, n_lon, n_h
        )
        r = self.rpc
        P, L, H = self._norm_obj(lat, lon, h)
        line_n = (line - r.line_off) / r.line_scale
        samp_n = (samp - r.samp_off) / r.samp_scale
        A = _design_matrix(P, L, H)
        line_num, line_den = _fit_rational(A, line_n)
        samp_num, samp_den = _fit_rational(A, samp_n)
        new_rpc = RPCCoeffs(
            line_off=r.line_off,
            samp_off=r.samp_off,
            lat_off=r.lat_off,
            lon_off=r.lon_off,
            height_off=r.height_off,
            line_scale=r.line_scale,
            samp_scale=r.samp_scale,
            lat_scale=r.lat_scale,
            lon_scale=r.lon_scale,
            height_scale=r.height_scale,
            line_num_coeff=line_num,
            line_den_coeff=line_den,
            samp_num_coeff=samp_num,
            samp_den_coeff=samp_den,
        )
        return new_rpc

    def fit_inverse_rpc(
        self,
        n_lat: int = 20,
        n_lon: int = 20,
        n_h: int = 10,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        lat, lon, h, line, samp = self.generate_virtual_control_points(
            n_lat, n_lon, n_h
        )
        r = self.rpc
        P_n = (lat - r.lat_off) / r.lat_scale
        L_n = (lon - r.lon_off) / r.lon_scale
        # inverse uses (samp_n, line_n, h_n) as polynomial inputs
        samp_n = (samp - r.samp_off) / r.samp_scale
        line_n = (line - r.line_off) / r.line_scale
        h_n = (h - r.height_off) / r.height_scale
        A = _design_matrix(samp_n, line_n, h_n)
        lat_num, lat_den = _fit_rational(A, P_n)
        lon_num, lon_den = _fit_rational(A, L_n)
        return lat_num, lat_den, lon_num, lon_den


def intersection_angle(
    model_a: RPCModel,
    model_b: RPCModel,
    lat: float,
    lon: float,
    h: float,
    delta_h: float = 50.0,
) -> float:
    va = model_a.viewing_direction(lat, lon, h, delta_h)
    vb = model_b.viewing_direction(lat, lon, h, delta_h)
    cos_angle = np.clip(np.dot(va, vb), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def mean_intersection_angle(
    model_a: RPCModel,
    model_b: RPCModel,
    h: float = 0.0,
    delta_h: float = 50.0,
    n_samples: int = 25,
) -> float:
    rpc_a, rpc_b = model_a.rpc, model_b.rpc
    lat_lo = max(rpc_a.lat_off - rpc_a.lat_scale, rpc_b.lat_off - rpc_b.lat_scale)
    lat_hi = min(rpc_a.lat_off + rpc_a.lat_scale, rpc_b.lat_off + rpc_b.lat_scale)
    lon_lo = max(rpc_a.lon_off - rpc_a.lon_scale, rpc_b.lon_off - rpc_b.lon_scale)
    lon_hi = min(rpc_a.lon_off + rpc_a.lon_scale, rpc_b.lon_off + rpc_b.lon_scale)
    if lat_lo >= lat_hi or lon_lo >= lon_hi:
        logger.warning("No overlapping footprint; returning 180 deg.")
        return 180.0

    n = int(np.sqrt(n_samples))
    lats = np.linspace(lat_lo, lat_hi, max(n, 2))
    lons = np.linspace(lon_lo, lon_hi, max(n, 2))
    angles = []
    for la in lats:
        for lo in lons:
            a = intersection_angle(model_a, model_b, la, lo, h, delta_h)
            angles.append(a)
    return float(np.mean(angles))


def _fit_rational(
    A: np.ndarray, y: np.ndarray, max_iter: int = 10
) -> Tuple[np.ndarray, np.ndarray]:
    """IRLS for y = num/den with den[0] pinned to 1."""
    N = A.shape[0]
    # warm start: polynomial fit (den = 1)
    num_coeff, _, _, _ = lstsq(A, y, rcond=None)
    den_coeff = np.zeros(20)
    den_coeff[0] = 1.0

    for _ in range(max_iter):
        den_vals = A @ den_coeff
        B = np.hstack([A, -np.diag(y) @ A[:, 1:]])
        rhs = y
        weights = 1.0 / np.maximum(np.abs(den_vals), 1e-12)
        Bw = B * weights[:, None]
        rhs_w = rhs * weights
        sol, _, _, _ = lstsq(Bw, rhs_w, rcond=None)
        num_coeff = sol[:20]
        den_coeff = np.zeros(20)
        den_coeff[0] = 1.0
        den_coeff[1:] = sol[20:]

    return num_coeff, den_coeff
