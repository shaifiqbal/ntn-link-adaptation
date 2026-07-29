"""
Propagate a satellite over a ground station and derive the per-sample geometry
this project needs: slant range, range-rate, range-acceleration, elevation, and
the resulting uncompensated timing advance and Doppler.

Range-rate and range-acceleration are obtained by numerical differentiation of
the slant range on a uniform time grid (numpy.gradient). For a smooth LEO pass
sampled finely this tracks the analytic derivatives closely and keeps the code
dependency-light and easy to audit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skyfield.api import EarthSatellite, load, wgs84

from .nr_tolerances import DEFAULT_CARRIER_HZ, doppler_hz, round_trip_ta_us

# Aberdeen ground station - fixed across the whole series.
ABERDEEN_LAT_DEG = 57.1497
ABERDEEN_LON_DEG = -2.0943
ABERDEEN_ELEV_M = 65.0


@dataclass
class Pass:
    """A single satellite pass sampled on a uniform time grid."""

    name: str
    step_s: float
    t_s: np.ndarray          # seconds since the first sample
    elev_deg: np.ndarray     # elevation angle
    range_m: np.ndarray      # slant range
    range_rate_m_s: np.ndarray   # d(range)/dt
    range_accel_m_s2: np.ndarray  # d2(range)/dt2
    ta_us: np.ndarray        # uncompensated round-trip timing advance
    doppler_hz: np.ndarray   # uncompensated carrier Doppler

    def __len__(self) -> int:
        return int(self.t_s.size)

    @property
    def max_elev_deg(self) -> float:
        return float(self.elev_deg.max())

    @property
    def duration_s(self) -> float:
        return float(self.t_s[-1] - self.t_s[0])


def _timescale():
    return load.timescale()


def build_satellite(line1: str, line2: str, name: str, ts=None) -> EarthSatellite:
    ts = ts or _timescale()
    return EarthSatellite(line1, line2, name, ts)


def _ground_station(lat_deg, lon_deg, elev_m):
    return wgs84.latlon(lat_deg, lon_deg, elev_m)


def compute_pass(
    line1: str,
    line2: str,
    name: str,
    start_offset_s: float,
    duration_s: float,
    step_s: float = 0.5,
    lat_deg: float = ABERDEEN_LAT_DEG,
    lon_deg: float = ABERDEEN_LON_DEG,
    elev_m: float = ABERDEEN_ELEV_M,
    carrier_hz: float = DEFAULT_CARRIER_HZ,
    start_time=None,
    ts=None,
) -> Pass:
    """Sample the geometry over [start_offset_s, start_offset_s + duration_s].

    ``start_time`` defaults to the TLE epoch, so a fresh live TLE is always
    propagated near its own epoch where SGP4 is most accurate.
    """
    ts = ts or _timescale()
    sat = build_satellite(line1, line2, name, ts)
    gs = _ground_station(lat_deg, lon_deg, elev_m)

    epoch = start_time if start_time is not None else sat.epoch
    n = int(round(duration_s / step_s)) + 1
    offsets = start_offset_s + np.arange(n) * step_s          # seconds
    t = ts.tt_jd(epoch.tt + offsets / 86400.0)

    topo = (sat - gs).at(t)
    alt, _az, dist = topo.altaz()
    elev_deg = alt.degrees
    range_m = dist.m.astype(float)

    range_rate = np.gradient(range_m, step_s)
    range_accel = np.gradient(range_rate, step_s)

    ta_us = np.array([round_trip_ta_us(r) for r in range_m])
    dop_hz = np.array([doppler_hz(rr, carrier_hz) for rr in range_rate])

    t_s = offsets - offsets[0]
    return Pass(
        name=name,
        step_s=step_s,
        t_s=t_s,
        elev_deg=elev_deg,
        range_m=range_m,
        range_rate_m_s=range_rate,
        range_accel_m_s2=range_accel,
        ta_us=ta_us,
        doppler_hz=dop_hz,
    )


def find_passes(
    line1: str,
    line2: str,
    name: str,
    search_hours: float = 24.0,
    coarse_step_s: float = 30.0,
    min_elevation_deg: float = 5.0,
    lat_deg: float = ABERDEEN_LAT_DEG,
    lon_deg: float = ABERDEEN_LON_DEG,
    elev_m: float = ABERDEEN_ELEV_M,
    ts=None,
):
    """Return visible passes as (max_elev_deg, start_offset_s, end_offset_s),
    sorted by max elevation descending. Coarse scan, intended to pick a pass to
    analyse in detail with ``compute_pass``.
    """
    ts = ts or _timescale()
    sat = build_satellite(line1, line2, name, ts)
    gs = _ground_station(lat_deg, lon_deg, elev_m)

    n = int(round(search_hours * 3600.0 / coarse_step_s)) + 1
    offsets = np.arange(n) * coarse_step_s
    t = ts.tt_jd(sat.epoch.tt + offsets / 86400.0)
    elev = (sat - gs).at(t).altaz()[0].degrees

    above = elev > min_elevation_deg
    passes = []
    i = 0
    while i < above.size:
        if above[i]:
            j = i
            while j < above.size and above[j]:
                j += 1
            seg = elev[i:j]
            passes.append((float(seg.max()), float(offsets[i]), float(offsets[j - 1])))
            i = j
        else:
            i += 1
    passes.sort(reverse=True)
    return passes
