"""
Turn the SNR curve into throughput and measure how much of a pass is actually
useful.

Throughput per sample = spectral efficiency (from the CQI table) x bandwidth.
This is a single-layer, control-overhead-free estimate - it tracks how data rate
follows geometry, not an exact scheduler output.

The metrics answer the Week-9 question directly: the *visible* window (satellite
above a minimum elevation) is not the same as the *usable* window (a link that
carries data), and the high-rate window is narrower still.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .link_budget import LinkParams, snr_for_pass
from .mcs_tables import snr_to_cqi, cqi_to_efficiency


@dataclass
class ThroughputResult:
    t_s: np.ndarray
    snr_db: np.ndarray
    cqi: np.ndarray
    throughput_mbps: np.ndarray
    visible_s: float          # time above min elevation
    usable_s: float           # time carrying any data (CQI >= 1)
    high_rate_s: float        # time at >= 50% of peak rate
    peak_mbps: float
    mean_visible_mbps: float  # mean rate over the visible window
    data_volume_mb: float     # integrated data volume over the pass (megabytes)
    min_elev_deg: float


def throughput_for_pass(
    pss,
    params: LinkParams = None,
    min_elev_deg: float = 10.0,
    high_rate_frac: float = 0.5,
) -> ThroughputResult:
    params = params or LinkParams()
    snr = snr_for_pass(pss, params)
    cqi = snr_to_cqi(np.where(np.isfinite(snr), snr, -999.0))
    eff = cqi_to_efficiency(cqi)                       # bits/s/Hz
    rate_bps = eff * params.bandwidth_hz               # bits/s
    rate_mbps = rate_bps / 1e6

    visible = pss.elev_deg > min_elev_deg
    rate_mbps = np.where(visible, rate_mbps, 0.0)      # only count in-view time
    cqi = np.where(visible, cqi, 0)

    dt = pss.step_s
    peak = float(rate_mbps.max()) if rate_mbps.size else 0.0
    usable = rate_mbps > 0.0
    high_rate = rate_mbps >= high_rate_frac * peak if peak > 0 else np.zeros_like(rate_mbps, bool)

    visible_s = float(visible.sum() * dt)
    usable_s = float(usable.sum() * dt)
    high_rate_s = float(high_rate.sum() * dt)
    mean_vis = float(rate_mbps[visible].mean()) if visible.any() else 0.0
    # data volume: integrate Mbit/s over seconds -> Mbit -> MB (/8)
    volume_mb = float(rate_mbps.sum() * dt / 8.0)

    return ThroughputResult(
        t_s=pss.t_s,
        snr_db=snr,
        cqi=cqi,
        throughput_mbps=rate_mbps,
        visible_s=visible_s,
        usable_s=usable_s,
        high_rate_s=high_rate_s,
        peak_mbps=peak,
        mean_visible_mbps=mean_vis,
        data_volume_mb=volume_mb,
        min_elev_deg=min_elev_deg,
    )


def volume_concentration(result: ThroughputResult, volume_frac: float = 0.5) -> float:
    """Fraction of the *visible* time that delivers ``volume_frac`` of the total
    data volume, counting the fastest seconds first.

    A small number means the pass's data is concentrated in a short high-rate
    window: e.g. 0.30 means half the bits arrive in the busiest 30% of the time.
    """
    r = np.sort(result.throughput_mbps)[::-1]
    total = r.sum()
    if total <= 0:
        return float("nan")
    cum = np.cumsum(r) / total
    k = int(np.searchsorted(cum, volume_frac)) + 1
    visible_samples = max(int(round(result.visible_s / result.t_s[1] if result.t_s.size > 1 else 1)), 1)
    return float(k / visible_samples)


def horizon_to_peak_ratio(result: ThroughputResult) -> float:
    """Ratio of peak rate to the lowest non-zero (near-horizon) rate."""
    nz = result.throughput_mbps[result.throughput_mbps > 0]
    if nz.size == 0:
        return float("nan")
    return float(result.peak_mbps / nz.min())
