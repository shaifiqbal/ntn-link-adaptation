"""Throughput and volume-concentration metrics."""

import numpy as np

from linkadapt.tle_fetch import load_starlink_set
from linkadapt.pass_geometry import find_passes, compute_pass
from linkadapt.link_budget import LinkParams
from linkadapt.throughput import (
    throughput_for_pass,
    volume_concentration,
    horizon_to_peak_ratio,
)


def _best_pass():
    tles, _ = load_starlink_set(prefer_live=False)
    best = None
    for nm, l1, l2 in tles:
        ps = find_passes(l1, l2, nm, search_hours=6.0, min_elevation_deg=10.0)
        if ps and (best is None or ps[0][0] > best[0]):
            best = (ps[0][0], nm, l1, l2, ps[0][1], ps[0][2])
    _, nm, l1, l2, start, end = best
    return compute_pass(l1, l2, nm, start_offset_s=start,
                        duration_s=end - start, step_s=0.5)


def test_throughput_peak_at_least_mean():
    r = throughput_for_pass(_best_pass(), LinkParams(), min_elev_deg=10.0)
    assert r.peak_mbps >= r.mean_visible_mbps > 0


def test_usable_not_more_than_visible():
    r = throughput_for_pass(_best_pass(), LinkParams(), min_elev_deg=10.0)
    assert r.usable_s <= r.visible_s + 1e-9
    assert r.high_rate_s <= r.visible_s + 1e-9


def test_data_volume_positive():
    r = throughput_for_pass(_best_pass(), LinkParams(), min_elev_deg=10.0)
    assert r.data_volume_mb > 0


def test_concentration_between_zero_and_one():
    r = throughput_for_pass(_best_pass(), LinkParams(), min_elev_deg=10.0)
    c = volume_concentration(r, 0.5)
    assert 0.0 < c <= 1.0
    # half the volume should come from at most half the time (rate is peaked)
    assert c <= 0.5 + 1e-6


def test_horizon_to_peak_ratio_at_least_one():
    r = throughput_for_pass(_best_pass(), LinkParams(), min_elev_deg=10.0)
    assert horizon_to_peak_ratio(r) >= 1.0
