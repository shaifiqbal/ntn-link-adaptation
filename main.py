"""
Run the link-adaptation study on a real LEO pass over Aberdeen and save the plot.

Fetches the live Starlink constellation from Celestrak when a network is
available and falls back to the bundled sample set offline. Picks the highest
pass, turns geometry into SNR -> CQI -> throughput, and prints how concentrated
the deliverable data is in the high-elevation part of the pass.
"""

from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from linkadapt.tle_fetch import load_starlink_set
from linkadapt.pass_geometry import find_passes, compute_pass
from linkadapt.link_budget import LinkParams, snr_for_pass
from linkadapt.throughput import (
    throughput_for_pass,
    volume_concentration,
    horizon_to_peak_ratio,
)
from linkadapt.ml_model import train_cqi_predictor

STEP_S = 0.5
MIN_ELEV = 10.0
PARAMS = LinkParams()


def _all_passes(tles, max_sats=12):
    """Compute the best pass for up to max_sats satellites (for the ML set)."""
    passes = []
    for nm, l1, l2 in tles[:max_sats]:
        ps = find_passes(l1, l2, nm, search_hours=6.0, min_elevation_deg=MIN_ELEV)
        if ps:
            me, start, end = ps[0]
            passes.append(compute_pass(l1, l2, nm, start_offset_s=start,
                                       duration_s=end - start, step_s=STEP_S))
    return passes


def main() -> None:
    tles, source = load_starlink_set(prefer_live=True, limit=40)
    print(f"TLE source: {source}   ({len(tles)} satellites)")

    passes = _all_passes(tles)
    if not passes:
        raise SystemExit("no visible passes found")
    passes.sort(key=lambda p: p.max_elev_deg, reverse=True)
    pss = passes[0]
    print(f"Analysing highest pass: {pss.name}, max elevation "
          f"{pss.max_elev_deg:.1f} deg, {pss.duration_s:.0f} s in view\n")

    r = throughput_for_pass(pss, PARAMS, min_elev_deg=MIN_ELEV)
    snr = snr_for_pass(pss, PARAMS)
    fin = snr[np.isfinite(snr)]

    print("=== Link adaptation over the pass ===")
    print(f"SNR range          : {fin.min():.1f} .. {fin.max():.1f} dB")
    print(f"peak CQI / rate    : CQI {int(r.cqi.max())}  /  {r.peak_mbps:.1f} Mbps")
    print(f"mean rate (visible): {r.mean_visible_mbps:.1f} Mbps")
    print(f"visible time       : {r.visible_s:.0f} s")
    print(f"usable time        : {r.usable_s:.0f} s "
          f"({100*r.usable_s/r.visible_s:.0f}% of visible)")
    print(f"high-rate time     : {r.high_rate_s:.0f} s "
          f"({100*r.high_rate_s/r.visible_s:.0f}% of visible, >= 50% of peak)")
    print(f"data volume/pass   : {r.data_volume_mb:.0f} MB")

    c50 = volume_concentration(r, 0.5)
    c80 = volume_concentration(r, 0.8)
    ratio = horizon_to_peak_ratio(r)
    print(f"\n--> half the data arrives in the busiest {c50*100:.0f}% of the visible time")
    print(f"--> 80% of the data arrives in the busiest {c80*100:.0f}% of the time")
    print(f"--> peak rate is {ratio:.1f}x the near-horizon rate")
    print("--> visibility is not capacity: coverage time is dominated by low-rate "
          "geometry")

    # light ML check
    pred = train_cqi_predictor(passes, PARAMS, min_elev_deg=MIN_ELEV)
    print(f"\n--> CQI predicted from (elevation, range) alone: held-out R2 = "
          f"{pred.r2:.3f} - the operating point is essentially a geometry lookup")

    _plot(pss, r, snr, c50, source)
    print("\nSaved plot: link_adaptation.png")


def _plot(pss, r, snr, c50, source):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    vis = pss.elev_deg > r.min_elev_deg
    t = pss.t_s

    # A: throughput and elevation vs time
    ax[0].plot(t[vis], r.throughput_mbps[vis], color="#4C72B0", lw=2, label="throughput")
    ax[0].set_xlabel("time in pass (s)")
    ax[0].set_ylabel("throughput (Mbps)", color="#4C72B0")
    ax[0].set_title("A. Data rate tracks the geometry")
    axb = ax[0].twinx()
    axb.plot(t[vis], pss.elev_deg[vis], color="#C44E52", lw=1, ls="--", label="elevation")
    axb.set_ylabel("elevation (deg)", color="#C44E52")

    # B: throughput vs elevation (the steep monotonic relationship, CQI steps)
    order = np.argsort(pss.elev_deg[vis])
    ax[1].plot(pss.elev_deg[vis][order], r.throughput_mbps[vis][order],
               color="#55A868", lw=2)
    ax[1].set_xlabel("elevation (deg)")
    ax[1].set_ylabel("throughput (Mbps)")
    ax[1].set_title("B. Rate climbs in CQI steps with elevation")

    # C: data-volume concentration (Lorenz-style)
    rate_sorted = np.sort(r.throughput_mbps[vis])[::-1]
    cum_time = np.arange(1, rate_sorted.size + 1) / rate_sorted.size
    cum_vol = np.cumsum(rate_sorted) / rate_sorted.sum()
    ax[2].plot(cum_time * 100, cum_vol * 100, color="#8172B3", lw=2)
    ax[2].plot([0, 100], [0, 100], "k:", lw=1, label="even delivery")
    ax[2].axvline(c50 * 100, color="#C44E52", ls="--", lw=1)
    ax[2].axhline(50, color="#C44E52", ls="--", lw=1)
    ax[2].set_xlabel("busiest % of visible time")
    ax[2].set_ylabel("% of data delivered")
    ax[2].set_title(f"C. Half the data in the busiest {c50*100:.0f}% of time")
    ax[2].legend(loc="lower right", fontsize=8)

    fig.suptitle(
        f"Link adaptation over a Starlink pass - Aberdeen ({source})", y=1.02
    )
    fig.tight_layout()
    fig.savefig("link_adaptation.png", dpi=110, bbox_inches="tight")


if __name__ == "__main__":
    main()
