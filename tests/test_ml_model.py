"""Light ML check: CQI from geometry."""

from linkadapt.tle_fetch import load_starlink_set
from linkadapt.pass_geometry import find_passes, compute_pass
from linkadapt.link_budget import LinkParams
from linkadapt.ml_model import train_cqi_predictor, build_dataset


def _passes(max_sats=6):
    tles, _ = load_starlink_set(prefer_live=False)
    out = []
    for nm, l1, l2 in tles[:max_sats]:
        ps = find_passes(l1, l2, nm, search_hours=6.0, min_elevation_deg=10.0)
        if ps:
            me, start, end = ps[0]
            out.append(compute_pass(l1, l2, nm, start_offset_s=start,
                                    duration_s=end - start, step_s=1.0))
    return out


def test_dataset_shapes_line_up():
    X, y = build_dataset(_passes(), LinkParams(), min_elev_deg=10.0)
    assert X.shape[0] == y.shape[0]
    assert X.shape[1] == 2


def test_cqi_predictor_is_accurate():
    pred = train_cqi_predictor(_passes(), LinkParams(), min_elev_deg=10.0)
    # CQI is a deterministic function of geometry here, so R2 should be very high
    assert pred.r2 > 0.9
    assert pred.feature_names == ("elev_deg", "range_km")
