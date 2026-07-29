"""
A light AI check, in the Week-7 spirit: can the sustainable CQI be predicted from
cheap on-device observables (elevation, range) instead of a full channel-quality
feedback loop?

It can, and almost trivially - sustainable CQI is a monotonic function of
geometry here, so a small Random Forest recovers it with very high accuracy. The
point is not a clever model; it is that the coarse link-adaptation operating point
is essentially a geometry lookup. The model validates that, it does not replace
the link budget.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .link_budget import LinkParams
from .throughput import throughput_for_pass


@dataclass
class CqiPredictor:
    model: object
    r2: float
    feature_names: tuple

    def predict(self, elev_deg, range_km):
        import numpy as np

        X = np.column_stack([np.asarray(elev_deg, float), np.asarray(range_km, float)])
        return self.model.predict(X)


def build_dataset(passes, params: LinkParams = None, min_elev_deg: float = 10.0):
    """Assemble (features, target CQI) from a list of Pass objects."""
    params = params or LinkParams()
    feats, targ = [], []
    for pss in passes:
        r = throughput_for_pass(pss, params, min_elev_deg=min_elev_deg)
        vis = pss.elev_deg > min_elev_deg
        feats.append(np.column_stack([pss.elev_deg[vis], pss.range_m[vis] / 1e3]))
        targ.append(r.cqi[vis])
    X = np.vstack(feats)
    y = np.concatenate(targ)
    return X, y


def train_cqi_predictor(passes, params: LinkParams = None, min_elev_deg: float = 10.0,
                        n_estimators: int = 80, seed: int = 0) -> CqiPredictor:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import r2_score

    X, y = build_dataset(passes, params, min_elev_deg)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed)
    model = RandomForestRegressor(n_estimators=n_estimators, random_state=seed)
    model.fit(Xtr, ytr)
    r2 = float(r2_score(yte, model.predict(Xte)))
    return CqiPredictor(model=model, r2=r2, feature_names=("elev_deg", "range_km"))
