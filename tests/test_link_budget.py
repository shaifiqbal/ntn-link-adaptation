"""Link budget: geometry -> SNR."""

import numpy as np

from linkadapt.link_budget import (
    LinkParams,
    fspl_db,
    excess_loss_db,
    snr_db,
)


def test_fspl_increases_with_range():
    assert fspl_db(2000e3) > fspl_db(500e3)


def test_snr_decreases_with_range():
    p = LinkParams()
    near = snr_db(500e3, 90.0, p)
    far = snr_db(2000e3, 90.0, p)
    assert near > far


def test_excess_loss_grows_toward_horizon():
    low = excess_loss_db(10.0)
    high = excess_loss_db(90.0)
    assert low > high


def test_snr_is_finite_and_reasonable():
    p = LinkParams()
    s = snr_db(700e3, 45.0, p)
    assert np.isfinite(s)
    assert -30.0 < s < 40.0
