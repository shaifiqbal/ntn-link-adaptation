"""CQI table and SNR -> CQI mapping."""

import numpy as np

from linkadapt.mcs_tables import (
    CQI_TABLE,
    snr_to_cqi,
    cqi_to_efficiency,
    snr_to_efficiency,
    entry_for_cqi,
)


def test_table_has_15_entries_increasing_efficiency():
    assert len(CQI_TABLE) == 15
    effs = [e.efficiency for e in CQI_TABLE]
    assert effs == sorted(effs)
    thr = [e.snr_threshold_db for e in CQI_TABLE]
    assert thr == sorted(thr)


def test_snr_below_weakest_is_cqi_zero():
    assert int(snr_to_cqi(-20.0)) == 0


def test_snr_above_strongest_is_cqi_15():
    assert int(snr_to_cqi(40.0)) == 15


def test_snr_to_cqi_is_monotonic():
    snrs = np.linspace(-15, 30, 200)
    cqi = snr_to_cqi(snrs)
    assert np.all(np.diff(cqi) >= 0)


def test_cqi_zero_has_zero_efficiency():
    assert cqi_to_efficiency(np.array([0]))[0] == 0.0
    assert entry_for_cqi(0) is None


def test_snr_to_efficiency_matches_table_at_threshold():
    # exactly at CQI 10 threshold -> at least CQI 10 efficiency
    e10 = CQI_TABLE[9]
    eff = snr_to_efficiency(e10.snr_threshold_db)
    assert eff >= e10.efficiency - 1e-9
