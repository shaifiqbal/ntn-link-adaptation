"""
5G NR link adaptation: the 3GPP CQI table and the SNR -> CQI mapping.

CQI table 1 from 3GPP TS 38.214 (Table 5.2.2.1-2): each CQI index names a
modulation order and target code rate, giving a spectral efficiency in
bits/s/Hz. A UE reports the highest CQI it can decode at <= 10% block error
rate, and the network picks the matching modulation-and-coding scheme.

The required-SNR thresholds are representative AWGN link-level values (10% BLER)
widely used to turn an SNR estimate into a CQI. They are indicative, not a
normative part of the standard - the table of modulations/rates/efficiencies is
the standardised part; the SNR each one needs depends on the receiver.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CqiEntry:
    cqi: int
    modulation: str
    code_rate_x1024: int
    efficiency: float        # bits/s/Hz (spectral efficiency)
    snr_threshold_db: float  # approx SNR needed at 10% BLER (AWGN, indicative)


# CQI table 1 (TS 38.214 Table 5.2.2.1-2). CQI 0 = out of range (no usable link).
CQI_TABLE: tuple[CqiEntry, ...] = (
    CqiEntry(1, "QPSK", 78, 0.1523, -6.7),
    CqiEntry(2, "QPSK", 120, 0.2344, -4.7),
    CqiEntry(3, "QPSK", 193, 0.3770, -2.3),
    CqiEntry(4, "QPSK", 308, 0.6016, 0.2),
    CqiEntry(5, "QPSK", 449, 0.8770, 2.4),
    CqiEntry(6, "QPSK", 602, 1.1758, 4.3),
    CqiEntry(7, "16QAM", 378, 1.4766, 5.9),
    CqiEntry(8, "16QAM", 490, 1.9141, 8.1),
    CqiEntry(9, "16QAM", 616, 2.4063, 10.3),
    CqiEntry(10, "64QAM", 466, 2.7305, 11.7),
    CqiEntry(11, "64QAM", 567, 3.3223, 14.1),
    CqiEntry(12, "64QAM", 666, 3.9023, 16.3),
    CqiEntry(13, "64QAM", 772, 4.5234, 18.7),
    CqiEntry(14, "64QAM", 873, 5.1152, 21.0),
    CqiEntry(15, "64QAM", 948, 5.5547, 22.7),
)

_THRESHOLDS = np.array([e.snr_threshold_db for e in CQI_TABLE])
_EFFICIENCIES = np.array([e.efficiency for e in CQI_TABLE])
_CQI_MIN_SNR = _THRESHOLDS[0]


def snr_to_cqi(snr_db) -> np.ndarray:
    """Map SNR (dB) to CQI index (0..15). 0 means below the weakest scheme."""
    snr_db = np.asarray(snr_db, dtype=float)
    # count how many thresholds each SNR meets -> that is the CQI index
    cqi = (snr_db[..., None] >= _THRESHOLDS).sum(axis=-1)
    return cqi.astype(int)


def cqi_to_efficiency(cqi) -> np.ndarray:
    """Spectral efficiency (bits/s/Hz) for a CQI index; 0 for CQI 0 (outage)."""
    cqi = np.asarray(cqi, dtype=int)
    eff = np.zeros(cqi.shape, dtype=float)
    nonzero = cqi > 0
    eff[nonzero] = _EFFICIENCIES[cqi[nonzero] - 1]
    return eff


def snr_to_efficiency(snr_db) -> np.ndarray:
    """Convenience: SNR (dB) straight to spectral efficiency (bits/s/Hz)."""
    return cqi_to_efficiency(snr_to_cqi(snr_db))


def entry_for_cqi(cqi: int) -> CqiEntry | None:
    """Return the CQI table row for a CQI index, or None for CQI 0."""
    if cqi <= 0:
        return None
    return CQI_TABLE[cqi - 1]
