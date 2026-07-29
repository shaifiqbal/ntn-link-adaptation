"""
5G NR / NTN tolerance constants and the geometry-to-impairment conversions.

All figures here are the yardsticks used throughout the series:

  * Cyclic prefix (normal CP, 15 kHz SCS) = 4.69 us. This is the author's chosen
    timing benchmark for "how much residual timing error the receiver tolerates
    before inter-symbol interference bites". It is NOT a formally specified 3GPP
    residual-TA limit - it is a physically motivated budget.

  * Residual frequency tolerance = +/- 0.1 ppm of the carrier. This one IS from
    3GPP TS 38.101-5 (the NTN-specific UE RF requirements), defined against the
    ideally pre-compensated reference frequency - i.e. a residual-Doppler limit.
"""

from __future__ import annotations

SPEED_OF_LIGHT_M_S: float = 299_792_458.0

# Normal cyclic prefix at 15 kHz sub-carrier spacing (author's timing yardstick).
CYCLIC_PREFIX_US: float = 4.69

# Residual frequency tolerance from TS 38.101-5, in parts per million.
FREQ_TOL_PPM: float = 0.1

# Default S-band direct-to-handset carrier used across the series.
DEFAULT_CARRIER_HZ: float = 2.0e9


def cyclic_prefix_us(scs_khz: float = 15.0) -> float:
    """Return the normal-CP timing budget in microseconds for a given SCS.

    Normal CP scales inversely with sub-carrier spacing, so 30 kHz halves it,
    60 kHz quarters it, and so on relative to the 15 kHz reference.
    """
    if scs_khz <= 0:
        raise ValueError("scs_khz must be positive")
    return CYCLIC_PREFIX_US * (15.0 / scs_khz)


def freq_tolerance_hz(carrier_hz: float = DEFAULT_CARRIER_HZ) -> float:
    """Absolute residual-frequency tolerance in Hz for a given carrier."""
    if carrier_hz <= 0:
        raise ValueError("carrier_hz must be positive")
    return FREQ_TOL_PPM * 1e-6 * carrier_hz


def round_trip_ta_us(range_m: float) -> float:
    """Full round-trip timing advance (microseconds) for a slant range in metres.

    Matches the Week 5/6 convention: TA is the two-way common delay the UE
    pre-compensates, i.e. 2 * range / c.
    """
    return 2.0 * range_m / SPEED_OF_LIGHT_M_S * 1e6


def doppler_hz(range_rate_m_s: float, carrier_hz: float = DEFAULT_CARRIER_HZ) -> float:
    """Carrier Doppler shift (Hz) from radial range-rate.

    Positive range-rate (opening) gives a negative shift, as expected.
    """
    return -(range_rate_m_s / SPEED_OF_LIGHT_M_S) * carrier_hz
