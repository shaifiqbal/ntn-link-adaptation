"""
Downlink budget for a direct-to-handset NTN link: turn per-sample geometry into
an SNR the link-adaptation logic can act on.

Chain (all in dB):

    C/N0 (dB-Hz) = EIRP + G/T - FSPL - L_excess + 228.6
    SNR  (dB)    = C/N0 - 10*log10(bandwidth_Hz)

where 228.6 dB-Hz = -10*log10(k), k = Boltzmann's constant. FSPL grows with
slant range; a small elevation-dependent excess loss (atmosphere + scan) is
added, scaled by 1/sin(elevation) so it bites near the horizon.

Every parameter here is an INDICATIVE published-style estimate for an S-band
direct-to-cell system, not operator data. They set the SNR *range* across a pass;
the point of the study is the shape of throughput vs geometry, not an exact link
budget for any real network.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .nr_tolerances import SPEED_OF_LIGHT_M_S, DEFAULT_CARRIER_HZ

BOLTZMANN_TERM_DB = 228.6  # -10*log10(k), dB(W/K/Hz)


@dataclass
class LinkParams:
    eirp_dbw: float = 34.0          # per-beam satellite EIRP toward the UE
    g_over_t_dbk: float = -24.0     # handset figure of merit (indicative)
    bandwidth_hz: float = 5.0e6     # NTN channel bandwidth
    carrier_hz: float = DEFAULT_CARRIER_HZ
    zenith_excess_db: float = 0.5   # atmospheric/scan loss at zenith
    implementation_loss_db: float = 2.0  # receiver margin/impl. loss


def fspl_db(range_m, carrier_hz: float = DEFAULT_CARRIER_HZ):
    lam = SPEED_OF_LIGHT_M_S / carrier_hz
    return 20.0 * np.log10(4.0 * np.pi * np.maximum(np.asarray(range_m, float), 1.0) / lam)


def excess_loss_db(elev_deg, zenith_excess_db: float = 0.5):
    """Elevation-dependent excess loss, ~1/sin(elev), floored above the horizon."""
    e = np.clip(np.asarray(elev_deg, float), 1.0, 90.0)
    return zenith_excess_db / np.sin(np.radians(e))


def cn0_dbhz(range_m, elev_deg, params: LinkParams = None):
    """Carrier-to-noise-density C/N0 (dB-Hz) per sample."""
    params = params or LinkParams()
    fspl = fspl_db(range_m, params.carrier_hz)
    lex = excess_loss_db(elev_deg, params.zenith_excess_db)
    return (params.eirp_dbw + params.g_over_t_dbk - fspl - lex
            - params.implementation_loss_db + BOLTZMANN_TERM_DB)


def snr_db(range_m, elev_deg, params: LinkParams = None):
    """Post-detection SNR (dB) over the channel bandwidth per sample."""
    params = params or LinkParams()
    cn0 = cn0_dbhz(range_m, elev_deg, params)
    return cn0 - 10.0 * np.log10(params.bandwidth_hz)


def snr_for_pass(pss, params: LinkParams = None) -> np.ndarray:
    """SNR (dB) across a Pass, with samples below the horizon set to -inf."""
    params = params or LinkParams()
    snr = snr_db(pss.range_m, pss.elev_deg, params)
    snr = np.where(pss.elev_deg > 0.0, snr, -np.inf)
    return snr
