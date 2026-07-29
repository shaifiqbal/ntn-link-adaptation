"""
ntn-link-adaptation
====================

Week 9 of the NTN portfolio. Earlier weeks answered "is there a satellite and can
we keep it synchronised?". None answered "how much data can you actually push?".

This package closes the margin -> bits/second loop. Over a real LEO pass it turns
geometry into an SNR curve (link budget), maps SNR to a 5G NR modulation-and-coding
scheme via the standard 3GPP CQI table, and computes achievable throughput second
by second. The honest question: how much of the *visible* window actually delivers
usable throughput?

  link_budget.py  - geometry -> C/N0 -> SNR per sample (indicative NTN params).
  mcs_tables.py   - 3GPP CQI table: SNR -> CQI -> modulation, code rate, efficiency.
  throughput.py   - SNR -> spectral efficiency -> throughput; window/volume metrics.
  ml_model.py     - light check: predict CQI from cheap observables (elevation).
"""
