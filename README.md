# ntn-link-adaptation

**Week 9 of a 12-week NTN engineering portfolio.** Every earlier week answered
"is there a satellite, and can we keep it synchronised?" — none answered **"how much
data can you actually push?"** This closes the loop from link margin all the way to
bits per second.

Over a real LEO pass it turns geometry into an SNR curve (link budget), maps SNR to a
5G NR modulation-and-coding scheme via the standard 3GPP CQI table, and computes
achievable throughput second by second. The honest question: how much of the *visible*
window actually carries useful data?

Short answer: **visibility is not capacity.** The satellite is in view for the whole
pass, but throughput follows geometry so steeply that most of a pass's data arrives in
a short high-elevation window. Coverage time is dominated by low-rate geometry.

![Link adaptation over a Starlink pass](link_adaptation.png)

---

## The chain

1. **Geometry** (reused from Weeks 7–8): propagate the satellite over Aberdeen, get
   slant range and elevation per sample.
2. **Link budget** → C/N0 → SNR: `C/N0 = EIRP + G/T − FSPL − L_excess + 228.6`, then
   `SNR = C/N0 − 10·log10(bandwidth)`. Free-space path loss grows with range; a small
   elevation-dependent excess loss (~1/sin elevation) bites near the horizon.
3. **Link adaptation**: SNR → CQI via the 3GPP CQI table (TS 38.214), which names a
   modulation and code rate and hence a spectral efficiency (bits/s/Hz).
4. **Throughput** = spectral efficiency × bandwidth, per second, and the data-volume
   metrics.

## What the run shows

Highest live pass over the Aberdeen ground station (57.1497°N, 2.0943°W, 65 m),
40 live Starlink TLEs from Celestrak, 0.5 s grid, indicative S-band direct-to-handset
parameters (EIRP 34 dBW, G/T −24 dB/K, 5 MHz, 2.0 GHz).

| quantity | value |
|---|---|
| pass | STARLINK-1008 (live), 40.0° max elevation, 330 s in view |
| SNR range | 5.9 … 14.9 dB |
| peak CQI / rate | CQI 11 / 16.6 Mbps |
| mean rate (visible) | 12.1 Mbps |
| data volume / pass | 500 MB |

The headline numbers:

- **Half the data arrives in the busiest 40% of the visible time**; 80% in the busiest
  71%.
- **Peak rate is ~2.2× the near-horizon rate** — the same satellite delivers wildly
  different throughput depending on where it is in the sky.
- CQI predicted from **(elevation, range) alone gives R² ≈ 0.999**: the coarse operating
  point is essentially a geometry lookup, not something that needs a channel-feedback
  loop. (In this noiseless link model CQI is a deterministic function of geometry, so a
  high R² is expected — the point is that geometry *suffices*; a real fading channel
  would still need feedback for the fine choice.)

So "coverage" and "capacity" are not the same thing. A satellite in view for over five
minutes delivers half its usable data in the busiest ~2 minutes — a real consideration
for scheduling and for how you quote NTN "coverage".

## Repo layout

```
linkadapt/
  nr_tolerances.py    constants + geometry→impairment helpers   (reused, Wk5–8)
  pass_geometry.py    SGP4 pass propagation via Skyfield         (reused, Wk7–8)
  tle_fetch.py        live Celestrak fetch + offline fallback    (reused, Wk8)
  link_budget.py      geometry → C/N0 → SNR (indicative NTN params)
  mcs_tables.py       3GPP CQI table: SNR → CQI → efficiency
  throughput.py       SNR → throughput; window + volume-concentration metrics
  ml_model.py         light check: predict CQI from (elevation, range)
tests/                17 tests (mcs tables, link budget, throughput, ml)
main.py               runs the study on a real pass + saves the plot
```

## Run it

```bash
python -m venv venv
venv\Scripts\activate            # Windows  (source venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
python -m pytest                 # 17 passing
python main.py                   # prints the tables above, writes link_adaptation.png
```

`main.py` fetches the live Starlink constellation from Celestrak when a network is
available (a browser User-Agent is set, since Celestrak returns 403 without one) and
falls back to the bundled sample constellation offline.

## Honest caveats

- **Every link-budget parameter is an indicative published-style estimate**, not
  operator data. They set the SNR *range*; the result is about the *shape* of
  throughput vs geometry, not an exact rate for any real network.
- The SNR→CQI thresholds are representative AWGN link-level values (10% BLER). The
  modulations, code rates and efficiencies are the standardised part; the SNR each one
  needs depends on the receiver.
- Throughput is single-layer and ignores control overhead, HARQ and scheduler effects —
  it tracks how rate follows geometry, not an exact MAC-layer figure.
- The link model is noiseless, so CQI is a deterministic function of geometry; the ML
  leg confirms a geometry lookup suffices for the coarse operating point rather than
  demonstrating a hard learning problem.

## The 12-week portfolio

1. [ntn-link-budget](https://github.com/shaifiqbal/ntn-link-budget) — satellite link budget calculator
2. [ntn-pass-predictor](https://github.com/shaifiqbal/ntn-pass-predictor) — live Starlink pass prediction
3. [ntn-multi-sat-scheduler](https://github.com/shaifiqbal/ntn-multi-sat-scheduler) — multi-satellite visibility & hand-off
4. [ntn-sat-predictor-ml](https://github.com/shaifiqbal/ntn-sat-predictor-ml) — ML for visibility duration (honest negative result)
5. [ntn-5g-timing-doppler](https://github.com/shaifiqbal/ntn-5g-timing-doppler) — 5G NR timing advance & Doppler pre-comp
6. [ntn-5g-ntn-precomp](https://github.com/shaifiqbal/ntn-5g-ntn-precomp) — Release-17 GNSS-assisted pre-compensation
7. [ntn-adaptive-precomp](https://github.com/shaifiqbal/ntn-adaptive-precomp) — adaptive vs fixed refresh scheduling
8. [ntn-precomp-aware-handover](https://github.com/shaifiqbal/ntn-precomp-aware-handover) — cost-aware vs strongest-signal handover
9. **ntn-link-adaptation** — SNR → CQI → throughput over a pass *(this repo)*

## License

MIT — see [LICENSE](LICENSE).