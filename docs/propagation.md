# Propagation: 3GPP TR 38.901 UMa (v0.3.1)

Status: **v0.3.1 / v0.3.2** — UMa LOS/NLOS equations and LOS probability, with independent reference tests.
Not yet done in v0.3: sampled LOS/NLOS mode (v0.3.3), validity warnings/strict mode (v0.3.4), full propagation docs (v0.3.5).

## Selecting the model
```json
{"propagation": {"model": "uma_3gpp", "uma_los_equation": "tr38901_two_slope"}}
```
| `uma_los_equation` | Behaviour |
|---|---|
| `legacy_single_slope` (**default**) | v0.2 behaviour, bit-identical (test-pinned). LOS uses PL1 at every distance. |
| `tr38901_two_slope` | TR 38.901 Table 7.4.1-1 with the breakpoint. Requires `1 < ut_height_m <= 13`; other values are rejected at config time. |

Default output is unchanged. `config_hash()` omits the new fields while they are at their defaults, so v0.2 experiment
hashes are unchanged; selecting the new option changes the hash.

## Model: 3GPP TR 38.901 UMa (outdoor UT)
Source: 3GPP TR 38.901 "Study on channel model for frequencies from 0.5 to 100 GHz", Table 7.4.1-1 (path loss),
Table 7.4.2-1 (LOS probability). Implementation: `rtr_sim/uma.py`. Units: m, MHz at the API (GHz/Hz internally), dB.

```
d3D   = sqrt(d2D^2 + (hBS - hUT)^2)
d'BP  = 4 h'BS h'UT fc[Hz] / c ;  h'BS = hBS - hE ; h'UT = hUT - hE ; hE = 1 m ; c = 3.0e8 m/s
PL1   = 28.0 + 22 log10(d3D) + 20 log10(fc[GHz])                                      10 m <= d2D <= d'BP
PL2   = 28.0 + 40 log10(d3D) + 20 log10(fc) - 9 log10(d'BP^2 + (hBS - hUT)^2)          d'BP <= d2D <= 5 km
PL'NLOS = 13.54 + 39.08 log10(d3D) + 20 log10(fc) - 0.6 (hUT - 1.5)
PL_NLOS = max(PL_LOS, PL'NLOS)                                                         10 m <= d2D <= 5 km
P_LOS   = 1 (d2D <= 18 m) ; [18/d2D + exp(-d2D/63)(1 - 18/d2D)] (1 + C'(hUT)(5/4)(d2D/100)^3 exp(-d2D/150))  (d2D > 18 m)
C'(hUT) = 0 (hUT <= 13 m) ; ((hUT - 13)/10)^1.5 (13 < hUT <= 23 m)
```
`expected` mode (the only mode currently): `PL = P_LOS * PL_LOS + (1 - P_LOS) * PL_NLOS` — a dB-domain mixture,
**a simplification, not a TR procedure** (the TR draws a LOS/NLOS state per link).

### Validity (TR 38.901) and what the code enforces
| Quantity | TR range | Code (v0.3.1) |
|---|---|---|
| fc | 0.5–100 GHz | not checked (v0.3.4) |
| hBS | 25 m | not checked (v0.3.4); must exceed hE |
| hUT | 1.5–22.5 m | path loss: 1 m < hUT <= 13 m else `NotImplementedError`/config error; P_LOS: 0 < hUT <= 23 m |
| d2D | 10 m–5 km | < 10 m clamped to 10 m (documented, not in TR); > 5 km computed but out of range, not flagged (v0.3.4) |
Invalid distances (negative, NaN, inf) raise `ValueError`.

### Assumptions and limitations
* hE = 1 m always. The TR makes hE random for UMa when hUT > 13 m (hE = 1 m with probability 1/(1+C(d2D,hUT)), else
  uniform{12, 15, ..., hUT-1.5}); that branch is **not implemented**.
* Shadow fading: the TR specifies sigma = 4 dB (LOS) and 6 dB (NLOS). The simulator still applies one sigma (default 6 dB);
  per-link sigma is planned for the sampled mode only.
* TR 38.901 is NR-oriented (0.5–100 GHz). The simulator applies it to LTE bands (780–2650 MHz) and a 2G layer; TR 36.873
  is the LTE-specific 3D model and may be preferable. Neither is calibrated to a real network.
* No O2I penetration, spatial consistency, blockage, or fast fading from the TR. Okumura-Hata/COST231 and free-space
  models are unchanged and used outside their validity ranges by default configs (no warning yet).

### Measured impact vs the legacy default (hUT = 1.5 m, hBS = 25 m)
| fc | max abs difference, expected mode, 10 m–5 km |
|---|---|
| 780.5 MHz | 0.48 dB (at ~235 m) |
| 947 MHz | 0.36 dB |
| 1850 MHz | 0.17 dB |
| 2140 MHz | 0.15 dB |
| 2650 MHz | 0.12 dB |

Expected mode barely changes because P_LOS is small beyond the breakpoint. A **LOS-only** link differs far more
(TR minus legacy): 1850 MHz: 4.1 dB @500 m, 9.5 dB @1 km, 14.9 dB @2 km; 780.5 MHz: 10.7 / 16.1 / 21.6 dB. This is why
the legacy equation must not be reused for the sampled LOS mode planned in v0.3.3.

## Evidence levels (what is and is not established)
| Level | Evidence | Status |
|---|---|---|
| Mathematical correctness | Equations cross-checked against published transcriptions: TR 38.901 Table 7.4.1-1 (arXiv 2601.04202; iTecSpec), UMa LOS probability (IEEE TAP table; ns-3 `ThreeGppUmaChannelConditionModel`), breakpoint/hE convention (3GPP RAN4 draft). A third-party thesis example gives d'BP = 368 m @2.3 GHz and PL2 = 103.565 dB @ d3D = 729.95 m. | Cross-checked against secondary sources. **The official 3GPP PDF text (and the table notes, e.g. "note 7") was not read directly — verify §7.4.1/§7.4.2 of the PDF before citing this as spec-compliant.** |
| Implementation correctness | `tests/reference/uma_38901_reference.json`: 140 path-loss cases and 35 LOS-probability cases from a separate 60-digit decimal transcription (`make_uma_reference.py`, no `rtr_sim` import), compared as stored literals; analytic invariants (continuity at d'BP, exact 22/40 dB/decade, 20 log10 fc, scaling); boundary/stability/rejection tests. 15 deliberate single-line mutations of the equations were each caught by at least one test. | Established for the implemented equations. |
| Statistical plausibility | Not assessed here. | — |
| Real-world calibration | None. | Not established. |
| Operational effectiveness | None. | Not established. |

## Reproducibility
This change adds no randomness and no RNG streams. Default output is bit-identical to v0.2:
`tests/test_default_behaviour.py` compares `pathloss_db` against a verbatim v0.2 copy (`tests/legacy_reference.py`),
pins v0.2 config hashes, and (when the numpy/pandas versions match) pins a dataset hash recorded from the unmodified baseline
(`scripts/record_golden.py`). Experiments saved by v0.2 code reproduce identical config and dataset hashes.
