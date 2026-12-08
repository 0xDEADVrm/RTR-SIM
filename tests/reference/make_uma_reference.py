"""Generates tests/reference/uma_38901_reference.json.

INDEPENDENCE: written directly from TR 38.901 Table 7.4.1-1 / 7.4.2-1 using stdlib `decimal` (60 digits), with no
import from rtr_sim. The JSON it writes is committed; tests compare the implementation against those stored
literals, never against a re-computation. Re-run only if the spec equations (not the implementation) change:
    python tests/reference/make_uma_reference.py > tests/reference/uma_38901_reference.json
"""
import json
from decimal import Decimal as D, getcontext

getcontext().prec = 60
C = D("3.0e8")


def lg(x):
    return D(x).log10()


def bp(f_mhz, hbs, hut):
    return 4 * (D(hbs) - 1) * (D(hut) - 1) * (D(f_mhz) * D("1e6")) / C


def los(d2d, f_mhz, hbs, hut):
    d2d, hbs, hut = D(d2d), D(hbs), D(hut)
    d3 = (d2d ** 2 + (hbs - hut) ** 2).sqrt()
    fc = D(f_mhz) / 1000
    b = bp(f_mhz, hbs, hut)
    if d2d <= b:
        return D("28.0") + 22 * lg(d3) + 20 * lg(fc)
    return D("28.0") + 40 * lg(d3) + 20 * lg(fc) - 9 * lg(b ** 2 + (hbs - hut) ** 2)


def nlos(d2d, f_mhz, hbs, hut):
    d2d, hbs, hut = D(d2d), D(hbs), D(hut)
    d3 = (d2d ** 2 + (hbs - hut) ** 2).sqrt()
    fc = D(f_mhz) / 1000
    prime = D("13.54") + D("39.08") * lg(d3) + 20 * lg(fc) - D("0.6") * (hut - D("1.5"))
    return max(los(d2d, f_mhz, hbs, hut), prime)


def plos(d2d, hut):
    d2d, hut = D(d2d), D(hut)
    if d2d <= 18:
        return D(1)
    base = D(18) / d2d + (-d2d / 63).exp() * (1 - D(18) / d2d)
    cp = D(0) if hut <= 13 else (((hut - 13) / 10).ln() * D("1.5")).exp()
    return base * (1 + cp * D("1.25") * (d2d / 100) ** 3 * (-d2d / 150).exp())


cases = []
for f in ("780.5", "1850", "2140", "2650", "3500"):
    for hut in ("1.5", "10"):
        for d in ("10", "18", "50", "100", "125", "150", "296", "300", "342", "424", "500", "1000", "2000", "5000"):
            L, N, P = los(d, f, 25, hut), nlos(d, f, 25, hut), plos(d, hut)
            cases.append({"f_mhz": float(f), "h_bs": 25.0, "h_ut": float(hut), "d2d_m": float(d),
                          "bp_m": round(float(bp(f, 25, hut)), 9), "los_db": round(float(L), 9),
                          "nlos_db": round(float(N), 9), "p_los": round(float(P), 12),
                          "expected_db": round(float(P * L + (1 - P) * N), 9)})
plos_only = [{"h_ut": float(h), "d2d_m": float(d), "p_los": round(float(plos(d, h)), 12)}
             for h in ("1.5", "13", "15", "20", "23") for d in ("18", "19", "50", "100", "200", "500", "1000")]
print(json.dumps({
    "source": "3GPP TR 38.901 Table 7.4.1-1 (UMa LOS/NLOS) and Table 7.4.2-1 (UMa LOS probability); "
              "hE = 1 m, c = 3.0e8 m/s; 60-digit decimal arithmetic",
    "units": {"distance": "m", "frequency": "MHz", "path_loss": "dB"},
    "cases": cases, "plos_only": plos_only}, indent=1))
