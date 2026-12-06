"""LTE/GSM band plan used by the simulator (illustrative operator spectrum, not a real licence map)."""
from __future__ import annotations

import numpy as np

# band -> (EARFCN, downlink centre MHz, bandwidth MHz, reselection priority bias dB)
LTE_BANDS = {
    "B28": (9435, 780.5, 10.0, 0.0),    # sub-GHz coverage layer
    "B3": (1650, 1850.0, 20.0, 6.0),    # 1800 MHz main layer
    "B1": (300, 2140.0, 15.0, 6.0),     # 2100 MHz
    "B7": (3050, 2650.0, 20.0, 8.0),    # 2600 MHz capacity layer
}
BAND_OF_EARFCN = {v[0]: k for k, v in LTE_BANDS.items()}
PTX_DBM = 43.0   # macro transmit power per carrier


def lte_re_power_dbm(bw_mhz: float) -> float:
    """Transmit power per resource element (15 kHz) for a carrier of given bandwidth."""
    n_re = 12 * int(bw_mhz * 5)          # 5 resource blocks per MHz
    return PTX_DBM - 10 * np.log10(n_re)


def gsm_freq_mhz(arfcn: int) -> float:
    return 935.0 + 0.2 * arfcn
