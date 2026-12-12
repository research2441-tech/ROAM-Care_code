"""Radio models for ROAM-Care: link margins, packet error, energy and switching costs of BLE, Thread (IEEE 802.15.4),
LoRaWAN and NB-IoT on a wearable. Currents follow the nRF52840 (BLE, Thread), SX1262 (LoRa) and nRF9160 (NB-IoT)
product specifications; protocol timing follows the Bluetooth Core 5.3, IEEE 802.15.4/Thread 1.3, LoRaWAN 1.0.4
(RP002-1.0.4, EU868) and 3GPP Rel-13/14 NB-IoT specifications. All energies are in joules, times in seconds.
"""
import math
import numpy as np

RADIOS = ['BLE', 'Thread', 'LoRaWAN', 'NB-IoT']
R_BLE, R_THR, R_LORA, R_NB = 0, 1, 2, 3
PAYLOAD = 40                                  # bytes per vital-sign report (routine or alarm)

# ------------------------------------------------------------------------------------------------ BLE (1M PHY)
V_NRF = 3.0
BLE_SENS = -95.0                              # dBm, 1M PHY at 30.8% PER (nRF52840 PS)
BLE_TX = 0.0                                  # dBm
I_BLE_RX, I_BLE_TX, I_BLE_ON, I_SLEEP = 4.6e-3, 4.8e-3, 1.5e-3, 2.6e-6
E_BLE_EVENT = V_NRF * (I_BLE_ON * 0.40e-3 + I_BLE_RX * 0.30e-3 + I_BLE_TX * 0.08e-3)   # empty connection event
E_BLE_BYTE = V_NRF * I_BLE_TX * 8e-6           # per payload byte at 1 Mb/s
E_BLE_CONNECT = 0.6e-3                         # advertising + connection set-up (several events)
T_BLE_CONNECT = 0.4


def ble_supervision(ci):
    """Supervision timeout used by the central: six intervals, at least 0.5 s (Core 5.3 Vol 6 Part B 4.5.2)."""
    return max(6 * ci, 0.5)

# ------------------------------------------------------------------------------------------------ Thread SED
THR_SENS = -100.0
THR_TX = 0.0
I_154_RX, I_154_TX = 4.6e-3, 4.8e-3
E_THR_POLL = V_NRF * (I_BLE_ON * 0.5e-3 + I_154_TX * 0.35e-3 + I_154_RX * 2.0e-3)       # data request + ack window
E_THR_PKT = V_NRF * (I_154_RX * 1.2e-3 + I_154_TX * (PAYLOAD + 23) * 32e-6 + I_154_RX * 0.6e-3)  # CSMA + frame + ack
THR_POLL = 2.0                                 # s, sleepy end device poll period
E_THR_ATTACH = V_NRF * I_154_RX * 2.0          # MLE parent request / child id exchange (~2 s of listening)
T_THR_ATTACH = 2.5
T_THR_DETECT = 4 * THR_POLL                    # four unanswered polls

# ------------------------------------------------------------------------------------------------ LoRaWAN EU868, SX1262
V_LORA = 3.3
I_LORA_TX, I_LORA_RX, I_LORA_SLEEP = 25e-3, 4.6e-3, 1.2e-6
LORA_SENS = {7: -123.0, 8: -126.0, 9: -129.0, 10: -132.0, 11: -134.5, 12: -137.0}      # BW 125 kHz (SX1262 DS)
LORA_MARGIN_ADR = 5.0                          # dB installation margin used by network-side ADR
DC_FRACTION, DC_BUCKET = 0.01, 36.0            # 1% duty cycle, token bucket of 36 s airtime
T_LORA_JOIN = 6.0                              # OTAA join request, RX1 (5 s) accept
LORA_LINKCHECK = 6                             # LinkCheckReq every 6th uplink (loss detection)


def lora_toa(sf, nbytes=PAYLOAD + 13, bw=125e3, cr=1, preamble=8):
    """LoRa time on air (Semtech AN1200.13)."""
    ts = (2 ** sf) / bw
    de = 1 if (sf >= 11 and bw == 125e3) else 0
    n = 8 + max(math.ceil((8 * nbytes - 4 * sf + 28 + 16) / (4 * (sf - 2 * de))) * (cr + 4), 0)
    return (preamble + 4.25) * ts + n * ts


def lora_sf(rssi):
    """Spreading factor an ADR network would assign for an uplink RSSI (smallest SF with LORA_MARGIN_ADR)."""
    for sf in range(7, 13):
        if rssi - LORA_SENS[sf] >= LORA_MARGIN_ADR:
            return sf
    return 12


def lora_packet_energy(sf):
    toa = lora_toa(sf)
    rx = 2 * 6 * (2 ** sf) / 125e3                # two receive windows, ~6 symbols each
    return V_LORA * (I_LORA_TX * toa + I_LORA_RX * rx), toa


E_LORA_JOIN = V_LORA * (I_LORA_TX * lora_toa(10, 23) + I_LORA_RX * 0.2)

# ------------------------------------------------------------------------------------------------ NB-IoT, nRF9160 class
V_NB = 3.6
I_NB_TX, I_NB_RX, I_NB_CDRX, I_NB_EDRX, I_NB_PSM = 200e-3, 46e-3, 1.6e-3, 18e-6, 2.7e-6
NB_SENS = -130.0                               # RSRP at which even CE level 2 fails (MCL ~ 164 dB)
NB_CE = [(-105.0, 1), (-115.0, 8), (-130.0, 32)]   # (RSRP threshold, uplink repetitions) for CE0/CE1/CE2
E_NB_RRC = V_NB * (I_NB_RX * 0.25 + I_NB_TX * 0.03)   # random access + RRC resume
T_NB_ATTACH = 4.0                              # attach from detached state (PSM exit + registration)
E_NB_ATTACH = V_NB * (I_NB_RX * 3.0 + I_NB_TX * 0.1)
T_NB_RLF = 2.0                                 # radio link failure declared (T310 + N310)
NB_BATCH = 50.0                                # s, batching window of the RAI/eDRX setting


def nb_repetitions(rsrp):
    for thr, rep in NB_CE:
        if rsrp >= thr:
            return rep
    return 32


def nb_packet_energy(rsrp):
    rep = nb_repetitions(rsrp)
    t_tx = rep * (PAYLOAD + 20) * 8 / 30e3      # ~30 kb/s single-tone uplink per repetition (Rel-13 Cat-NB1)
    return V_NB * I_NB_TX * t_tx


# ------------------------------------------------------------------------------------------------ action set
# (radio, setting name, base power W, extra latency s, detection delay s)
ARMS = [
    (R_BLE, 'BLE CI 30 ms', E_BLE_EVENT / 0.030 + V_NRF * I_SLEEP, 0.03, ble_supervision(0.030)),
    (R_BLE, 'BLE CI 100 ms', E_BLE_EVENT / 0.100 + V_NRF * I_SLEEP, 0.10, ble_supervision(0.100)),
    (R_BLE, 'BLE CI 400 ms', E_BLE_EVENT / 0.400 + V_NRF * I_SLEEP, 0.40, ble_supervision(0.400)),
    (R_THR, 'Thread SED 2 s', E_THR_POLL / THR_POLL + V_NRF * I_SLEEP, THR_POLL / 2, T_THR_DETECT),
    (R_LORA, 'LoRaWAN ADR', V_LORA * I_LORA_SLEEP, 0.0, None),
    (R_NB, 'NB-IoT C-DRX', V_NB * I_NB_CDRX, 0.0, T_NB_RLF),
    (R_NB, 'NB-IoT RAI+eDRX', V_NB * I_NB_EDRX, NB_BATCH, T_NB_RLF),
]
N_ARMS = len(ARMS)
ARM_RADIO = np.array([a[0] for a in ARMS])
SENS = np.array([BLE_SENS, THR_SENS, LORA_SENS[12], NB_SENS])
# Re-activation of a radio that keeps its session while another radio carries traffic: BLE reconnects to a known
# central, a Thread sleepy child sends an MLE Child Update, LoRaWAN keeps its session keys (no re-join), NB-IoT stays
# registered in PSM and resumes the RRC connection. First-time attach costs (T_*_ATTACH, E_*_ATTACH) are not incurred.
T_THR_RESUME, E_THR_RESUME = 1.0, V_NRF * I_154_RX * 0.5
T_NB_RESUME = 1.5
ATTACH_T = np.array([T_BLE_CONNECT, T_THR_RESUME, 1.0, T_NB_RESUME])
ATTACH_E = np.array([E_BLE_CONNECT, E_THR_RESUME, 0.0, E_NB_RRC])
# probing: BLE scan window 10 ms, Thread MLE advertisement 5 ms, NB-IoT idle-mode cell measurement, LoRa LinkCheck
PROBE_E = np.array([V_NRF * I_BLE_RX * 0.010, V_NRF * I_154_RX * 0.005, V_NB * I_NB_RX * 0.004, 0.0])
PROBE_PERIOD = np.array([10, 10, 10, 60])


def per(margin, slope=1.5):
    """Packet error probability as a logistic function of the link margin in dB (50% at the sensitivity)."""
    return 1.0 / (1.0 + np.exp(slope * margin))


def packet_energy(radio, quality):
    """Energy of one 40-byte report on a radio, given its link quality (RSSI or RSRP in dBm)."""
    if radio == R_BLE:
        return E_BLE_BYTE * (PAYLOAD + 14) + E_BLE_EVENT
    if radio == R_THR:
        return E_THR_PKT
    if radio == R_LORA:
        return lora_packet_energy(lora_sf(quality))[0]
    return nb_packet_energy(quality)
