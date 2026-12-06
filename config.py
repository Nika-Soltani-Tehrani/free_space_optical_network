import numpy as np
from scipy.special import erf


L_KM = 3.0
L_M = 3000.0 # Tx-Rx Link distance (L)
WAVELENGTH_M = 1550e-9 # wavelength (lambda)
ETA = 0.5 # responsivity (eta)
THETA_HALF_RAD = 0.66e-3 # Tx divergence half angle (rad)
RECEIVER_RADIUS_M = 0.05 # Receiver radius (m)

NOISE_STD = 1e-7 # noise standard deviation (sigma_n)
ATTENUATION_DB_PER_KM = 0.2208 # attenuation coefficient (dB/km)

HD_FEC_LIMIT = 3.84e-3

# (sigma_s [m], Rytov variance)
OPERATING_POINTS = [
    (0.12, 1.0, "Low pointing error: $\\sigma_s=0.12$ m, $\\sigma_R^2=1$"),
    (0.25, 0.5, "Medium pointing error: $\\sigma_s=0.25$ m, $\\sigma_R^2=0.5$"),
    (0.35, 0.1, "High pointing error: $\\sigma_s=0.35$ m, $\\sigma_R^2=0.1$"),
]

POWER_DBM = np.arange(-5.0, 11.01, 0.5) # plot spans around -5 to 11 dBm.

# Monte Carlo controls. Increase MAX_BITS for smoother estimates at low BER.
MC_BATCH_SIZE = 200_000
MC_MAX_BITS = 2_000_000
MC_TARGET_ERRORS = 300
RANDOM_SEED = 2026

def calculate_geometry(): # parameters of equation 6
    wz = THETA_HALF_RAD * L_M

    v = np.sqrt(np.pi) * RECEIVER_RADIUS_M / (np.sqrt(2.0) * wz)

    A0 = erf(v) ** 2

    omega_zeq_sq = wz**2 * np.sqrt(np.pi) * erf(v) / (2.0 * v * np.exp(-v**2))
    omega_zeq = np.sqrt(omega_zeq_sq)

    return wz, v, A0, omega_zeq


def calculate_atmospheric_loss(): # equation 9
    total_attenuation_db = ATTENUATION_DB_PER_KM * L_KM
    hl = 10.0 ** (-total_attenuation_db / 10.0)
    return hl


H_L = calculate_atmospheric_loss()
WZ, V_GEOM, A0, OMEGA_Z_EQ = calculate_geometry()
