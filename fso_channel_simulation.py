import warnings
import numpy as np
import matplotlib.pyplot as plt

from scipy.integrate import quad, IntegrationWarning
from scipy.special import log_ndtr
from scipy.special import erfc
import config


def turbulence_parameters(sigma_R_sq): # equation 3 based on equation 4
    sigma_X_sq = sigma_R_sq / 4.0
    sigma_X = np.sqrt(sigma_X_sq)
    return sigma_X_sq, sigma_X


def pointing_parameter(sigma_s): # equation 8
    return config.OMEGA_Z_EQ / (2.0 * sigma_s)


def turbulence_pdf(ha, sigma_R_sq): # equation 5
    sigma_X_sq, _ = turbulence_parameters(sigma_R_sq)
    ha = np.asarray(ha)
    out = np.zeros_like(ha, dtype=float)
    valid = ha > 0.0
    out[valid] = (
        1.0 / (2.0 * ha[valid] * np.sqrt(2.0 * np.pi * sigma_X_sq))
        * np.exp(-(np.log(ha[valid]) + 2.0 * sigma_X_sq) ** 2 / (8.0 * sigma_X_sq))
    )
    return out


def pointing_pdf(hp, sigma_s): # equation 7
    gamma = pointing_parameter(sigma_s)
    g2 = gamma**2
    hp = np.asarray(hp)
    out = np.zeros_like(hp, dtype=float)
    valid = (hp > 0.0) & (hp <= config.A0)
    out[valid] = g2 / (config.A0**g2) * hp[valid] ** (g2 - 1.0)
    return out


def sample_channel(n_samples, sigma_s, sigma_R_sq, rng):
    """
    Draw independent channel samples for the interleaved Monte Carlo model.

    ha = exp(-2 sigma_X^2 + 2 sigma_X Z), Z~N(0,1)
    R  = sigma_s * sqrt(-2 ln U), Rayleigh displacement
    hp = A0 * exp(-2 R^2 / omega_zeq^2)
    h  = ha * hp * hl
    """
    sigma_X_sq, sigma_X = turbulence_parameters(sigma_R_sq)

    z = rng.standard_normal(n_samples)
    ha = np.exp(-2.0 * sigma_X_sq + 2.0 * sigma_X * z)

    # Avoid log(0), which has probability zero theoretically but can occur
    # with finite-precision random-number generation.
    u = np.maximum(rng.random(n_samples), np.finfo(float).tiny)
    radial_displacement = sigma_s * np.sqrt(-2.0 * np.log(u))

    hp = config.A0 * np.exp(-2.0 * radial_displacement**2 / config.OMEGA_Z_EQ**2)

    h = ha * hp * config.H_L
    return h


def composite_pdf_exact(h, sigma_s, sigma_R_sq): # equation 10
    if h <= 0.0:
        return 0.0

    sigma_X_sq, _ = turbulence_parameters(sigma_R_sq)
    gamma = pointing_parameter(sigma_s)
    g2 = gamma**2

    mu = 2.0 * sigma_X_sq * (1.0 + 2.0 * g2)
    z = (np.log(h / (config.A0 * config.H_L)) + mu) / np.sqrt(8.0 * sigma_X_sq)

    prefactor = (
        g2 / (2.0 * (config.A0 * config.H_L) ** g2)
        * h ** (g2 - 1.0)
        * np.exp(2.0 * sigma_X_sq * g2 * (1.0 + g2))
    )

    # This direct product may become numerically indeterminate in the low-pointing-error regime.
    return float(prefactor * erfc(z))


def approximate_pdf(h, sigma_s, sigma_R_sq): # equation 14
    if h <= 0.0:
        return 0.0

    sigma_X_sq, _ = turbulence_parameters(sigma_R_sq)
    gamma = pointing_parameter(sigma_s)
    g2 = gamma**2

    mu = 2.0 * sigma_X_sq * (1.0 + 2.0 * g2)
    log_term = np.log(h / (config.A0 * config.H_L)) + mu

    h_hat = config.A0 * config.H_L * np.exp(-mu)

    if h <= h_hat or log_term <= 0.0:
        return 0.0

    z = log_term / np.sqrt(8.0 * sigma_X_sq)

    sigma_X = np.sqrt(sigma_X_sq)
    value = (
        np.sqrt(2.0 / np.pi) * sigma_X
        * g2 * h ** (g2 - 1.0) / ((config.A0 * config.H_L) ** g2 * log_term)
        * np.exp(-z**2)
        * np.exp(2.0 * sigma_X_sq * g2 * (1.0 + g2))
    )
    return float(value)


def conditional_ber(h, power_w): # equation 15
    return 0.5 * erfc(config.ETA * power_w * h / (np.sqrt(2.0) * config.NOISE_STD))



def average_ber_exact(power_w, sigma_s, sigma_R_sq):
    """
    Stable numerical evaluation of exact BER, Eq. (16).
    Uses t = ln(h/B) + mu and combines exponential terms.
    """
    sigma_X_sq, sigma_X = turbulence_parameters(sigma_R_sq)
    gamma = pointing_parameter(sigma_s)
    g2 = gamma**2

    mu = 2.0 * sigma_X_sq * (1.0 + 2.0 * g2)
    B = config.A0 * config.H_L

    center = 4.0 * sigma_X_sq * g2

    log_const = np.log(g2 / 4.0)

    log_ber_scale = (
        np.log(config.ETA * power_w)
        + np.log(B)
        - mu
        - np.log(np.sqrt(2.0) * config.NOISE_STD)
    )

    def log_erfc_positive(z):
        return np.log(2.0) + log_ndtr(-np.sqrt(2.0) * z)

    def integrand(t):
        # Gaussian term after completing the square
        log_value = (
            log_const
            - (t - center)**2 / (8.0 * sigma_X_sq)
        )

        # Channel-dependent BER erfc argument
        log_z = log_ber_scale + t

        if log_z > np.log(30.0):
            return 0.0

        if log_z < -350.0:
            z_ber = 0.0
        else:
            z_ber = np.exp(log_z)

        z_channel = t / np.sqrt(8.0 * sigma_X_sq)

        log_value += log_erfc_positive(z_ber)
        log_value += log_erfc_positive(z_channel)

        if log_value < -745.0:
            return 0.0

        return np.exp(log_value)

    result, error = quad(
        integrand,
        -np.inf,
        np.inf,
        epsabs=1e-12,
        epsrel=1e-7,
        limit=500
    )

    return result, error, ""




def average_ber_approx(
    power_w, sigma_s, sigma_R_sq, epsilon=1e-4
):
    """
    Diagnostic evaluation of Eq. (17).

    epsilon is a numerical cutoff in the transformed variable:
        t = ln(h/B) + mu

    The result depends on epsilon because the printed Eq. (17)
    has a singularity at t = 0. Do not treat this as the
    mathematically exact value of the improper integral.
    """
    sigma_X_sq, sigma_X = turbulence_parameters(sigma_R_sq)
    gamma = pointing_parameter(sigma_s)
    g2 = gamma**2

    mu = 2.0 * sigma_X_sq * (1.0 + 2.0 * g2)
    B = config.A0 * config.H_L

    center = 4.0 * sigma_X_sq * g2

    log_const = (
        0.5 * np.log(2.0 / np.pi)
        + np.log(sigma_X)
        + np.log(g2)
    )

    def integrand(t):
        log_h = np.log(B) + t - mu

        # For extremely large h, conditional BER is effectively zero.
        if log_h > 700.0:
            return 0.0

        h = np.exp(log_h) if log_h > -745.0 else 0.0

        pb = conditional_ber(h, power_w)

        log_value = (
            log_const
            - (t - center)**2 / (8.0 * sigma_X_sq)
            - np.log(t)
        )

        if pb <= 0.0 or log_value < -745.0:
            return 0.0

        return np.exp(log_value) * pb

    result, error = quad(
        integrand,
        epsilon,
        np.inf,
        epsabs=1e-12,
        epsrel=1e-7,
        limit=500
    )

    return result, error



def monte_carlo_ber(power_w, sigma_s, sigma_R_sq, rng): # Monte Carlo OOK simulation
    """
    Simulate OOK symbols x in {0, 2P}, y = eta*h*x + n.
    Perfect-CSI threshold: eta*h*P.
    Stop after MC_TARGET_ERRORS or MC_MAX_BITS.
    """
    total_bits = 0
    total_errors = 0

    while total_bits < config.MC_MAX_BITS and total_errors < config.MC_TARGET_ERRORS:
        n = min(config.MC_BATCH_SIZE, config.MC_MAX_BITS - total_bits)

        bits = rng.integers(0, 2, size=n, dtype=np.int8)
        h = sample_channel(n, sigma_s, sigma_R_sq, rng)

        x = 2.0 * power_w * bits
        noise = rng.normal(0.0, config.NOISE_STD, size=n)
        y = config.ETA * h * x + noise

        threshold = config.ETA * h * power_w
        detected_bits = (y > threshold).astype(np.int8)

        total_errors += int(np.count_nonzero(detected_bits != bits))
        total_bits += n

    ber = total_errors / total_bits
    # Approximate standard error for a binomial estimate.
    standard_error = np.sqrt(max(ber * (1.0 - ber), 0.0) / total_bits)
    return ber, standard_error, total_errors, total_bits


# HD-FEC crossing and transmit-power gap
def crossing_power_dbm(power_dbm, ber_values, target=config.HD_FEC_LIMIT):
    """
    Find the power where BER crosses target using linear interpolation
    in log10(BER) versus power (dB).
    """
    p = np.asarray(power_dbm, dtype=float)
    b = np.asarray(ber_values, dtype=float)

    valid = np.isfinite(b) & (b > 0.0)
    p = p[valid]
    b = b[valid]

    if len(p) < 2:
        return np.nan

    log_b = np.log10(b)
    log_target = np.log10(target)

    for i in range(len(p) - 1):
        y1, y2 = log_b[i], log_b[i + 1]
        if (y1 - log_target) * (y2 - log_target) <= 0.0:
            if y2 == y1:
                return float(p[i])
            fraction = (log_target - y1) / (y2 - y1)
            return float(p[i] + fraction * (p[i + 1] - p[i]))

    return np.nan


def main():
    print("Geometry and deterministic attenuation")
    print(f"  received beam waist wz = {config.WZ:.6g} m")
    print(f"  v                       = {config.V_GEOM:.6g}")
    print(f"  A0                      = {config.A0:.8g}")
    print(f"  omega_zeq               = {config.OMEGA_Z_EQ:.6g} m")
    print(f"  hl                      = {config.H_L:.8g}")
    print()

    rng = np.random.default_rng(config.RANDOM_SEED)

    results = {}

    for sigma_s, sigma_R_sq, label in config.OPERATING_POINTS:
        print("=" * 72)
        print(label)
        print(f"gamma = {pointing_parameter(sigma_s):.6g}")

        exact_values = []
        approx_values = []
        mc_values = []
        mc_errors = []

        for power_dbm in config.POWER_DBM:
            power_w = 10.0 ** ((power_dbm - 30.0) / 10.0)

            exact, exact_err, exact_message = average_ber_exact(power_w, sigma_s, sigma_R_sq)
            approx, approx_err = average_ber_approx(power_w, sigma_s, sigma_R_sq, epsilon=1e-4)
            mc, mc_se, errors, nbits = monte_carlo_ber(power_w, sigma_s, sigma_R_sq, rng)

            exact_values.append(exact)
            approx_values.append(approx)
            mc_values.append(mc)
            mc_errors.append(mc_se)

            if exact_message:
                print(f"Exact integral warning at {power_dbm:5.1f} dBm: " f"{exact_message}")

            print(
                f"  P={power_dbm:5.1f} dBm | "
                f"MC={mc:.3e} ({errors}/{nbits}) | "
                f"Approx={approx:.3e} | Exact={exact:.3e}"
            )

        exact_values = np.asarray(exact_values)
        approx_values = np.asarray(approx_values)
        mc_values = np.asarray(mc_values)
        mc_errors = np.asarray(mc_errors)

        p_approx = crossing_power_dbm(config.POWER_DBM, approx_values)
        p_exact = crossing_power_dbm(config.POWER_DBM, exact_values)
        p_mc = crossing_power_dbm(config.POWER_DBM, mc_values)

        if np.isfinite(p_exact) and np.isfinite(p_approx):
            gap = abs(p_exact - p_approx)
            gap_text = f"{gap:.3f} dB (exact vs approximate)"
        elif np.isfinite(p_mc) and np.isfinite(p_approx):
            gap = abs(p_mc - p_approx)
            gap_text = f"{gap:.3f} dB (Monte Carlo vs approximate)"
        else:
            gap = np.nan
            gap_text = "not available from the computed crossing points"

        print(f"  Approximate FEC crossing: {p_approx:.3f} dBm")
        print(f"  Exact FEC crossing:       {p_exact:.3f} dBm")
        print(f"  Monte Carlo crossing:    {p_mc:.3f} dBm")
        print(f"  Delta: {gap_text}")

        results[(sigma_s, sigma_R_sq)] = {
            "label": label,
            "exact": exact_values,
            "approx": approx_values,
            "mc": mc_values,
            "mc_se": mc_errors,
            "p_exact": p_exact,
            "p_approx": p_approx,
            "p_mc": p_mc,
            "gap": gap,
        }

    # plot
    fig, ax = plt.subplots(figsize=(9, 6))

    styles = [
        {"color": "tab:green", "marker": "o"},
        {"color": "goldenrod", "marker": "s"},
        {"color": "deeppink", "marker": "^"},
    ]

    for (sigma_s, sigma_R_sq, _), style in zip(config.OPERATING_POINTS, styles):
        result = results[(sigma_s, sigma_R_sq)]

        # exact equation (16)
        exact = result["exact"]
        if np.any(np.isfinite(exact)):
            ax.semilogy(
                config.POWER_DBM, exact, "-",
                color=style["color"], linewidth=1.8,
                label=f"Exact, $\\sigma_s={sigma_s}$ m"
            )

        ax.semilogy(
            config.POWER_DBM, result["approx"], "--",
            color=style["color"], linewidth=1.8,
            label=f"Approx., $\\sigma_s={sigma_s}$ m"
        )

        mc = result["mc"]
        positive = mc > 0
        if np.any(positive):
            ax.semilogy(
                config.POWER_DBM[positive], mc[positive],
                linestyle="none", marker=style["marker"],
                markersize=4, color=style["color"],
                label=f"Monte Carlo, $\\sigma_s={sigma_s}$ m"
            )

    ax.axhline(
        config.HD_FEC_LIMIT, color="firebrick", linestyle="-",
        linewidth=1.4, label="HD-FEC limit"
    )

    ax.set_xlabel("Transmit power P [dBm]")
    ax.set_ylabel("Average BER")
    ax.set_title("FSO OOK average BER: Monte Carlo and analytical expressions")
    ax.set_xlim(config.POWER_DBM[0], config.POWER_DBM[-1])
    ax.set_ylim(1e-5, 2e-1)
    ax.grid(True, which="both", linestyle=":", alpha=0.65)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig("Average_BER_versus_transmitted_power_in_clear_air.png", dpi=300)
    plt.show()

    print()
    print("Saved plot as Average_BER_versus_transmitted_power_in_clear_air.png")


if __name__ == "__main__":
    main()
