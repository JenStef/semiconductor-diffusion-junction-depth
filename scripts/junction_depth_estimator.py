#!/usr/bin/env python3
"""
Combined dopant diffusion depth / junction depth estimator
for silicon using either:

- B75X  -> boron
- P507  -> phosphorus

Assumptions:
- Constant-source diffusion
- 1D diffusion model
- Same exact thermal process:
    1) 150 C hot plate for 1 minute after spin-on (ignored for diffusion depth)
    2) 1100 C for 1 hour
    3) room temp for ~18 hours (ignored)
    4) 850 C for 4 hours

Model:
    D(T) = D0 * exp(-Ea / (k_B * T))

    For multiple thermal steps:
    I = sum(D_i * t_i)

    Constant-source concentration profile:
    C(x,t) = Cs * erfc( x / (2 * sqrt(I)) )

    Junction depth xj is found from:
    C(xj,t) = N_background

    => xj = 2 * sqrt(I) * erfc_inv(N_background / Cs)

Units:
- Temperature: C input, converted to K internally
- Time: seconds
- D: cm^2/s
- Concentration: cm^-3
- Depth: cm and um
- Resistivity: ohm-cm
- Conductivity: S/cm
"""

from math import exp, sqrt, erfc

# Boltzmann constant in eV/K
K_B = 8.617333262145e-5

# Diffusivity parameters in Si:
# Boron:      D = 0.066 * exp(-3.44 / (k_B * T)) cm^2/s
# Phosphorus: D = 0.76  * exp(-3.46 / (k_B * T)) cm^2/s
DOPANTS = {
    "1": {
        "label": "B75X",
        "species": "boron",
        "D0": 0.066,
        "Ea": 3.44,
        "default_Cs": 1.0e20,
    },
    "2": {
        "label": "P507",
        "species": "phosphorus",
        "D0": 0.76,
        "Ea": 3.46,
        "default_Cs": 1.0e21,
    }
}


def c_to_k(temp_c: float) -> float:
    return temp_c + 273.15


def diffusivity_si(temp_c: float, D0: float, Ea: float) -> float:
    """Return diffusivity in silicon [cm^2/s]."""
    T = c_to_k(temp_c)
    return D0 * exp(-Ea / (K_B * T))


def diffusion_integral_cm2(steps, D0: float, Ea: float) -> float:
    """
    steps: list of tuples [(temp_C, time_s), ...]
    Returns I = sum(D_i * t_i) in cm^2
    """
    total = 0.0
    for temp_c, time_s in steps:
        D = diffusivity_si(temp_c, D0, Ea)
        total += D * time_s
    return total


def erfc_inv_bisection(y: float, tol: float = 1e-12, max_iter: int = 200) -> float:
    """
    Solve erfc(x) = y for x >= 0 using bisection.
    Valid for 0 < y < 1.
    """
    if not (0.0 < y < 1.0):
        raise ValueError("Need 0 < y < 1 for erfc inverse.")

    lo, hi = 0.0, 10.0

    while erfc(hi) > y:
        hi *= 2.0
        if hi > 1e6:
            raise RuntimeError("Could not bracket erfc inverse solution.")

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        val = erfc(mid)

        if abs(val - y) < tol:
            return mid

        if val > y:
            lo = mid
        else:
            hi = mid

    return 0.5 * (lo + hi)


def characteristic_depth_cm(I_cm2: float) -> float:
    """Characteristic diffusion depth: L = sqrt(2 * I)"""
    return sqrt(2.0 * I_cm2)


def junction_depth_cm(I_cm2: float, Cs: float, N_background: float) -> float:
    """
    Constant-source junction depth:
        xj = 2 * sqrt(I) * erfc_inv(N_background / Cs)
    """
    if Cs <= 0 or N_background <= 0:
        raise ValueError("Cs and N_background must be positive.")
    if N_background >= Cs:
        raise ValueError("Need N_background < Cs for a valid junction depth.")

    ratio = N_background / Cs
    z = erfc_inv_bisection(ratio)
    return 2.0 * sqrt(I_cm2) * z


def cm_to_um(x_cm: float) -> float:
    return x_cm * 1.0e4


def estimate_background_doping_n_type_from_resistivity(resistivity_ohm_cm: float, mu_n: float = 1350.0) -> float:
    q = 1.602e-19
    return 1.0 / (q * mu_n * resistivity_ohm_cm)


def estimate_background_doping_p_type_from_resistivity(resistivity_ohm_cm: float, mu_p: float = 480.0) -> float:
    q = 1.602e-19
    return 1.0 / (q * mu_p * resistivity_ohm_cm)


def estimate_background_doping_n_type_from_conductivity(conductivity_s_per_cm: float, mu_n: float = 1350.0) -> float:
    q = 1.602e-19
    return conductivity_s_per_cm / (q * mu_n)


def estimate_background_doping_p_type_from_conductivity(conductivity_s_per_cm: float, mu_p: float = 480.0) -> float:
    q = 1.602e-19
    return conductivity_s_per_cm / (q * mu_p)


def get_background_doping(substrate_type: str) -> float:
    print("\nHow would you like to define the starting wafer doping?")
    print("  1 = from resistivity")
    print("  2 = from conductivity")
    print("  3 = enter background doping directly")
    choice = input("Enter 1, 2, or 3: ").strip()

    if choice == "1":
        rho = float(input("Enter wafer resistivity in ohm-cm: ").strip())
        if rho <= 0:
            raise ValueError("Resistivity must be positive.")

        if substrate_type == "n":
            return estimate_background_doping_n_type_from_resistivity(rho)
        else:
            return estimate_background_doping_p_type_from_resistivity(rho)

    elif choice == "2":
        sigma = float(input("Enter wafer conductivity in S/cm: ").strip())
        if sigma <= 0:
            raise ValueError("Conductivity must be positive.")

        if substrate_type == "n":
            return estimate_background_doping_n_type_from_conductivity(sigma)
        else:
            return estimate_background_doping_p_type_from_conductivity(sigma)

    elif choice == "3":
        N_background = float(input("Enter background doping N_background [cm^-3]: ").strip())
        if N_background <= 0:
            raise ValueError("Background doping must be positive.")
        return N_background

    else:
        raise ValueError("Invalid choice.")


def get_surface_concentration(default_Cs: float) -> float:
    use_default_cs = input(f"Use default surface concentration Cs = {default_Cs:.1e} cm^-3? [y/n]: ").strip().lower()
    if use_default_cs == "y":
        return default_Cs
    elif use_default_cs == "n":
        Cs = float(input("Enter surface concentration Cs [cm^-3]: ").strip())
        if Cs <= 0:
            raise ValueError("Surface concentration must be positive.")
        return Cs
    else:
        raise ValueError("Invalid choice for Cs input.")


def main():
    print("Combined silicon diffusion model")
    print("Choose dopant source:")
    print("  1 = B75X (boron)")
    print("  2 = P507 (phosphorus)")
    dopant_choice = input("Enter 1 or 2: ").strip()

    if dopant_choice not in DOPANTS:
        print("Invalid dopant choice.")
        return

    dopant = DOPANTS[dopant_choice]

    print(f"\nSelected dopant source: {dopant['label']} ({dopant['species']})")
    print("Thermal process:")
    print("  - 150 C hot plate for 1 min (ignored for diffusion depth)")
    print("  - 1100 C for 1 hour")
    print("  - room temp for ~18 hours (ignored)")
    print("  - 850 C for 4 hours")
    print()

    substrate_type = input("Enter starting wafer type [n/p]: ").strip().lower()
    if substrate_type not in ("n", "p"):
        print("Invalid wafer type. Enter 'n' or 'p'.")
        return

    try:
        N_background = get_background_doping(substrate_type)
        Cs = get_surface_concentration(dopant["default_Cs"])
    except ValueError as e:
        print(e)
        return

    # High-temperature diffusion steps only
    steps = [
        (1100.0, 1.0 * 3600.0),
        (850.0, 4.0 * 3600.0),
    ]

    I = diffusion_integral_cm2(steps, dopant["D0"], dopant["Ea"])
    D_1100 = diffusivity_si(1100.0, dopant["D0"], dopant["Ea"])
    D_850 = diffusivity_si(850.0, dopant["D0"], dopant["Ea"])
    L_cm = characteristic_depth_cm(I)

    print("\n=== Results ===")
    print(f"Dopant source                  = {dopant['label']}")
    print(f"Dopant species                 = {dopant['species']}")
    print(f"Starting wafer type            = {substrate_type}-type")
    print(f"Background doping N_background = {N_background:.4e} cm^-3")
    print(f"Surface concentration Cs       = {Cs:.4e} cm^-3")
    print(f"D(1100 C)                      = {D_1100:.4e} cm^2/s")
    print(f"D(850 C)                       = {D_850:.4e} cm^2/s")
    print(f"Integrated diffusion I         = {I:.4e} cm^2")
    print(f"Characteristic depth L         = {L_cm:.4e} cm = {cm_to_um(L_cm):.4f} um")

    try:
        xj_cm = junction_depth_cm(I, Cs, N_background)
        print(f"Estimated junction depth xj    = {xj_cm:.4e} cm = {cm_to_um(xj_cm):.4f} um")
    except ValueError as e:
        print(f"Could not compute junction depth: {e}")

    print("\nNotes:")
    print("- This is a simplified constant-source diffusion model.")
    print("- The 150 C hot plate bake and room-temperature hold are ignored for diffusion depth.")
    print("- Boron on n-type Si gives the usual p-on-n junction case.")
    print("- Phosphorus on p-type Si gives the usual n-on-p junction case.")
    print("- Using the same dopant type as the substrate usually gives a more heavily doped surface,")
    print("  not a true pn junction.")


if __name__ == "__main__":
    main()