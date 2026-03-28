from sfbox_api import Composition, Frame, Lat, Mol, Mon, Sys
import numpy as np
from typing import Tuple
import warnings
import os
import matplotlib.pyplot as plt

def frame_model(N1: int, sigma1: float, P: int, n: int, m: int, sigma2: float, chi1: float, chi2: float, D: int) -> Frame:

    assert P > 2
    assert m > 2
    assert n >= 0
    assert N1 > 2
    assert (1.0 > sigma1 > 0.0)
    assert (1.0 > sigma2 > 0.0)
    comp_linear = f"(X1)1(A1){N1-2}(E1)1"
    if n == 0:
        comp_comb = f"(X2)1(A2){P*m-2}(E2)1"
    else:
        comp_comb = f"(X2)1(A2){m-1}[(A2){n}]((A2){m}[(A2){n}]){P-2}(A2){m-1}(E2)1(A2){n}"

    theta1 = sigma1 * N1
    theta2 = sigma2 * Composition(comp_comb).N

    lat = Lat(
        **{
            "n_layers": D,
            "geometry": "flat",
            "lowerbound": "surface",
        }
    )
    mons = [
        Mon(**{"name": "X1", "freedom": "pinned", "pinned_range": "1"}),
        Mon(**{"name": "A1", "freedom": "free"}),
        Mon(**{"name": "E1", "freedom": "free"}),
        Mon(**{"name": "X2", "freedom": "pinned", "pinned_range": "1"}),
        Mon(**{"name": "A2", "freedom": "free"}),
        Mon(**{"name": "E2", "freedom": "free"}),
        Mon(**{"name": "W", "freedom": "free"})
    ]
    mols = [
        Mol(**{"name": "Water", "composition": "(W)1", "freedom": "solvent"}),

        Mol(
            **{
                "name": "linear_chain",
                "composition": comp_linear,
                "freedom": "restricted",
                "theta": theta1,
            }
        ),

        Mol(
            **{
                "name": "comb_chain",
                "composition": comp_comb,
                "freedom": "restricted",
                "theta": theta2,
            }
        ),

    ]

    chi_list= {
    "X1 W": chi1,
    "A1 W": chi1,
    "E1 W": chi1,
    "X2 W": chi2,
    "A2 W": chi2,
    "E2 W": chi2,
    }
    sys = Sys()

    frame = Frame(lat, sys, mols, mons, chi_list=chi_list)
    frame.text += "sys : name : overflow_protection : true"
    frame.run()

    return frame
   


def h_calc(phi1: np.ndarray, phi2: np.ndarray, z: np.ndarray) -> Tuple[float, float]:
    """Calculation of the average heights (H1 and H2) for the chains."""
    phi1 = phi1[1:-1]
    phi2 = phi2[1:-1]
    z = z[1:-1] - 0.5
    H1 = np.sum(phi1 * z) / np.sum(phi1)
    H2 = np.sum(phi2 * z) / np.sum(phi2)

    return H1, H2


def phase1_search(N1_start: int, sigma2: float, P: int, n: int, m: int,
                chi1: float, chi2: float, D: int,
                N1_max: int) -> Tuple[int, int]:
    """
    Phase 1: Search for N1 with fixed sigma2.
    Objective: Find the minimum N1 such that H1 >= H2.

    Returns:
        N1 (int): Optimal polymerization degree of linear polymer
        N2 (int): Polymerization degree of comb polymer (calculated from P, m, n)
    """
    N1 = N1_start
    N2 = P * (m + n)

    print(f"Phase 1: searching N1 (sigma2={sigma2}, N2={N2})")

    while N1 <= N1_max:
        sigma1 = N2 * sigma2 / N1
        print(f"\r N1={N1}, sigma1={round(sigma1,5)}", end="", flush=True)
        sb_model = frame_model(N1, sigma1, P, n, m, sigma2, chi1, chi2, D)
        z = sb_model.profile["layer"]
        phi1 = sb_model.profile["linear_chain"]
        phi2 = sb_model.profile["comb_chain"]
        H1, H2 = h_calc(phi1, phi2, z)
        if H1 >= H2:
            print(f"\r N1={N1}, sigma1={round(sigma1,5)}")
            return N1, N2
        N1 += 1
    raise RuntimeError(f"Could not find N1 ≤ {N1_max} such that H1 >= H2")


def phase2_binary_search(N1: int, N2: int,
                        sigma1: float, sigma2: float,
                        P: int, n: int, m: int,
                        chi1: float, chi2: float, D: int,
                        tolerance: float = 1e-3,
                        max_iter: int = 100) -> float:
    """
    Phase 2: Binary search for sigma1 and sigma2 with fixed N1 and N2.
    Goal: minimize |H1 - H2| (achieve H1 ≈ H2).

    Returns:
        sigma1 (float): Optimal grafting density of linear polymer
    """

    sb_model = frame_model(N1, sigma1, P, n, m, sigma2, chi1, chi2, D)
    z = sb_model.profile["layer"]
    phi1 = sb_model.profile["linear_chain"]
    phi2 = sb_model.profile["comb_chain"]
    H1, H2 = h_calc(phi1, phi2, z)
    diff = H1 - H2
    print(f"Phase 2: searching sigma1 and sigma2 (N1={N1}, N2={N2}) \n")
    if diff < 0.0:
        raise ValueError(f"H1 - H2 = {diff} < 0")
    if diff < tolerance:
        print(f"\r sigma1={round(sigma1,8)}, sigma2={round(sigma2,8)}")
        return sigma1
    sig_L = sigma1 * 0.5
    sig_R = sigma1
    sig_0 = 0.5 * (sig_L + sig_R)

    for _ in range(max_iter):
        sig2 = sigma2 * sig_0 / sigma1
        sb_model = frame_model(N1, sig_0, P, n, m, sig2, chi1, chi2, D)
        z = sb_model.profile["layer"]
        phi1 = sb_model.profile["linear_chain"]
        phi2 = sb_model.profile["comb_chain"]
        H1, H2 = h_calc(phi1, phi2, z)
        diff_0 = H1 - H2

        # Binary correction
        if diff_0 <= 0.0:
            sig_L = sig_0
            diff_L = diff_0
            sig2 = sigma2 * sig_R / sigma1
            sb_model = frame_model(N1, sig_R, P, n, m, sigma2, chi1, chi2, D)
            z = sb_model.profile["layer"]
            phi1 = sb_model.profile["linear_chain"]
            phi2 = sb_model.profile["comb_chain"]
            H1, H2 = h_calc(phi1, phi2, z)
            diff_R = H1 - H2

        else:
            sig_R = sig_0
            diff_R = diff_0
            sig2 = sigma2 * sig_L / sigma1
            sb_model = frame_model(N1, sig_L, P, n, m, sig2, chi1, chi2, D)
            z = sb_model.profile["layer"]
            phi1 = sb_model.profile["linear_chain"]
            phi2 = sb_model.profile["comb_chain"]
            H1, H2 = h_calc(phi1, phi2, z)
            diff_L = H1 - H2

        sig_old = sig_0

        a = (diff_L - diff_R) / (sig_L - sig_R)
        b = diff_L - a * sig_L

        sig_0 = - b / a
        print(f"\r sigma1={round(sig_0,8)}, sigma2={round(sigma2*sig_0/sigma1,8)}, |Delta_sigma| = {abs(sig_old - sig_0)}", end="", flush=True)
        if abs(sig_old - sig_0) < tolerance:
            return sig_0

    raise ValueError(f"Iteration limit. max_iter must be > {max_iter}")


def get_final_profiles(N1: int, N2: int, sigma1: float, sigma2: float,
                    P: int, n: int, m: int,
                    chi1: float, chi2: float, D: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Final calculation with optimal parameters.

    Returns:
        z, phi1, phi2
    """
    sb_model = frame_model(N1, sigma1, P, n, m, sigma2, chi1, chi2, D)

    z = sb_model.profile["layer"]
    phi1 = sb_model.profile["linear_chain"]
    phi2 = sb_model.profile["comb_chain"]

    return z, phi1, phi2


def save_profiles(z: np.ndarray, phi1: np.ndarray, phi2: np.ndarray,
                filename: str = "profiles.txt") -> None:
    """Saving polymer volume fraction data to a txt file."""
    data = np.column_stack([z, phi1, phi2])
    header = "z\tphi1\tphi2"
    np.savetxt(filename, data, header=header, delimiter="\t",
            fmt="%.8f", comments='')
    

def data_save(P:int, n:int, m:int, N1_final:int, sigma1:float, N2:int, sigma2:float, 
            H1:float, H2:float, filename: str = "all_data.txt") -> None:
    """Saves simulation parameters and results to a text file."""   
    
    # Check if the file already exists
    file_exists = os.path.exists(filename)
    
    # Format the line: integers without decimals, floats with 8 decimal places
    line = f"{P}\t{n}\t{m}\t{N1_final}\t{sigma1:.8f}\t{N2}\t{sigma2:.8f}\t{H1:.8f}\t{H2:.8f}\n"
    
    if file_exists:
        # If file exists, append the line without the header
        with open(filename, "a", encoding="utf-8") as f:
            f.write(line)
    else:
        # If file does not exist, create it with the header
        header = "P\tn\tm\tN1\tsigma1\tN2\tsigma2\tH1\tH2"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(header + "\n")
            f.write(line)

if __name__ == "__main__":    
    # ===== Initial parameters =====
    param_sets = [
        # eta = 1
        {"P": 20, "m": 5, "n": 0, "sigma2_fixed": 0.01},
        {"P": 20, "m": 5, "n": 0, "sigma2_fixed": 0.1},
        {"P": 20, "m": 5, "n": 0, "sigma2_fixed": 0.2},
        {"P": 20, "m": 5, "n": 0, "sigma2_fixed": 0.3},
        {"P": 20, "m": 5, "n": 0, "sigma2_fixed": 0.4},
        {"P": 20, "m": 5, "n": 0, "sigma2_fixed": 0.5},
        {"P": 20, "m": 5, "n": 0, "sigma2_fixed": 0.6},
        {"P": 20, "m": 5, "n": 0, "sigma2_fixed": 0.7},
        {"P": 20, "m": 5, "n": 0, "sigma2_fixed": 0.8},
        {"P": 20, "m": 5, "n": 0, "sigma2_fixed": 0.9},

        # eta = 1.25
        {"P": 16, "m": 4, "n": 2, "sigma2_fixed": 0.01},
        {"P": 24, "m": 4, "n": 2, "sigma2_fixed": 0.1},
        {"P": 20, "m": 4, "n": 2, "sigma2_fixed": 0.2},
        {"P": 24, "m": 4, "n": 2, "sigma2_fixed": 0.3},
        {"P": 20, "m": 4, "n": 2, "sigma2_fixed": 0.4},
        {"P": 16, "m": 4, "n": 2, "sigma2_fixed": 0.5},
        {"P": 24, "m": 4, "n": 2, "sigma2_fixed": 0.6},
        {"P": 16, "m": 4, "n": 2, "sigma2_fixed": 0.7},
        {"P": 24, "m": 4, "n": 2, "sigma2_fixed": 0.8},
        {"P": 20, "m": 4, "n": 2, "sigma2_fixed": 0.9},

        # eta = 1.5
        {"P": 16, "m": 4, "n": 5, "sigma2_fixed": 0.01},
        {"P": 24, "m": 4, "n": 5, "sigma2_fixed": 0.1},
        {"P": 20, "m": 4, "n": 5, "sigma2_fixed": 0.20},
        {"P": 24, "m": 4, "n": 5, "sigma2_fixed": 0.3},
        {"P": 20, "m": 4, "n": 5, "sigma2_fixed": 0.4},
        {"P": 16, "m": 4, "n": 5, "sigma2_fixed": 0.5},
        {"P": 24, "m": 4, "n": 5, "sigma2_fixed": 0.6},
        {"P": 16, "m": 4, "n": 5, "sigma2_fixed": 0.7},
        {"P": 24, "m": 4, "n": 5, "sigma2_fixed": 0.8},
        {"P": 20, "m": 4, "n": 5, "sigma2_fixed": 0.9},

        # eta = 1.75
        {"P": 16, "m": 4, "n": 8, "sigma2_fixed": 0.01},
        {"P": 24, "m": 4, "n": 8, "sigma2_fixed": 0.1},
        {"P": 20, "m": 4, "n": 8, "sigma2_fixed": 0.20},
        {"P": 24, "m": 4, "n": 8, "sigma2_fixed": 0.3},
        {"P": 20, "m": 4, "n": 8, "sigma2_fixed": 0.4},
        {"P": 16, "m": 4, "n": 8, "sigma2_fixed": 0.5},
        {"P": 24, "m": 4, "n": 8, "sigma2_fixed": 0.6},
        {"P": 16, "m": 4, "n": 8, "sigma2_fixed": 0.7},
        {"P": 24, "m": 4, "n": 8, "sigma2_fixed": 0.8},
        {"P": 20, "m": 4, "n": 8, "sigma2_fixed": 0.9},

        # eta = 2
        {"P": 12, "m": 3, "n": 9, "sigma2_fixed": 0.01},
        {"P": 12, "m": 3, "n": 9, "sigma2_fixed": 0.1},
        {"P": 12, "m": 3, "n": 9, "sigma2_fixed": 0.2},
        {"P": 12, "m": 3, "n": 9, "sigma2_fixed": 0.3},
        {"P": 12, "m": 3, "n": 9, "sigma2_fixed": 0.4},
        {"P": 12, "m": 3, "n": 9, "sigma2_fixed": 0.5},
        {"P": 12, "m": 3, "n": 9, "sigma2_fixed": 0.6},
        {"P": 12, "m": 3, "n": 9, "sigma2_fixed": 0.7},
        {"P": 12, "m": 3, "n": 9, "sigma2_fixed": 0.8},
        {"P": 12, "m": 3, "n": 9, "sigma2_fixed": 0.9},
        {"P": 16, "m": 4, "n": 12, "sigma2_fixed": 0.01},
        {"P": 16, "m": 4, "n": 12, "sigma2_fixed": 0.1},
        {"P": 16, "m": 4, "n": 12, "sigma2_fixed": 0.2},
        {"P": 16, "m": 4, "n": 12, "sigma2_fixed": 0.3},
        {"P": 16, "m": 4, "n": 12, "sigma2_fixed": 0.4},
        {"P": 16, "m": 4, "n": 12, "sigma2_fixed": 0.5},
        {"P": 16, "m": 4, "n": 12, "sigma2_fixed": 0.6},
        {"P": 16, "m": 4, "n": 12, "sigma2_fixed": 0.7},
        {"P": 16, "m": 4, "n": 12, "sigma2_fixed": 0.8},
        {"P": 16, "m": 4, "n": 12, "sigma2_fixed": 0.9},
        {"P": 20, "m": 5, "n": 15, "sigma2_fixed": 0.01},
        {"P": 20, "m": 5, "n": 15, "sigma2_fixed": 0.1},
        {"P": 20, "m": 5, "n": 15, "sigma2_fixed": 0.2},
        {"P": 20, "m": 5, "n": 15, "sigma2_fixed": 0.3},
        {"P": 20, "m": 5, "n": 15, "sigma2_fixed": 0.4},
        {"P": 20, "m": 5, "n": 15, "sigma2_fixed": 0.5},
        {"P": 20, "m": 5, "n": 15, "sigma2_fixed": 0.6},
        {"P": 20, "m": 5, "n": 15, "sigma2_fixed": 0.7},
        {"P": 20, "m": 5, "n": 15, "sigma2_fixed": 0.8},
        {"P": 20, "m": 5, "n": 15, "sigma2_fixed": 0.9},

        # eta = 2.25
        {"P": 16, "m": 4, "n": 16, "sigma2_fixed": 0.01},
        {"P": 24, "m": 4, "n": 16, "sigma2_fixed": 0.1},
        {"P": 20, "m": 4, "n": 16, "sigma2_fixed": 0.2},
        {"P": 24, "m": 4, "n": 16, "sigma2_fixed": 0.3},
        {"P": 20, "m": 4, "n": 16, "sigma2_fixed": 0.4},
        {"P": 16, "m": 4, "n": 16, "sigma2_fixed": 0.5},
        {"P": 24, "m": 4, "n": 16, "sigma2_fixed": 0.6},
        {"P": 16, "m": 4, "n": 16, "sigma2_fixed": 0.7},
        {"P": 24, "m": 4, "n": 16, "sigma2_fixed": 0.8},
        {"P": 20, "m": 4, "n": 16, "sigma2_fixed": 0.9},

        # eta = 2.5
        {"P": 16, "m": 4, "n": 21, "sigma2_fixed": 0.01},
        {"P": 24, "m": 4, "n": 21, "sigma2_fixed": 0.1},
        {"P": 20, "m": 4, "n": 21, "sigma2_fixed": 0.2},
        {"P": 24, "m": 4, "n": 21, "sigma2_fixed": 0.3},
        {"P": 20, "m": 4, "n": 21, "sigma2_fixed": 0.4},
        {"P": 16, "m": 4, "n": 21, "sigma2_fixed": 0.5},
        {"P": 24, "m": 4, "n": 21, "sigma2_fixed": 0.6},
        {"P": 16, "m": 4, "n": 21, "sigma2_fixed": 0.7},
        {"P": 24, "m": 4, "n": 21, "sigma2_fixed": 0.8},
        {"P": 20, "m": 4, "n": 21, "sigma2_fixed": 0.9},

        # eta = 2.75
        {"P": 16, "m": 4, "n": 26, "sigma2_fixed": 0.01},
        {"P": 24, "m": 4, "n": 26, "sigma2_fixed": 0.1},
        {"P": 20, "m": 4, "n": 26, "sigma2_fixed": 0.2},
        {"P": 24, "m": 4, "n": 26, "sigma2_fixed": 0.3},
        {"P": 20, "m": 4, "n": 26, "sigma2_fixed": 0.4},
        {"P": 16, "m": 4, "n": 26, "sigma2_fixed": 0.5},
        {"P": 24, "m": 4, "n": 26, "sigma2_fixed": 0.6},
        {"P": 16, "m": 4, "n": 26, "sigma2_fixed": 0.7},
        {"P": 24, "m": 4, "n": 26, "sigma2_fixed": 0.8},
        {"P": 20, "m": 4, "n": 26, "sigma2_fixed": 0.9},

        # eta = 3
        {"P": 15, "m": 3, "n": 24, "sigma2_fixed": 0.01},
        {"P": 15, "m": 3, "n": 24, "sigma2_fixed": 0.1},
        {"P": 15, "m": 3, "n": 24, "sigma2_fixed": 0.2},
        {"P": 15, "m": 3, "n": 24, "sigma2_fixed": 0.3},
        {"P": 15, "m": 3, "n": 24, "sigma2_fixed": 0.4},
        {"P": 15, "m": 3, "n": 24, "sigma2_fixed": 0.5},
        {"P": 15, "m": 3, "n": 24, "sigma2_fixed": 0.6},
        {"P": 15, "m": 3, "n": 24, "sigma2_fixed": 0.7},
        {"P": 15, "m": 3, "n": 24, "sigma2_fixed": 0.8},
        {"P": 15, "m": 3, "n": 24, "sigma2_fixed": 0.9},
        {"P": 20, "m": 4, "n": 32, "sigma2_fixed": 0.01},
        {"P": 20, "m": 4, "n": 32, "sigma2_fixed": 0.1},
        {"P": 20, "m": 4, "n": 32, "sigma2_fixed": 0.2},
        {"P": 20, "m": 4, "n": 32, "sigma2_fixed": 0.3},
        {"P": 20, "m": 4, "n": 32, "sigma2_fixed": 0.4},
        {"P": 20, "m": 4, "n": 32, "sigma2_fixed": 0.5},
        {"P": 20, "m": 4, "n": 32, "sigma2_fixed": 0.6},
        {"P": 20, "m": 4, "n": 32, "sigma2_fixed": 0.7},
        {"P": 20, "m": 4, "n": 32, "sigma2_fixed": 0.8},
        {"P": 20, "m": 4, "n": 32, "sigma2_fixed": 0.9},
        {"P": 25, "m": 5, "n": 40, "sigma2_fixed": 0.01},
        {"P": 25, "m": 5, "n": 40, "sigma2_fixed": 0.1},
        {"P": 25, "m": 5, "n": 40, "sigma2_fixed": 0.2},
        {"P": 25, "m": 5, "n": 40, "sigma2_fixed": 0.3},
        {"P": 25, "m": 5, "n": 40, "sigma2_fixed": 0.4},
        {"P": 25, "m": 5, "n": 40, "sigma2_fixed": 0.5},
        {"P": 25, "m": 5, "n": 40, "sigma2_fixed": 0.6},
        {"P": 25, "m": 5, "n": 40, "sigma2_fixed": 0.7},
        {"P": 25, "m": 5, "n": 40, "sigma2_fixed": 0.8},
        {"P": 25, "m": 5, "n": 40, "sigma2_fixed": 0.9},

        # eta = 3.25
        {"P": 16, "m": 4, "n": 38, "sigma2_fixed": 0.01},
        {"P": 24, "m": 4, "n": 38, "sigma2_fixed": 0.1},
        {"P": 20, "m": 4, "n": 38, "sigma2_fixed": 0.20},
        {"P": 24, "m": 4, "n": 38, "sigma2_fixed": 0.3},
        {"P": 20, "m": 4, "n": 38, "sigma2_fixed": 0.4},
        {"P": 16, "m": 4, "n": 38, "sigma2_fixed": 0.5},
        {"P": 24, "m": 4, "n": 38, "sigma2_fixed": 0.6},
        {"P": 16, "m": 4, "n": 38, "sigma2_fixed": 0.7},
        {"P": 24, "m": 4, "n": 38, "sigma2_fixed": 0.8},
        {"P": 20, "m": 4, "n": 38, "sigma2_fixed": 0.9},

        # eta = 3.5
        {"P": 16, "m": 4, "n": 45, "sigma2_fixed": 0.01},
        {"P": 24, "m": 4, "n": 45, "sigma2_fixed": 0.1},
        {"P": 20, "m": 4, "n": 45, "sigma2_fixed": 0.2},
        {"P": 24, "m": 4, "n": 45, "sigma2_fixed": 0.3},
        {"P": 20, "m": 4, "n": 45, "sigma2_fixed": 0.4},
        {"P": 16, "m": 4, "n": 45, "sigma2_fixed": 0.5},
        {"P": 24, "m": 4, "n": 45, "sigma2_fixed": 0.6},
        {"P": 16, "m": 4, "n": 45, "sigma2_fixed": 0.7},
        {"P": 24, "m": 4, "n": 45, "sigma2_fixed": 0.8},
        {"P": 20, "m": 4, "n": 45, "sigma2_fixed": 0.9},

        # eta = 3.75
        {"P": 16, "m": 4, "n": 52, "sigma2_fixed": 0.01},
        {"P": 24, "m": 4, "n": 52, "sigma2_fixed": 0.1},
        {"P": 20, "m": 4, "n": 52, "sigma2_fixed": 0.2},
        {"P": 24, "m": 4, "n": 52, "sigma2_fixed": 0.3},
        {"P": 20, "m": 4, "n": 52, "sigma2_fixed": 0.4},
        {"P": 16, "m": 4, "n": 52, "sigma2_fixed": 0.5},
        {"P": 24, "m": 4, "n": 52, "sigma2_fixed": 0.6},
        {"P": 16, "m": 4, "n": 52, "sigma2_fixed": 0.7},
        {"P": 24, "m": 4, "n": 52, "sigma2_fixed": 0.8},
        {"P": 20, "m": 4, "n": 52, "sigma2_fixed": 0.9},

        # eta = 4
        {"P": 18, "m": 3, "n": 45, "sigma2_fixed": 0.01},
        {"P": 18, "m": 3, "n": 45, "sigma2_fixed": 0.1},
        {"P": 18, "m": 3, "n": 45, "sigma2_fixed": 0.2},
        {"P": 18, "m": 3, "n": 45, "sigma2_fixed": 0.3},
        {"P": 18, "m": 3, "n": 45, "sigma2_fixed": 0.4},
        {"P": 18, "m": 3, "n": 45, "sigma2_fixed": 0.5},
        {"P": 18, "m": 3, "n": 45, "sigma2_fixed": 0.6},
        {"P": 18, "m": 3, "n": 45, "sigma2_fixed": 0.7},
        {"P": 18, "m": 3, "n": 45, "sigma2_fixed": 0.8},
        {"P": 18, "m": 3, "n": 45, "sigma2_fixed": 0.9},
        {"P": 24, "m": 4, "n": 60, "sigma2_fixed": 0.01},
        {"P": 24, "m": 4, "n": 60, "sigma2_fixed": 0.1},
        {"P": 24, "m": 4, "n": 60, "sigma2_fixed": 0.2},
        {"P": 24, "m": 4, "n": 60, "sigma2_fixed": 0.3},
        {"P": 24, "m": 4, "n": 60, "sigma2_fixed": 0.4},
        {"P": 24, "m": 4, "n": 60, "sigma2_fixed": 0.5},
        {"P": 24, "m": 4, "n": 60, "sigma2_fixed": 0.6},
        {"P": 24, "m": 4, "n": 60, "sigma2_fixed": 0.7},
        {"P": 24, "m": 4, "n": 60, "sigma2_fixed": 0.8},
        {"P": 24, "m": 4, "n": 60, "sigma2_fixed": 0.9},
        {"P": 30, "m": 5, "n": 75, "sigma2_fixed": 0.01},
        {"P": 30, "m": 5, "n": 75, "sigma2_fixed": 0.1},
        {"P": 30, "m": 5, "n": 75, "sigma2_fixed": 0.2},
        {"P": 30, "m": 5, "n": 75, "sigma2_fixed": 0.3},
        {"P": 30, "m": 5, "n": 75, "sigma2_fixed": 0.4},
        {"P": 30, "m": 5, "n": 75, "sigma2_fixed": 0.5},
        {"P": 30, "m": 5, "n": 75, "sigma2_fixed": 0.6},
        {"P": 30, "m": 5, "n": 75, "sigma2_fixed": 0.7},
        {"P": 30, "m": 5, "n": 75, "sigma2_fixed": 0.8},
        {"P": 30, "m": 5, "n": 75, "sigma2_fixed": 0.9},

        # eta = 4.25
        {"P": 16, "m": 4, "n": 68, "sigma2_fixed": 0.01},
        {"P": 24, "m": 4, "n": 68, "sigma2_fixed": 0.1},
        {"P": 20, "m": 4, "n": 68, "sigma2_fixed": 0.2},
        {"P": 24, "m": 4, "n": 68, "sigma2_fixed": 0.3},
        {"P": 20, "m": 4, "n": 68, "sigma2_fixed": 0.4},
        {"P": 16, "m": 4, "n": 68, "sigma2_fixed": 0.5},
        {"P": 24, "m": 4, "n": 68, "sigma2_fixed": 0.6},
        {"P": 16, "m": 4, "n": 68, "sigma2_fixed": 0.7},
        {"P": 24, "m": 4, "n": 68, "sigma2_fixed": 0.8},
        {"P": 20, "m": 4, "n": 68, "sigma2_fixed": 0.9},

        # eta = 4.5
        {"P": 16, "m": 4, "n": 77, "sigma2_fixed": 0.01},
        {"P": 24, "m": 4, "n": 77, "sigma2_fixed": 0.1},
        {"P": 20, "m": 4, "n": 77, "sigma2_fixed": 0.2},
        {"P": 24, "m": 4, "n": 77, "sigma2_fixed": 0.3},
        {"P": 20, "m": 4, "n": 77, "sigma2_fixed": 0.4},
        {"P": 16, "m": 4, "n": 77, "sigma2_fixed": 0.5},
        {"P": 24, "m": 4, "n": 77, "sigma2_fixed": 0.6},
        {"P": 16, "m": 4, "n": 77, "sigma2_fixed": 0.7},
        {"P": 24, "m": 4, "n": 77, "sigma2_fixed": 0.8},
        {"P": 20, "m": 4, "n": 77, "sigma2_fixed": 0.9},

        # eta = 4.75
        {"P": 16, "m": 4, "n": 86, "sigma2_fixed": 0.01},
        {"P": 24, "m": 4, "n": 86, "sigma2_fixed": 0.1},
        {"P": 20, "m": 4, "n": 86, "sigma2_fixed": 0.2},
        {"P": 24, "m": 4, "n": 86, "sigma2_fixed": 0.3},
        {"P": 20, "m": 4, "n": 86, "sigma2_fixed": 0.4},
        {"P": 16, "m": 4, "n": 86, "sigma2_fixed": 0.5},
        {"P": 24, "m": 4, "n": 86, "sigma2_fixed": 0.6},
        {"P": 16, "m": 4, "n": 86, "sigma2_fixed": 0.7},
        {"P": 24, "m": 4, "n": 86, "sigma2_fixed": 0.8},
        {"P": 20, "m": 4, "n": 86, "sigma2_fixed": 0.9},

        # eta = 5
        {"P": 21, "m": 3, "n": 72, "sigma2_fixed": 0.01},
        {"P": 21, "m": 3, "n": 72, "sigma2_fixed": 0.1},
        {"P": 21, "m": 3, "n": 72, "sigma2_fixed": 0.2},
        {"P": 21, "m": 3, "n": 72, "sigma2_fixed": 0.3},
        {"P": 21, "m": 3, "n": 72, "sigma2_fixed": 0.4},
        {"P": 21, "m": 3, "n": 72, "sigma2_fixed": 0.5},
        {"P": 21, "m": 3, "n": 72, "sigma2_fixed": 0.6},
        {"P": 21, "m": 3, "n": 72, "sigma2_fixed": 0.7},
        {"P": 21, "m": 3, "n": 72, "sigma2_fixed": 0.8},
        {"P": 21, "m": 3, "n": 72, "sigma2_fixed": 0.9},
        {"P": 28, "m": 4, "n": 96, "sigma2_fixed": 0.01},
        {"P": 28, "m": 4, "n": 96, "sigma2_fixed": 0.1},
        {"P": 28, "m": 4, "n": 96, "sigma2_fixed": 0.2},
        {"P": 28, "m": 4, "n": 96, "sigma2_fixed": 0.3},
        {"P": 28, "m": 4, "n": 96, "sigma2_fixed": 0.4},
        {"P": 28, "m": 4, "n": 96, "sigma2_fixed": 0.5},
        {"P": 28, "m": 4, "n": 96, "sigma2_fixed": 0.6},
        {"P": 28, "m": 4, "n": 96, "sigma2_fixed": 0.7},
        {"P": 28, "m": 4, "n": 96, "sigma2_fixed": 0.8},
        {"P": 28, "m": 4, "n": 96, "sigma2_fixed": 0.9},
        {"P": 35, "m": 5, "n": 120, "sigma2_fixed": 0.01},
        {"P": 35, "m": 5, "n": 120, "sigma2_fixed": 0.1},
        {"P": 35, "m": 5, "n": 120, "sigma2_fixed": 0.2},
        {"P": 35, "m": 5, "n": 120, "sigma2_fixed": 0.3},
        {"P": 35, "m": 5, "n": 120, "sigma2_fixed": 0.4},
        {"P": 35, "m": 5, "n": 120, "sigma2_fixed": 0.5},
        {"P": 35, "m": 5, "n": 120, "sigma2_fixed": 0.6},
        {"P": 35, "m": 5, "n": 120, "sigma2_fixed": 0.7},
        {"P": 35, "m": 5, "n": 120, "sigma2_fixed": 0.8},
        {"P": 35, "m": 5, "n": 120, "sigma2_fixed": 0.9},
    ]

    chi1 = chi2 = 0.0
    tolerance = 1e-7

    for i, params in enumerate(param_sets, 1):
        P, m, n = params["P"], params["m"], params["n"]
        sigma2_fixed = params["sigma2_fixed"]
            
        # Search parameters
        N1_start = P * m * int((1 + n / m) ** 0.5)
        D = P * m + n
        N1_max = P * (n + m)

        try:
            # ===== Phase 1: N search =====
            N1_final, N2 = phase1_search(
                N1_start=N1_start, sigma2=sigma2_fixed,
                P=P, n=n, m=m, chi1=chi1, chi2=chi2, D=D, N1_max=N1_max
            )

            # ===== Phase 2: sigma search =====
            sigma1 = N2*sigma2_fixed/N1_final
            tolerance = 1e-7      # for |H1-H2|

            sig1 = phase2_binary_search(
                N1=N1_final, N2=N2,
                sigma1=sigma1, sigma2=sigma2_fixed,
            P=P, n=n, m=m, chi1=chi1, chi2=chi2, D=D, tolerance=tolerance
            )

            sigma2 = sigma2_fixed * sig1 / sigma1
            # ==== Getting final profiles ====
            z, phi1, phi2 = get_final_profiles(
            N1=N1_final, N2=N2, sigma1=sig1, sigma2=sigma2,
            P=P, n=n, m=m, chi1=chi1, chi2=chi2, D=D
            )

            # ===== Getting results =====
            H1, H2 = h_calc(phi1, phi2, z)
            name = f"P_{P}_m_{m}_n_{n}_sig1_{round(sigma1, 3)}_N2_{N2}_sig2_{round(sigma2, 3)}"
            save_profiles(z, phi1, phi2, filename=f"profiles_data/profiles_{name}.txt")
            data_save(P, n, m, N1_final, sigma1, N2, sigma2, H1, H2)

            # ===== Plotting =====
            plt.figure(figsize=(8, 6))
            plt.plot(z, phi1, label="$Linear~pol$", color='blue')
            plt.plot(z, phi2, label="$Comb~pol$", color='red')
            plt.plot(z, phi1+phi2, '--', color='black')
            plt.xlabel("z", fontsize=14)
            plt.ylabel(r"$\varphi(z)$", fontsize=14)
            plt.legend(fontsize=14, frameon=False)
            plt.tight_layout()
            plt.title(f"$P={P},~n={n},~m={m},~N_1={N1_final},~\sigma_1={round(sigma1, 3)},~N_2={N2},~\sigma_2={round(sigma2, 3)},~H_1={round(H1, 3)},~H_2={round(H2, 3)}$")
            plt.savefig(f"figures/profiles_{name}.png", dpi=300, bbox_inches='tight')
            # plt.show()

        except Exception as e:
            print(f"System {i} FAILED: {type(e).__name__}: {e}")
            with open("failed_systems.txt", "a", encoding="utf-8") as f:
                f.write(f"P={P}, m={m}, n={n}, sigma2={sigma2_fixed} - {type(e).__name__}: {e}\n")
            continue
    
    print("Сalculation completed!")
    print(f"Results saved to: all_data.txt")
    print(f"Profiles saved to: profiles_*.txt and profiles_*.png")