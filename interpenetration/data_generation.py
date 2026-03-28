import numpy as np

from model import frame_model
from penetration import PenetrationAnalisys
from scipy.signal import savgol_filter
import matplotlib.pyplot as plt

def ndarray_encoder(obj):
    if isinstance(obj, np.ndarray):
        return {
            "__ndarray__": True,
            "data": obj.tobytes(),
            "dtype": str(obj.dtype),
            "shape": obj.shape,
        }
    return obj


if __name__ == "__main__":

    import matplotlib.pyplot as plt
    from scipy.interpolate import interp1d
    import numpy as np
    ps = 1.0
    tau1 = 0.0
    tau2 = 0.0
    tau_s = 0.0
    Ns = 1
    eta = 0.02
    nfree = 1000
    
    N1 = 210
    N2 = 210
    sigma1 = 0.1
    sigma2 = 0.2
    p1 = 1.0
    p2 = 1.0
    chi1 = 0.0
    chi2 = 0.0

    # D = 80
    
    # p = [D, N1, N2, sigma1, sigma2, p1, p2, ps, chi1, chi2, tau1, tau2, tau_s, Ns, eta, nfree]
    # pro = dip_frame(p)
    # z = pro[0] - 0.5
    # phi1 = pro[2]
    # phi2 = pro[3]
    
    distance = 107
    num = 21
    for D in range(distance, distance+1):
        frame = frame_model(N1, N2, sigma1, sigma2, chi1, chi2, D)
        z = frame.profile["layer"][1:-1] - 0.5
        phi1 = frame.profile["pol1"][1:-1]
        phi2 = frame.profile["pol2"][1:-1]
    
    z_new = np.linspace(0, D, 1000)
    PA = PenetrationAnalisys(z, phi1,  phi2)
    
    plt.plot(z/D, phi1, color = "red")
    plt.plot(z/D, phi2, color = "blue")
    plt.plot(z/D, PA.phi_m/2*(1-np.tanh((z-PA.z_m)/PA.delta1)), "--", color = "red")
    plt.plot(z/D, PA.phi_m/2*(1+np.tanh((z-PA.z_m)/PA.delta2)), "--", color = "blue")
    
    f1 = interp1d(z, phi1, kind="linear")
    f2 = interp1d(z, phi2, kind="linear")
    x = np.linspace(z.min(), z.max(), 10000)
    y1 = f1(x)
    y2 = f2(x)

    plt.fill_between(x/D, 
                    y2,
                    where=(x <= PA.z_m), color='blue', hatch='\\\\\\\\\\', alpha=0.3,)
    plt.fill_between(x/D, 
                    y1, 
                    where=(x >= PA.z_m), color='red',   hatch='/////', alpha=0.3,)
    plt.annotate(r'$\Sigma_1$', 
                xy=(0.375, 0.05),         
                xytext=(0.45, 0.3), 
                arrowprops=dict(facecolor='black',  arrowstyle='->'),
                fontsize=22)
    plt.annotate(r'$\Sigma_2$', 
                xy=(0.355, 0.05),       
                xytext=(0.225, 0.3), 
                arrowprops=dict(facecolor='black',  arrowstyle='->'),
                fontsize=22)
      
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    plt.xlim(0.0, 1)

    max_val = max(np.max(phi1), np.max(phi2))
    plt.ylim(0.0, max_val * 1.05) 
    plt.xlabel(f'$z/D$', fontsize=22)
    plt.text(0.6, 0.2, f'$System~({num})$', fontsize=18)
    plt.text(0.6, 0.13, f'$\\varphi_m \\approx {round(PA.phi_m,2)}$', fontsize=18)
    plt.text(-0.18, max_val*1.01, r'$\varphi_1$', color="red", fontsize=22)
    plt.text(1.02, max_val*1.01, r'$\varphi_2$', color="blue", fontsize=22)
    print(PA.phi_m)
    # plt.show()
    plt.savefig(f"profile_plots\{num}.png", dpi=150, bbox_inches="tight")
