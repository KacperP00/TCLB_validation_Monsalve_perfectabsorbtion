import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
import os
import sys
import pyvista as pv
import glob
import re

# --- KONFIGURACJA ---
VTK_FOLDER = "output/"
VTK_PREFIX = "monsalve_fine_VTK_P00_" 

SUMMARY_CSV = "v_0_001_finale.csv"
PLOT_DIR = "kp/final/011/wykresy_finale"

DEPTH_D = 40.0

# Konfiguracja wycinania paska
Y_INDEX_CUT = 125          # Środek kanału
X_RANGE_CUT = (20, 3760)   # Zakres analizy (omijamy wlot i rezonator)
HARD_MIN_ITER = 20000      # Odrzucamy początkowe iteracje (rozruch)

def load_from_vtk(folder, prefix, y_idx, x_range):
    """
    Wczytuje serię plików .vti, naprawia CellData->PointData, wycina pasek 
    i zwraca DataFrame identyczny formatem jak z CSV.
    """
    search_pattern = os.path.join(folder, f"*{prefix}*.vti")
    files = sorted(glob.glob(search_pattern))
    
    if not files:
        print(f"[VTK_Load] BŁĄD: Nie znaleziono plików w {search_pattern}")
        return None, None

    print(f"[VTK_Load] Znaleziono {len(files)} plików. Przetwarzanie...")
    
    data_rows = []
    iter_pattern = re.compile(r"(\d+)\.vti")

    for i, file_path in enumerate(files):
        match = iter_pattern.search(file_path)
        if not match: continue
        iteration = int(match.group(1))

        if iteration < HARD_MIN_ITER:
            continue

        try:
            mesh = pv.read(file_path)
            
            # --- NAPRAWA DANYCH (CellData -> PointData) ---
            if "Rho" not in mesh.point_data:
                if "Rho" in mesh.cell_data:
                    mesh = mesh.cell_data_to_point_data()
                else:
                    continue 
            # ----------------------------------------------

            dims = mesh.dimensions
            
            if y_idx >= dims[1]:
                print(f" [Ostrzeżenie] Plik {file_path} ma ny={dims[1]}, a żądasz y={y_idx}")
                continue

            rho_flat = mesh.point_data["Rho"]
            rho_3d = rho_flat.reshape(dims, order='F')
            
            x_start, x_end = x_range
            x_end = min(x_end, dims[0])
            
            rho_line = rho_3d[x_start:x_end, y_idx, 0]
            x_coords = np.arange(x_start, x_end)
            
            current_data = np.column_stack((
                np.full(len(x_coords), iteration),
                x_coords,
                rho_line
            ))
            data_rows.append(current_data)
            
            del mesh, rho_flat, rho_3d

        except Exception as e:
            print(f" [Błąd] Plik {file_path}: {e}")

        if i % 50 == 0:
            print(f"   ... wczytano {i}/{len(files)}", end='\r')
            
    print("\n[VTK_Load] Scalanie danych...")

    if not data_rows:
        return None, None
        
    all_data = np.vstack(data_rows)
    df = pd.DataFrame(all_data, columns=['Iteration', 'X', 'Rho'])
    df = df.sort_values(by=['Iteration', 'X'])
    
    unique_iters = df['Iteration'].unique()
    unique_iters.sort()
    
    if len(unique_iters) < 2:
        return df, 1.0
        
    dt_detected = float(unique_iters[1] - unique_iters[0])
    print(f"[VTK_Load] Gotowe. Wierszy: {len(df)}. Wykryte dt: {dt_detected}")
    
    return df, dt_detected

def get_wave_period(df, min_iter, dt):
    """Wykrywa okres fali metodą FFT."""
    x_probes = sorted(df['X'].unique())
    probe_x = x_probes[10] 
    
    data_probe = df[df['X'] == probe_x].sort_values(by='Iteration')
    data_probe = data_probe[data_probe['Iteration'] > min_iter]
    
    if len(data_probe) < 20: return None, None

    y = data_probe['Rho'].values
    if np.std(y) == 0: return None, None 
    
    y = y - np.mean(y)
    
    freq = np.fft.fftfreq(len(y), d=dt)
    spectrum = np.abs(np.fft.fft(y))
    
    pos_mask = freq > 0
    if not np.any(spectrum[pos_mask] > 0): return None, None

    dominant_idx = np.argmax(spectrum[pos_mask])
    f_dominant = freq[pos_mask][dominant_idx]
    
    if f_dominant == 0: return None, None
    return 2 * np.pi * f_dominant, 1.0 / f_dominant

def temporal_transform(df, omega, min_iter, max_iter, dt):
    """Całka Fouriera (czas -> amplituda zespolona)."""
    unique_xs = sorted(df['X'].unique())
    x_coords = []
    complex_amps = []
    mean_levels = []

    df_window = df[(df['Iteration'] >= min_iter) & (df['Iteration'] <= max_iter)]

    for x in unique_xs:
        subset = df_window[df_window['X'] == x]
        if subset.empty: continue
            
        t = subset['Iteration'].values
        eta = subset['Rho'].values
        
        current_mean = np.mean(eta)
        mean_levels.append(current_mean)
        
        eta_centered = eta - current_mean
        t_f = t[-1] - t[0]
        if t_f == 0: continue

        integral = np.sum(eta_centered * np.exp(1j * omega * t)) * dt
        coeff = (integral / t_f) * 2.0 
        
        x_coords.append(x)
        complex_amps.append(coeff)
        
    global_mean_level = np.mean(mean_levels) if mean_levels else 0
    return np.array(x_coords), np.array(complex_amps), global_mean_level

def residuals(params, x, eta_obs):
    """
    Model z ZESPOLONYM k (k = kr + i*ki).
    """
    ReA, ImA, ReB, ImB, kr, ki = params
    
    A = ReA + 1j * ImA
    B = ReB + 1j * ImB
    k_complex = kr + 1j * ki
    
    model = A * np.exp(1j * k_complex * x) + B * np.exp(-1j * k_complex * x)
    
    diff = model - eta_obs
    return np.concatenate([diff.real, diff.imag])

def append_summary(data_dict):
    """Zapisuje wyniki do CSV."""
    os.makedirs(os.path.dirname(os.path.abspath(SUMMARY_CSV)) or ".", exist_ok=True)
    file_exists = os.path.isfile(SUMMARY_CSV)
    df = pd.DataFrame([data_dict])
    df.to_csv(SUMMARY_CSV, mode='a', header=not file_exists, index=False)

def run(kd):
    print(f"\n--- [R_fin_VTK_Complex] Analiza dla kd={kd:.4f} ---")
    
    df, dt = load_from_vtk(VTK_FOLDER, VTK_PREFIX, Y_INDEX_CUT, X_RANGE_CUT)
    
    if df is None:
        append_summary({"kd": kd, "Status": "REJECTED_NO_DATA"})
        return

    omega, period = get_wave_period(df, HARD_MIN_ITER, dt)
    
    if period is None:
        print("[Analiza] Błąd: Nie wykryto okresu fali.")
        append_summary({"kd": kd, "Status": "ERROR_PERIOD_DETECTION"})
        return

    last_iter = df['Iteration'].max()
    window_len = 20 * period
    start_iter = max(HARD_MIN_ITER, last_iter - window_len)
    
    if start_iter >= last_iter:
        print("[Analiza] Błąd: Za mało danych.")
        append_summary({"kd": kd, "Status": "ERROR_SHORT_DATA"})
        return

    x_vals, eta_vals, mean_level = temporal_transform(df, omega, start_iter, last_iter, dt)
    
    if len(x_vals) < 5:
        print("[Analiza] Błąd: Za mało punktów X.")
        return

    # Fitowanie (MODEL ZESPOLONY)
    k_theory = kd / DEPTH_D
    
    bounds = ([-np.inf, -np.inf, -np.inf, -np.inf, k_theory * 0.8, 0.0], 
              [np.inf, np.inf, np.inf, np.inf, k_theory * 1.2, 0.1])
    
    amp = np.mean(np.abs(eta_vals))
    x0 = [amp, 0, 0, 0, k_theory, 0.0]
    
    try:
        res = least_squares(residuals, x0, args=(x_vals, eta_vals), bounds=bounds)
    except Exception as e:
        print(f"[Analiza] Błąd solvera: {e}")
        append_summary({"kd": kd, "Status": "ERROR_SOLVER"})
        return

    # Wyniki
    ReA, ImA, ReB, ImB, kr_fit, ki_fit = res.x
    A = ReA + 1j * ImA
    B = ReB + 1j * ImB
    k_complex_fit = kr_fit + 1j * ki_fit
    
    if abs(B) > abs(A):
        A, B = B, A
        print("[Info] Zamieniono A i B.")
    
    if abs(A) > 0:
        R_complex = B / A
        R_val = abs(R_complex)
        Phase_Shift = np.angle(R_complex)
    else:
        R_complex = 0j
        R_val = 0
        Phase_Shift = 0

    R2_val = R_val**2
    
    sse = np.sum(res.fun**2)
    vals_stacked = np.concatenate([eta_vals.real, eta_vals.imag])
    sst = np.sum((vals_stacked - np.mean(vals_stacked))**2)
    fit_quality = 1 - (sse / sst) if sst > 0 else 0
    rmse = np.sqrt(sse / (2 * len(x_vals)))

    swr = (1 + R_val) / (1 - R_val) if R_val < 1 else 999.9

    print(f"[Wynik] R^2 = {R2_val:.4f}, Fit = {fit_quality:.4f}, ki = {ki_fit:.2e}")

    # Zapis CSV
    results = {
        "kd": kd,
        "R": R_val,
        "R2": R2_val,
        "FitQuality": fit_quality,
        "RMSE": rmse,                
        "Phase_Shift_Rad": Phase_Shift, 
        "Amp_Inc": abs(A),           
        "Amp_Ref": abs(B),           
        "R_Re": R_complex.real,      
        "R_Im": R_complex.imag,
        "k_real": kr_fit,
        "k_imag": ki_fit,
        "SWR": swr,                  
        "Mean_Water_Level": mean_level, 
        "period": period,
        "Status": "OK"
    }
    
    append_summary(results)

    # --- ZAPIS WYKRESU (ZMODYFIKOWANY: Re i Im osobno) ---
    plot_filename = os.path.join(PLOT_DIR, f"fit_kd_{kd:.4f}_ReIm.png")
    os.makedirs(os.path.dirname(plot_filename), exist_ok=True)
    
    # Tworzymy wykres z dwoma panelami (podwykresami)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)
    
    # Obliczamy model (zespolony) dla wszystkich punktów X
    model_complex = A * np.exp(1j * k_complex_fit * x_vals) + B * np.exp(-1j * k_complex_fit * x_vals)
    
    # --- PANEL 1: Część Rzeczywista ---
    # Punkty z symulacji
    ax1.plot(x_vals, eta_vals.real, 'ko', label='Symulacja Re', alpha=0.4, markersize=3)
    # Linia modelu
    ax1.plot(x_vals, model_complex.real, 'r-', linewidth=1.5, label='Model Re')
    
    ax1.set_ylabel(r"$Re(\eta)$ [ampl]")
    ax1.set_title(f"Dopasowanie Re/Im dla kd={kd:.4f} ($FitQ={fit_quality:.4f}$)")
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    # --- PANEL 2: Część Urojona ---
    # Punkty z symulacji
    ax2.plot(x_vals, eta_vals.imag, 'bo', label='Symulacja Im', alpha=0.4, markersize=3)
    # Linia modelu
    ax2.plot(x_vals, model_complex.imag, 'r-', linewidth=1.5, label='Model Im')
    
    ax2.set_xlabel("X [lu]")
    ax2.set_ylabel(r"$Im(\eta)$ [ampl]")
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    # Dodatkowe info w rogu
    info_text = (f"R^2 = {R2_val:.4f}\n"
                 f"RMSE = {rmse:.4f}\n"
                 f"ki = {ki_fit:.2e}\n"
                 f"Phase = {Phase_Shift:.2f}")
    
    ax1.text(0.02, 0.95, info_text, transform=ax1.transAxes, 
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

    try:
        plt.tight_layout()
        plt.savefig(plot_filename)
        print(f"[Wykres] Zapisano: {plot_filename}")
    except Exception as e:
        print(f"[R_fin] Błąd zapisu wykresu: {e}")
        
    plt.close()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(float(sys.argv[1]))
    else:
        print("Użycie: python R_fin_vtk_complex.py <kd>")