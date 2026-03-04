import math
import os


def run(target_kd):
    # --- KONFIGURACJA PLIKU ---
    file_path = "kp/shallow_water/validation/monsalve/monsalve_wave.csv"

    # --- PARAMETRY SYMULACJI (LBM) ---
    H_sim = 100       # Głębokość 
    g_sim = 0.0002     # Grawitacja
    c_sim = math.sqrt(g_sim * H_sim) 

    # --- GEOMETRIA REZONATORA 
    d_resonator = 40.0

    period_calc = (2 * math.pi * d_resonator) / (c_sim * target_kd)
    period = int(round(period_calc)) 

    # --- WERYFIKACJA PARAMETRÓW ---
    Lambda = period * c_sim
    real_kd = (2 * math.pi * d_resonator) / (period * c_sim)
    amplitude = 0.1
    #Kontrola:
    print(f"--- KONFIGURACJA MONSALVE ---")
    print(f"Głębokość H={H_sim}, Grawitacja g={g_sim}")
    print(f"Prędkość fali c={c_sim:.5f}")
    print(f"Wymiar rezonatora d={d_resonator}")
    print("-" * 30)
    print(f"Celowane kd = {target_kd}")
    print(f"Wyliczony okres T = {period_calc:.2f}")
    print(f"PRZYJĘTY OKRES T = {period} iteracji")
    print(f"Rzeczywiste kd  = {real_kd:.5f}")
    print(f"Długość fali L  = {Lambda:.2f} lu")
    print(f"Amplituda  = {amplitude:.2f} lu")
    print("-" * 30)

    # --- GENEROWANIE SINUSA W PLIKU CSV ---
    total_iters = 290000   # Długość symulacji zgodna z XML

    print(f"Generowanie pliku: {file_path}...")

    with open(file_path, "w") as f:
        f.write("iter,cos\n")
        
        for i in range(total_iters + 1):
            # Wzór: A * cos(2*pi * t / T- pi/2)
            val = amplitude * math.cos(2 * math.pi * i / period - math.pi/2)
            f.write(f"{i},{val:.6f}\n")
