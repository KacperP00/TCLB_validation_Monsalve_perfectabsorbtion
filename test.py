import subprocess
import wave_monsalve_copy as wmc
import new_R as r
import os 
import time, datetime
start_timer = time.time()

# --- KONFIGURACJA (UZUPEŁNIJ) ---
# Ścieżka do folderu, gdzie pojawia się plik (np. "./wyniki" lub "." dla bieżącego)
FOLDER_PATH = "output" 
# Stała nazwa pliku generowana przez subprocess (tę, którą chcesz zmienić)
#ORIGINAL_FILENAME = "monsalve_fine_Sampler_P00_00000000.csv" 
# --------------------------------

count = 0

start = 0.17
finish = 0.15
step = -0.005
kd = start

while kd >= finish:
    wmc.run(kd)
    subprocess.run(["CLB/sw/main", "./kp/shallow_water/validation/monsalve/monsalve_fine.xml"])
    r.run(kd)
    
    """old_file_path = os.path.join(FOLDER_PATH, ORIGINAL_FILENAME)
    
    new_filename = f"kd_{kd:.4f}.csv"
    new_file_path = os.path.join(FOLDER_PATH, new_filename)

    if os.path.exists(old_file_path):
        if os.path.exists(new_file_path):
            os.remove(new_file_path)
            
        os.rename(old_file_path, new_file_path)
        print(f"-> Zmieniono nazwę na: {new_filename}")
    else:
        print(f"BŁĄD: Nie znaleziono pliku '{ORIGINAL_FILENAME}' w folderze '{FOLDER_PATH}'")"""

    kd += step
    count += 1

print(f"Ilość pętli: {count}")
print(f"Czas trwania: {str(datetime.timedelta(seconds=int(time.time() - start_timer)))}")