# Tools for a validation of numerical result using a benchmark

This directory contains the tools needed to run a series of **Monsalve shallow‑water** simulations using TCLB solver, generate forcing, execute the solver and post‑process the results.

---

## Files

### `monsalve.xml`
Base CLB config. Defines a 4003×250 channel with inlet, walls and 40‑cell resonator, gravity/nu/height parameters, and a `<CSV>` control that reads `monsalve_wave.csv` for inlet forcing. VTK output (Rho) is saved every 250 steps over 290 000 iterations.

### `monsalve_wave.py`
Generates the sinusoidal forcing CSV.
- Call `run(target_kd)`; computes LBM wave speed, period, actual kd and writes 290 000 rows `iter,cos`.
- Used by the XML as boundary condition at inlet.

### `R.py` 
Post‑processing of VTK output.
- Reads `.vti` files, slices centre strip into a DataFrame.
- Detects wave period (FFT) and performs temporal Fourier transform.
- Fits model with complex wavenumber \(k=kr+i\,ki\) using least_squares.
- Appends results (reflection, attenuation, SWR, etc.) to the designated .csv file and saves a plot.

### `automation.py`
The script was initally written by a friend and was only adjusted. Driver script for batch runs:
```python
import wave_monsalve as wmc   # monsalve_wave.py
import R as r                 # [R.py](http://_vscodecontentref_/0) or variant
import subprocess, time

for kd in arange(start, finish, step):
    wmc.run(kd)                       # regenerate inlet CSV
    subprocess.run(["CLB/sw/main", "./kp/.../monsalve.xml"])  # run solver
    r.run(kd)                         # analyse output
