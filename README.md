# ATA-001 Thermal Simulation & Vent Sizing

I was working on our ATA transwing UAV project and realized we needed to check whether our battery and ESC actually need cooling, and if they do, how big a vent we should cut without adding too much drag. So I built this Python script to calculate it.

It simulates a full 19 minute mission (2 min hover, 15 min cruise, 2 min landing) for the inner nacelle (N1) and compares a sealed cavity against different vent sizes.

## What it does

* **Models the flight:** Calculates air properties, wing drag, prop wash, and motor/ESC/battery heat loads for hover, cruise, and landing.

* **Quick check (Step 1):** Runs a simple 3-node lumped ODE to get a fast sanity check on peak temperatures and steady-state limits.

* **2D simulation (Step 2):** Splits a cross-section of the nacelle into a 2D grid (`55 x 16`) to see where heat actually builds up around the motor, mount, ESC, and battery.

* **Vent sweep:** Tests vent sizes from `0.00` to `3.00 cm²` and checks the trade-off between cooling the ESC and adding cruise drag (keeping drag under 5% and the cutout under 10% of the side wall).

* **Uncertainty check:** Shifts 10 uncertain inputs (outside temp, weight, resistance, airflow, etc.) to see how reliable the results are instead of just trusting one exact number.

## Baseline hardware

* **Motor (E1):** EMAX ECO II 2807 KV1300 (N52 magnet limit: 80 °C)

* **Mount:** CF-PLA (softening limit: 55 °C)

* **ESC (E3):** Holybro Tekko32 F4 45A (PLA shell limit: 55 °C)

* **Battery (E6):** 2× Molicel P45B per nacelle (max discharge: 60 °C)

* **Propeller:** Gemfan 7042-2

* **Baseline:** 20 °C ambient, sea level, 2.0 kg AUW

## How to run

Install the required libraries:

```
pip install numpy scipy matplotlib sympy

```

Then run the script:

```
python thermal_sim.py

```

You can tweak weather, weight, mission times, vent sizes, and safety margins in the `CONFIG` dictionary at the top of the file. Running it prints a summary table to the terminal and saves `uav_thermal_dashboard.png`.

## What I found (20 °C, sea level)

* **Best vent size:** `3.00 cm²` (cuts 8.3% of one neck side wall and adds 4.3% cruise drag).

* **ESC (E3):** Drops from **75.4 °C** (sealed) down to **37.6 ± 5.1 °C** with the vent. Good enough to pass.

* **Battery (E6):** Stays cool at **27.7 ± 1.9 °C** either way. Doesn't really need extra cooling.

* **Motor (E1) & CF-PLA mount:** Still hit **89.1 ± 8.8 °C** and **68.8 ± 6.4 °C** during the 2-minute landing hover. Since the vent sits behind the motor inside the ESC neck, it doesn't help cool the front. Switching the mount to something that handles heat better (like G10, aluminum, or PA-CF) and getting more air over the motor itself is the next step.

## Files

* `thermal_sim.py` - the simulation script

* `uav_thermal_dashboard.png` - generated plots from the latest run

* `README.md` — this file
