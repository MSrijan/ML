import tkinter as tk
from tkinter import ttk, messagebox
import os, sys
import pandas as pd
import joblib

BASE = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
model = joblib.load(os.path.join(BASE, "best_classification_model.joblib"))

ALL_FEATURES = [
    "battery_capacity_kwh", "vehicle_age_years",
    "energy_consumed_kwh", "charging_duration_hours", "charging_rate_kw",
    "state_of_charge_start",
    "distance_driven_since_last_charge_km", "temperature_c",
    "start_hour", "is_weekend", "start_month",
    "bat_x_soc_start", "energy_per_battery", "dur_x_rate",
    "vehicle_model", "charger_type", "user_type",
    "charging_station_location", "time_of_day",
]

DEFAULTS = {
    'battery_capacity_kwh': 75.0,  'vehicle_age_years': 4.0,
    'energy_consumed_kwh': 42.69,  'charging_duration_hours': 2.26,
    'charging_rate_kw': 25.6,      'state_of_charge_start': 48.24,
    'distance_driven_since_last_charge_km': 152.26, 'temperature_c': 14.63,
}

CAT_OPTIONS = {
    'vehicle_model':              ['BMW i3','Chevy Bolt','Hyundai Kona','Nissan Leaf','Tesla Model 3'],
    'charger_type':               ['DC Fast Charger','Level 1','Level 2'],
    'user_type':                  ['Casual Driver','Commuter','Long-Distance Traveler'],
    'charging_station_location':  ['Chicago','Houston','Los Angeles','New York','San Francisco'],
    'time_of_day':                ['Afternoon','Evening','Morning','Night'],
}

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("EV Charging - SoC Delta Predictor")
        self.resizable(False, False)
        self.configure(padx=20, pady=20)

        tk.Label(self, text="EV Charging SoC Delta Predictor",
                 font=("Helvetica", 16, "bold")).grid(
            row=0, column=0, columnspan=4, pady=(0, 15))

        self.entries, self.combos = {}, {}

        fields = [
            ("Battery Capacity (kWh)",    "battery_capacity_kwh"),
            ("Vehicle Age (years)",       "vehicle_age_years"),
            ("Energy Consumed (kWh)",     "energy_consumed_kwh"),
            ("Charging Duration (hrs)",   "charging_duration_hours"),
            ("Charging Rate (kW)",        "charging_rate_kw"),
            ("SoC Start (%)",             "state_of_charge_start"),
            ("Distance Since Charge (km)","distance_driven_since_last_charge_km"),
            ("Temperature (C)",           "temperature_c"),
            ("Start Hour (0-23)",         "start_hour"),
            ("Start Month (1-12)",        "start_month"),
        ]
        for i, (label, key) in enumerate(fields):
            tk.Label(self, text=label, anchor="w").grid(row=i+1, column=0, sticky="w", padx=(0,8), pady=2)
            e = tk.Entry(self, width=14)
            e.insert(0, str(DEFAULTS.get(key, 12 if key=="start_hour" else 6)))
            e.grid(row=i+1, column=1, pady=2, padx=(0,20))
            self.entries[key] = e
        self.is_weekend = tk.IntVar(value=0)
        tk.Checkbutton(self, text="Weekend?", variable=self.is_weekend).grid(
            row=len(fields)+1, column=0, columnspan=2, sticky="w", pady=4)

        cat_labels = {"vehicle_model":"Vehicle Model", "charger_type":"Charger Type",
                      "user_type":"User Type", "charging_station_location":"Station Location",
                      "time_of_day":"Time of Day"}
        for i, (key, opts) in enumerate(CAT_OPTIONS.items()):
            tk.Label(self, text=cat_labels[key], anchor="w").grid(row=i+1, column=2, sticky="w", padx=(0,8), pady=2)
            cb = ttk.Combobox(self, values=opts, state="readonly", width=20)
            cb.current(0)
            cb.grid(row=i+1, column=3, pady=2)
            self.combos[key] = cb

        tk.Button(self, text="Predict", font=("Helvetica", 13, "bold"),
                  command=self.predict, padx=20, pady=6).grid(
            row=len(fields)+2, column=0, columnspan=4, pady=(18,8))

        self.result_var = tk.StringVar()
        self.result_lbl = tk.Label(self, textvariable=self.result_var, font=("Helvetica", 14, "bold"))
        self.result_lbl.grid(row=len(fields)+3, column=0, columnspan=4, pady=(4,0))

        self.prob_var = tk.StringVar()
        tk.Label(self, textvariable=self.prob_var, font=("Helvetica", 11)).grid(
            row=len(fields)+4, column=0, columnspan=4, pady=(0,4))

    def predict(self):
        try:
            v = {k: float(e.get()) for k, e in self.entries.items()}
            v["is_weekend"] = self.is_weekend.get()
            v["bat_x_soc_start"]    = v["battery_capacity_kwh"] * v["state_of_charge_start"]
            v["energy_per_battery"] = v["energy_consumed_kwh"] / (v["battery_capacity_kwh"] + 0.01)
            v["dur_x_rate"]         = v["charging_duration_hours"] * v["charging_rate_kw"]
            for k, cb in self.combos.items():
                v[k] = cb.get()

            row = pd.DataFrame([v])[ALL_FEATURES]
            pred = model.predict(row)[0]
            self.result_var.set(f"Prediction:  {'HIGH SoC Delta' if pred==1 else 'LOW SoC Delta'}")
            self.result_lbl.config(fg="green" if pred==1 else "red")

            if hasattr(model, "predict_proba"):
                p = model.predict_proba(row)[0]
                self.prob_var.set(f"Low: {p[0]:.1%}   |   High: {p[1]:.1%}")
        except ValueError:
            messagebox.showwarning("Input Error", "Please enter valid numbers.")
        except Exception as e:
            messagebox.showerror("Error", str(e))

if __name__ == "__main__":
    App().mainloop()
