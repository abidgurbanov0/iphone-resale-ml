"""
Generates a synthetic (mock) dataset of used iPhone resale listings.
Run: python data/generate_data.py
Output: data/iphone_resale_data.csv
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 1200

MODELS = {
    "iPhone 11": 700,
    "iPhone 12": 850,
    "iPhone 13": 950,
    "iPhone 14": 1100,
    "iPhone 15": 1350,
}
STORAGE_OPTIONS = [64, 128, 256, 512]
CONDITIONS = ["Poor", "Fair", "Good", "Excellent", "Like New"]
CONDITION_MULT = {"Poor": 0.55, "Fair": 0.70, "Good": 0.85, "Excellent": 0.95, "Like New": 1.05}

rows = []
for _ in range(N):
    model = np.random.choice(list(MODELS.keys()))
    base_price = MODELS[model]
    storage = np.random.choice(STORAGE_OPTIONS, p=[0.35, 0.35, 0.2, 0.1])
    storage_mult = {64: 0.9, 128: 1.0, 256: 1.15, 512: 1.35}[storage]

    age_months = int(np.clip(np.random.exponential(scale=14), 1, 60))
    battery_health = int(np.clip(100 - age_months * np.random.uniform(0.4, 0.9), 65, 100))
    condition = np.random.choice(CONDITIONS, p=[0.05, 0.15, 0.35, 0.30, 0.15])
    has_original_box = np.random.choice([1, 0], p=[0.4, 0.6])
    screen_cracked = np.random.choice([1, 0], p=[0.08, 0.92])
    unlocked = np.random.choice([1, 0], p=[0.7, 0.3])
    num_previous_owners = np.random.choice([1, 2, 3], p=[0.75, 0.2, 0.05])

    price = (
        base_price
        * storage_mult
        * CONDITION_MULT[condition]
        * (0.997 ** age_months)
        * (0.995 ** (100 - battery_health))
        * (1.05 if has_original_box else 1.0)
        * (0.65 if screen_cracked else 1.0)
        * (1.08 if unlocked else 1.0)
        * (0.97 ** (num_previous_owners - 1))
    )
    price = round(price * np.random.uniform(0.93, 1.07), 2)  # market noise

    rows.append(
        {
            "model": model,
            "storage_gb": storage,
            "age_months": age_months,
            "battery_health_pct": battery_health,
            "condition": condition,
            "has_original_box": has_original_box,
            "screen_cracked": screen_cracked,
            "unlocked": unlocked,
            "num_previous_owners": num_previous_owners,
            "price_usd": price,
        }
    )

df = pd.DataFrame(rows)

# Price bracket target for the classification task (imbalanced by design, like the original project)
bins = [0, 400, 600, 850, np.inf]
labels = ["Budget", "Mid-range", "Premium", "Flagship"]
df["price_bracket"] = pd.cut(df["price_usd"], bins=bins, labels=labels)

df.to_csv("data/iphone_resale_data.csv", index=False)
print(f"Wrote {len(df)} rows to data/iphone_resale_data.csv")
print(df["price_bracket"].value_counts())
