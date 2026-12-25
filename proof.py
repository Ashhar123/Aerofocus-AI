import glob
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

bundle = joblib.load("aerofocus_model.joblib")
bench_df = bundle["benchmark_df"]
y_test = bundle["y_test"]
y_pred = bundle["y_pred"]
focus_model = bundle["focus_model"]

print("\n=== 1. ALGORITHM BENCHMARK TABLE (UNSEEN CLASSROOM RUNS) ===")
print(bench_df.to_string(index=False))

print("\n=== 2. FEATURE ABLATION PROOF ===")
print(f"Without CO2 Slope (Raw ppm only): MAE = {bundle['ablation_mae_no_rate']:.2f} sec")
print(f"With CO2 Slope (dC/dt feature)  : MAE = {bundle['mae']:.2f} sec")
print(f"Error Reduction                 : {bundle['ablation_mae_no_rate'] - bundle['mae']:.2f} sec")

# Build 3-panel visual proof for your poster / second laptop tab
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

# Panel 1: Algorithm Comparison (MAE in Seconds - Lower is Better)
colors = ["#95a5a6", "#95a5a6", "#95a5a6", "#1f77b4"]
bars = axes[0].barh(bench_df["Model"], bench_df["MAE_sec"], color=colors)
axes[0].set_xlabel("Mean Absolute Error (Seconds) [Lower = Better]")
axes[0].set_title("1. Model Selection Benchmark")
axes[0].invert_yaxis()
for bar in bars:
    w = bar.get_width()
    axes[0].text(w + 1.0, bar.get_y() + bar.get_height() / 2, f"{w:.1f}s", va="center", fontweight="bold")

# Panel 2: Actual vs. Predicted Time-to-Brain-Fog
axes[1].scatter(y_test, y_pred, alpha=0.5, color="#1f77b4", edgecolors="none")
axes[1].plot([0, 900], [0, 900], "r--", linewidth=2, label="Ideal Fit (y = x)")
axes[1].set_xlabel("Actual Seconds to 1,200 ppm Breach")
axes[1].set_ylabel("Predicted Seconds to Breach")
axes[1].set_title(f"2. Trajectory Accuracy (R² = {bundle['r2']:.3f})")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# Panel 3: Kaggle-Trained Random Forest Cognitive Curve
co2_grid = np.linspace(400, 1800, 100)
X_curve = pd.DataFrame({
    "co2_ppm": co2_grid,
    "temp_c": np.full_like(co2_grid, 25.5),
    "humidity": np.full_like(co2_grid, 55.0),
})
focus_curve = focus_model.predict(X_curve)
axes[2].plot(co2_grid, focus_curve, color="#2ca02c", linewidth=3, label="Kaggle RF Model")
axes[2].axvline(1200, color="red", linestyle="--", label="1,200 ppm Threshold")
axes[2].set_xlabel("Indoor CO2 Concentration (ppm)")
axes[2].set_ylabel("Predicted Cognitive Focus (%)")
axes[2].set_title(f"3. Kaggle Focus Curve (R² = {bundle['focus_r2']:.3f})")
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("aerofocus_ml_proof.png", dpi=220)
print("\nSaved high-resolution chart to C:\\Aeroflow\\aerofocus_ml_proof.png")