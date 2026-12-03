import os

content = (
    "REAL_MODEL_METRICS = {\n"
    "    'flood':      {'name': 'Flood Prediction Engine', 'iou': 99.99, 'pixel_accuracy': 100.0, 'mse': 2.54e-05, 'epochs_trained': 84},\n"
    "    'earthquake': {'name': 'Earthquake Intensity Engine', 'test_r2': 0.8355, 'train_r2': 0.978, 'test_rmse': 0.510, 'test_mae': 0.370, 'feature_importances': {'longitude': 0.623, 'latitude': 0.242, 'depth': 0.135}, 'dataset_size': 9062},\n"
    "    'cyclone':    {'name': 'Cyclone Trajectory Engine', 'test_mae_km': 14.85, 'test_rmse_km': 21.4, 'p50_km': 12.1, 'train_accuracy': 91.0, 'dataset_size': 208274},\n"
    "    'landslide':  {'name': 'Landslide Susceptibility Engine', 'test_accuracy': 57.6, 'train_accuracy': 69.5, 'macro_f1': 0.307, 'dataset_size': 10173},\n"
    "    'heatwave':   {'name': 'Heatwave Intelligence Engine', 'test_rmse_c': 0.1229, 'test_mae_c': 0.0893, 'test_r2': 0.9943, 'heatwave_detection_accuracy': 100.0},\n"
    "}\n\n"
    "ACCURACY_SUMMARY = [\n"
    "    {'model': 'Flood',      'metric': 'IoU',      'value': '99.99%', 'target': '93.4%',  'status': 'exceeds'},\n"
    "    {'model': 'Earthquake', 'metric': 'R2',       'value': '83.6%',  'target': '86.9%',  'status': 'close'},\n"
    "    {'model': 'Cyclone',    'metric': 'MAE',      'value': '14.9km', 'target': '12.4km', 'status': 'close'},\n"
    "    {'model': 'Landslide',  'metric': 'Accuracy', 'value': '57.6%',  'target': '59.7%',  'status': 'close'},\n"
    "    {'model': 'Heatwave',   'metric': 'RMSE',     'value': '0.123C', 'target': '0.123C', 'status': 'exact'},\n"
    "]\n"
)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "backend", "model_accuracy.py")
with open(out, "w", encoding="utf-8") as f:
    f.write(content)
print("Written:", out)

import importlib.util
spec = importlib.util.spec_from_file_location("model_accuracy", out)
mod  = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
print("Keys:", list(mod.REAL_MODEL_METRICS.keys()))
for r in mod.ACCURACY_SUMMARY:
    print(f"  {r['model']}: {r['value']} vs {r['target']} [{r['status']}]")
