# ML-Based Human Activity Recognition

Six activities from **MotionSense**: `wlk` walking, `jog` jogging, `ups` upstairs, `dws` downstairs, `sit` sitting, `std` standing.

- Dataset: [MotionSense on Kaggle](https://www.kaggle.com/datasets/malekzadeh/motionsense-dataset) · [original repository](https://github.com/mmalekzadeh/motion-sense)
- Recording app: Sensor Logger for [iPhone](https://apps.apple.com/app/id1531582925) · [Android](https://play.google.com/store/apps/details?id=com.kelvin.sensorapp)
- Submission: Sunday 27 December 2026, 4:00 PM · Demo Day Challenge: Monday 28 December 2026, 12:00–4:00 PM (Cairo time)

**Data and features**
- MotionSense is raw phone signals: 12 columns at 50 Hz, no ready-made features. (The 561 features you may see
  online belong to UCI HAR, a different dataset.)
- `convert_sensorlogger.py` puts your recordings in the same format: it aligns the sensor streams, filters them when
  needed for resampling, and converts the units.
- Windows and features are yours; the 52 baseline features are a starting point. Never edit a feature function after
  saving a model with it: add a new version (e.g. `my_features_v2`) to `FEATURE_SETS` in `har.py`.

| File | What it is |
|---|---|
| `starter_notebook.ipynb` | The project, step by step (sections 1–9) |
| `har.py` | Shared processing and model utilities: labels, loading, windows, features, saving, predictions, measurements |
| `convert_sensorlogger.py` | Sensor Logger export (zip or JSON) → MotionSense-format CSV |
| `RECORDING_GUIDE.md` | How to record your data |

## Steps
1. **Setup:** `pip install -r requirements.txt`. Put MotionSense's `A_DeviceMotion_data` folder inside `MotionSense/`.
2. **Phase 1 (sections 1–5):** expect 360 recordings from 24 participants, 21,539 windows of shape (128, 12), 52 features.
3. **Record and convert:** follow `RECORDING_GUIDE.md`, then
   `python convert_sensorlogger.py recordings/* --out converted/` and check `converted/conversion_report.csv`.
4. **Phase 2 (sections 6–7):** test the frozen model on your recordings first, then adapt. Both models are compared
   on the same reserved participants.
5. **Submit (section 8):** record model size and time per window, and check the saved model runs from a fresh process:
   `python har.py artifacts/adapted_model.joblib converted results/check.csv` (add `--proba` for probabilities).
   Keep your submitted model and results unchanged so you can compare against them later.
6. **Demo Day (section 9):** bring your working pipeline and be ready to apply the instructions announced during the session.

Classical ML only. AI help is allowed if you disclose it and check the results. The converter was checked on a real Android
recording (Sensor Logger 1.70); check your first iPhone recording carefully.
