# ML-Based Human Activity Recognition

![Six activities recorded with a phone](dataset-cover.png)

Recognises six activities from phone motion sensors: `wlk` walking, `jog` jogging, `ups` upstairs, `dws` downstairs, `sit` sitting, `std` standing.

- **Phase 1:** a model trained on MotionSense (24 people, one phone).
- **Phase 2:** [cross-device models](#cross-device-models) trained on 49 people and 3 phones, tested on our own team's phones and then adapted to them.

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
| `harmonise.py` | Same processing for every phone. The Phase 2 models need it; `har.py` applies it for them |
| `artifacts/` | Saved models (see Phase 2 below) |
| `RECORDING_GUIDE.md` | How to record your data |

## Links
| What | Where |
|---|---|
| Saved models | [Hugging Face: ml-motionsense/ml-motionsense-har](https://huggingface.co/ml-motionsense/ml-motionsense-har) |
| Phase 2 notebook (main) | [Kaggle: har-phase2-cross-device](https://www.kaggle.com/code/mohossameldeen/har-phase2-cross-device) |
| The same experiment as a script | [Kaggle: har-phase2-repo-run](https://www.kaggle.com/code/mohossameldeen/har-phase2-repo-run) |
| Check of the added session 2 files | [Kaggle: har-phase2-check](https://www.kaggle.com/code/mohossameldeen/har-phase2-check) |
| Dataset exploration | [Kaggle: har-phase2-probe](https://www.kaggle.com/code/mohossameldeen/har-phase2-probe) |
| How Team 4 was added to the dataset | [Kaggle: har-phase2-merge](https://www.kaggle.com/code/mohossameldeen/har-phase2-merge) and [har-phase2-merge2](https://www.kaggle.com/code/mohossameldeen/har-phase2-merge2) (a record of how it was done; the team data has since moved, so they stop with an error) |
| Training dataset (public people only) | [Kaggle: har-balanced-cross-device](https://www.kaggle.com/datasets/mohamedhashadd/har-balanced-cross-device) |
| All team recordings and the frozen Phase 1 model (CC BY 4.0) | [Kaggle: har-phase2-staging](https://www.kaggle.com/datasets/mohossameldeen/har-phase2-staging) |
| MotionSense | [Kaggle: motionsense-dataset](https://www.kaggle.com/datasets/malekzadeh/motionsense-dataset) |

## Cross-device models
Trained on **49 people and 3 phones** instead of 24 people and one phone, to handle people and phones they have not seen. On average they score higher (table below).
Each phone and activity has the same number of windows (11,340 in total), the same number as the MotionSense-only set they are compared with.

| Phones | People | Source |
|---|---|---|
| iPhone 6s | 24 | MotionSense |
| Galaxy S2 | 10 | Shoaib |
| Galaxy S4 | 15 | RealWorld |

| Macro-F1 (Extra Trees) | Trained on MotionSense only | Trained on cross-device data |
|---|---|---|
| New people from the public datasets (5 folds by person) | 0.886 | **0.918** |
| Our four team members, five phones | 0.720 | **0.769** |

Both columns use the same signal processing (`harmonise.py`). A person is never in both training and test.

The files are `phase2_cross_device`, and three versions that also learned from our team: `phase2_adapted_all_team` (Extra Trees), `phase2_adapted_all_team_svm` and `phase2_adapted_all_team_xgboost`.
They are in `artifacts/` and on [Hugging Face](https://huggingface.co/ml-motionsense/ml-motionsense-har). All scores are in the next section.

**All 36 models we compared** (six model types on six training sets, including one trained on 76 people) are on [Hugging Face](https://huggingface.co/ml-motionsense/ml-motionsense-har#all-36-models) with their scores. This repo keeps only the five main ones.

## Phase 2 models and Kaggle
Sections 7 and 8 of the notebook run on Kaggle, so the data does not have to be downloaded.

| Kaggle input to attach | What it is |
|---|---|
| [`mohamedhashadd/har-balanced-cross-device`](https://www.kaggle.com/datasets/mohamedhashadd/har-balanced-cross-device) (version 8) | Cross-device training sets, 76 people from public datasets |
| [`malekzadeh/motionsense-dataset`](https://www.kaggle.com/datasets/malekzadeh/motionsense-dataset) | MotionSense |
| [`mohossameldeen/har-phase2-staging`](https://www.kaggle.com/datasets/mohossameldeen/har-phase2-staging) | All team windows and original recordings, frozen Phase 1 model, `har.py` |

The executed run is [`mohossameldeen/har-phase2-cross-device`](https://www.kaggle.com/code/mohossameldeen/har-phase2-cross-device) (about 10 minutes, no GPU). Turn internet on: it installs scikit-learn 1.10.0.

| Model in `artifacts/` | Trained on | Macro-F1 on unseen team members | Without the 13 doubtful files |
|---|---|---|---|
| `phase1_model` | MotionSense | 0.679 | 0.701 |
| `phase2_cross_device` | 49 people, 3 phones | 0.769 | 0.816 |
| `phase2_adapted_all_team` | the same + our four team members | 0.789 * | 0.839 * |
| `phase2_adapted_all_team_svm` | the same + our four team members | 0.805 * | 0.833 * |
| `phase2_adapted_all_team_xgboost` | the same + our four team members | 0.821 * | 0.848 * |

\* Measured with one person left out each time. The saved files include all four, so they cannot be tested on the team again.

**XGBoost is our chosen adapted model** (`phase2_adapted_all_team_xgboost`). On validation (public people only) it is almost level with the SVM, 0.919 and 0.923. Trained on cross-device data plus our team, it is the highest of all six models on our own recordings, and its file is the smallest and fastest.
It was added after the other models had been tested, with settings fixed in advance, and we chose it after seeing these scores (the first choice, by validation alone, was the SVM). So 0.821 may be slightly too high, and its lead on four people is too small to be proof.

The last column repeats the test without 13 of our session 2 files that do not look like phone recordings (for the adapted models they are left out of training too). Every model scores higher, and the Phase 1 training set is still the lowest. The order of the adapted models changes, but all six model types are then within 0.02 of each other. Section 7.4 of the notebook has all 36 scores.

The notebook explains the doubtful and copied recordings in the team data. The same models are on [Hugging Face](https://huggingface.co/ml-motionsense/ml-motionsense-har).

## Steps
1. **Setup:** `pip install -r requirements.txt`. Put MotionSense's `A_DeviceMotion_data` folder inside `MotionSense/`.
2. **Phase 1 (sections 1–5):** expect 360 recordings from 24 participants, 21,539 windows of shape (128, 12), 52 features.
3. **Record and convert:** follow `RECORDING_GUIDE.md`, then
   `python convert_sensorlogger.py recordings/* --out converted/` and check `converted/conversion_report.csv`.
4. **Phase 2 (sections 6–7):** test the frozen model on your recordings first, then adapt. Both models are compared
   on the same reserved participants. Section 7 runs on Kaggle.
5. **Submit (section 8):** record model size and time per window, and check the saved model runs from a fresh process:
   `python har.py artifacts/phase2_adapted_all_team_xgboost.joblib converted results/check.csv` (add `--proba` for probabilities).
   Keep your submitted model and results unchanged so you can compare against them later.
6. **Demo Day (section 9):** bring your working pipeline and be ready to apply the instructions announced during the session.

Classical ML only. AI help is allowed if you disclose it and check the results. The converter was checked on a real Android
recording (Sensor Logger 1.70); check your first iPhone recording carefully.
