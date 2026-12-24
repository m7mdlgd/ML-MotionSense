# Recording guide

## App and settings
Install **Sensor Logger**: [iPhone](https://apps.apple.com/app/id1531582925) · [Android](https://play.google.com/store/apps/details?id=com.kelvin.sensorapp)

| Setting | Value |
|---|---|
| Sensors ON | Accelerometer, Gravity, Gyroscope, Orientation (other motion sensors are ignored) |
| Sensors OFF | Location, camera, microphone |
| Sampling rate | 50 Hz or higher (100 Hz is fine) |
| Export | Zipped CSV or JSON |

Before recording day, make one short test recording and run the converter on it. Very cheap Android phones
sometimes have no gyroscope; if Gyroscope or Orientation shows no values, use another phone.

## Phone placement
Same for everyone, as in MotionSense: **right front trouser pocket, screen facing the leg, top of the phone pointing down.**

## One recording
1. Start recording. Stand still for 3 s (for `sit`: sit still for 3 s).
2. Do the activity at your natural pace for **at least 30 s** (60 s is better). For stairs, use the longest staircase you have.
3. Stand (or sit) still for 3 s, then stop and export.

Record each activity **twice per participant**, in two sessions at different times (S1, S2).
Each team records at least **three participants**.

## File names
`<label>_<participant>_<session>`, for example `wlk_T03P1_S1.zip` or `wlk_T03P1_S1.json`

| Label | `wlk` | `jog` | `ups` | `dws` | `sit` | `std` |
|---|---|---|---|---|---|---|
| Activity | walking | jogging | upstairs | downstairs | sitting | standing |

Participant ID = team + person, for example `T03P1`. Keep the same ID for that person across sessions and phones.
Never use names.

## Video and notes
- Record a short video showing how you collected the data (the model uses only the sensor files).
- Keep a short note of the phone model and any problems for each recording.

## After recording
Run `python convert_sensorlogger.py recordings/* --out converted/` and open `converted/conversion_report.csv`.
Re-record `rejected` files, fix the names of `skipped` files, and review every `warning`.
