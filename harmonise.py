"""Same processing for every phone, so that a model cannot tell datasets apart by their file format.

Input: total acceleration (g) and rotation (rad/s) in the iPhone / MotionSense sign convention.
1. bring the signal to 20 Hz by averaging 2 or 3 samples (the public Shoaib copy is only available like this)
2. estimate gravity from acceleration + gyroscope, the same way for all phones
3. put it back on the project's 50 Hz grid, in the 12 MotionSense columns
"""
import numpy as np
from scipy.signal import resample_poly

G, FS, LOW = 9.80665, 50, 20
TAU = 3.0            # seconds: how slowly gravity follows the accelerometer


def to_20hz(x):
    """50 Hz -> 20 Hz: average groups of 2, 3, 2, 3 ... samples (identical to the published Shoaib preprocessing)."""
    n = len(x) // 5
    x = x[:n * 5].reshape(n, 5, -1)
    return np.stack([x[:, :2].mean(1), x[:, 2:].mean(1)], axis=1).reshape(2 * n, -1)


def _gravity_pass(acc, gyr, dt, tau):
    k = dt / tau
    out = np.empty_like(acc)
    g = acc[:max(1, int(1 / dt))].mean(0)
    g = g / np.linalg.norm(g)
    for i in range(len(acc)):
        w = gyr[i] * dt
        g = g - np.array([w[1] * g[2] - w[2] * g[1], w[2] * g[0] - w[0] * g[2], w[0] * g[1] - w[1] * g[0]])
        g = g + k * (acc[i] - g)
        g = g / np.sqrt(g @ g)
        out[i] = g
    return out


def gravity(acc, gyr, dt=1 / LOW, tau=TAU):
    """Forward and backward complementary filter: the gyroscope follows fast turns, the accelerometer stops the drift."""
    f = _gravity_pass(acc, gyr, dt, tau)
    b = _gravity_pass(acc[::-1], -gyr[::-1], dt, tau)[::-1]
    g = f + b
    return g / np.linalg.norm(g, axis=1, keepdims=True)


def from_20hz(acc, gyr):
    """20 Hz total acceleration (g) and rotation (rad/s) -> n x 12 array at 50 Hz, MotionSense columns."""
    grav = gravity(acc.astype(float), gyr.astype(float))
    x = np.hstack([grav, gyr, acc - grav])
    pad = 40                                                        # mirror the ends so resampling does not ring
    x = np.vstack([x[pad:0:-1], x, x[-2:-pad - 2:-1]])
    x = resample_poly(x, 5, 2, axis=0)[pad * 5 // 2:-(pad * 5 // 2)]
    g = x[:, :3] / np.linalg.norm(x[:, :3], axis=1, keepdims=True)
    pitch, roll = np.arcsin(np.clip(-g[:, 1], -1, 1)), np.arctan2(g[:, 0], -g[:, 2])
    return np.column_stack([roll, pitch, np.zeros(len(g)), g, x[:, 3:]]).astype(np.float32)   # yaw is not available: 0


def from_50hz(data12):
    """A 50 Hz recording in MotionSense format (MotionSense itself, or the output of convert_sensorlogger.py)."""
    return from_20hz(to_20hz(data12[:, 3:6] + data12[:, 9:12]), to_20hz(data12[:, 6:9]))
