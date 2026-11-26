"""Small, dependency-free DSP helpers shared by the Aroceze effects.

Everything in this module operates on whole numpy buffers and keeps no
state between calls, which makes each effect deterministic and easy to
test. Only numpy (already a hard dependency of the package) is used.

The building blocks are:

* :func:`static_iir` - applies a constant-coefficient IIR filter using a
  guarded FFT division. This is exact (to floating point precision) for
  causal filters as long as the zero-padded guard region is longer than
  the filter's effective impulse response.
* :func:`varying_first_order` - applies a first-order IIR whose
  coefficients may change per sample (block-constant approximation), used
  by the LFO-modulated phaser.
* :func:`comb_feedback` - a feedback delay line evaluated block-wise over
  the delay length, so the recursion stays vectorised.
* :func:`frac_delay` - fractional-delay reads with linear interpolation,
  fully vectorised because the read positions are known up front.
"""

from __future__ import annotations

import math

import numpy as np

EPS = 1e-12
#: Upper bound on the FFT guard region (in samples) for very long IIRs.
MAX_IIR_GUARD = 4_000_000
#: Impulse-response tail level used to size the FFT guard (1e-6 = -120 dB).
GUARD_LEVEL = 1e-6


def clamp(value: float, minimum: float, maximum: float) -> float:
    """Clamp ``value`` into ``[minimum, maximum]`` (NaN-safe)."""
    if not math.isfinite(value):
        raise ValueError("value must be finite")
    return min(max(value, minimum), maximum)


def db_to_gain(db: float) -> float:
    """Convert decibels to a linear gain factor."""
    return float(10.0 ** (float(db) / 20.0))


def gain_to_db(gain: float) -> float:
    """Convert a linear gain factor to decibels (flooring at ``EPS``)."""
    return float(20.0 * math.log10(max(float(gain), EPS)))


def as_signal(audio: np.ndarray) -> np.ndarray:
    """Return ``audio`` as a private float64 copy (inputs are never mutated)."""
    return np.array(audio, dtype=np.float64, copy=True)


def lfo(size: int, sr: float, rate_hz: float, phase: float = 0.0) -> np.ndarray:
    """A sine low-frequency oscillator over ``size`` samples."""
    if size <= 0:
        return np.zeros(max(size, 0), dtype=np.float64)
    t = np.arange(size, dtype=np.float64) / float(sr)
    return np.sin(2.0 * np.pi * float(rate_hz) * t + float(phase))


def next_fast_len(n: int) -> int:
    """Next power of two >= ``n`` (fast for numpy's FFT)."""
    n = int(n)
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def impulse_guard(a_coeffs: np.ndarray, level: float = GUARD_LEVEL) -> int:
    """Samples of zero-padding needed before an IIR's tail is below ``level``."""
    try:
        poles = np.roots(a_coeffs)
    except (ValueError, np.linalg.LinAlgError):
        return 64
    if poles.size == 0:
        return 64
    radius = float(np.max(np.abs(poles)))
    if radius <= 0.0:
        return 64
    if radius >= 1.0 - 1e-9:
        return MAX_IIR_GUARD
    samples = math.log(level) / math.log(radius)
    return int(min(MAX_IIR_GUARD, max(64, math.ceil(samples) + 64)))


def static_iir(audio: np.ndarray, b_coeffs, a_coeffs, guard: int | None = None) -> np.ndarray:
    """Apply the causal IIR filter ``B(z)/A(z)`` to a whole buffer.

    ``b_coeffs``/``a_coeffs`` are the polynomial coefficients of the
    transfer function in ``z^-1`` (``a_coeffs[0]`` must be non-zero). The
    filter is applied by dividing spectra on the FFT grid; the input is
    zero-padded by ``guard`` samples so the wrap-around contribution of
    the (infinite) impulse response is below ``1e-6``.
    """
    x = np.asarray(audio, dtype=np.float64)
    b = np.atleast_1d(np.asarray(b_coeffs, dtype=np.float64))
    a = np.atleast_1d(np.asarray(a_coeffs, dtype=np.float64))
    if b.size == 0 or a.size == 0:
        raise ValueError("filter coefficients must not be empty")
    if a[0] == 0.0:
        raise ValueError("a_coeffs[0] must be non-zero")
    b = b / a[0]
    a = a / a[0]
    n = x.size
    if n == 0:
        return x.copy()
    if guard is None:
        guard = impulse_guard(a)
    length = next_fast_len(n + max(int(guard), 64))
    spectrum = np.fft.rfft(x, length)
    k = np.arange(length // 2 + 1, dtype=np.float64)
    z = np.exp(-2j * np.pi * k / length)  # z^-1 evaluated on the grid
    num = np.zeros_like(z)
    den = np.zeros_like(z)
    for index, coeff in enumerate(b):
        if coeff:
            num += coeff * z ** index
    for index, coeff in enumerate(a):
        if coeff:
            den += coeff * z ** index
    with np.errstate(divide="ignore", invalid="ignore"):
        response = num / den
    response = np.nan_to_num(response, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.fft.irfft(spectrum * response, length)
    return y[:n]


def one_pole(audio: np.ndarray, tau_seconds: float, sr: float) -> np.ndarray:
    """A one-pole low-pass smoother with time constant ``tau_seconds``."""
    tau = max(float(tau_seconds), 1.0 / float(sr))
    pole = math.exp(-1.0 / (float(sr) * tau))
    return static_iir(audio, b_coeffs=[1.0 - pole], a_coeffs=[1.0, -pole])


def smooth_pair(
    audio: np.ndarray,
    attack_tau: float,
    release_tau: float,
    sr: float,
    combine=np.maximum,
) -> np.ndarray:
    """Smooth ``audio`` with a fast and a slow one-pole and combine them.

    ``np.maximum`` gives a fast attack and a slow release (envelopes,
    gate opening), ``np.minimum`` gives a fast drop and a slow recovery
    (gain smoothing).
    """
    fast = one_pole(audio, attack_tau, sr)
    slow = one_pole(audio, release_tau, sr)
    return combine(fast, slow)


def comb_feedback(audio: np.ndarray, delay_samples: int, feedback: float) -> np.ndarray:
    """Feedback delay line: ``y[n] = x[n] + feedback * y[n - delay]``.

    Evaluated in blocks of ``delay_samples``, which keeps the recursion
    vectorised: each block only reads the block before it.
    """
    x = np.asarray(audio, dtype=np.float64)
    delay = int(delay_samples)
    if delay < 1:
        raise ValueError("delay must be at least one sample")
    y = x.copy()
    if feedback == 0.0 or y.size <= delay:
        return y
    for start in range(delay, y.size, delay):
        end = min(start + delay, y.size)
        y[start:end] += feedback * y[start - delay:start - delay + (end - start)]
    return y


def frac_delay(audio: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Read ``audio`` at fractional ``positions`` with linear interpolation.

    Positions below zero read silence (the signal before the buffer).
    """
    x = np.asarray(audio, dtype=np.float64)
    n = x.size
    if n == 0:
        return x.copy()
    pos = np.asarray(positions, dtype=np.float64)
    valid = pos >= 0.0
    clipped = np.clip(pos, 0.0, n - 1.0)
    lower = np.floor(clipped).astype(np.intp)
    fraction = clipped - lower
    upper = np.minimum(lower + 1, n - 1)
    out = x[lower] * (1.0 - fraction) + x[upper] * fraction
    return np.where(valid, out, 0.0)


def sliding_minimum(audio: np.ndarray, window: int) -> np.ndarray:
    """``min(x[n : n + window])`` for every ``n`` (look-ahead smoothing)."""
    x = np.asarray(audio, dtype=np.float64)
    width = int(window)
    if width <= 1 or x.size == 0:
        return x.copy()
    padded = np.concatenate([x, np.full(width - 1, np.inf)])
    view = np.lib.stride_tricks.sliding_window_view(padded, width)
    return view.min(axis=-1)


def fft_convolve(audio: np.ndarray, impulse: np.ndarray) -> np.ndarray:
    """Causal convolution of ``audio`` with ``impulse`` (truncated to input)."""
    x = np.asarray(audio, dtype=np.float64)
    h = np.asarray(impulse, dtype=np.float64)
    n = x.size
    if n == 0 or h.size == 0:
        return np.zeros_like(x)
    length = next_fast_len(n + h.size - 1)
    y = np.fft.irfft(np.fft.rfft(x, length) * np.fft.rfft(h, length), length)
    return y[:n]


def varying_first_order(
    audio: np.ndarray,
    a_coeff: np.ndarray,
    b_coeff: np.ndarray,
    c_coeff: np.ndarray,
    block: int = 128,
) -> np.ndarray:
    """First-order IIR with per-sample coefficients: ``y = a x + b x' + c y'``.

    Coefficients are held constant over ``block`` samples (the LFOs that
    drive them move far slower than that). Within a block the recursion
    is solved exactly with a short convolution, so the whole filter stays
    vectorised: ``y[j] = c^(j+1) * state + sum_k c^(j-k) v[k]``.
    """
    x = np.asarray(audio, dtype=np.float64)
    n = x.size
    if n == 0:
        return x.copy()
    a_arr = np.broadcast_to(np.asarray(a_coeff, dtype=np.float64), (n,))
    b_arr = np.broadcast_to(np.asarray(b_coeff, dtype=np.float64), (n,))
    c_arr = np.broadcast_to(np.asarray(c_coeff, dtype=np.float64), (n,))
    y = np.empty_like(x)
    state = 0.0
    previous_x = 0.0
    width = max(int(block), 1)
    for start in range(0, n, width):
        end = min(start + width, n)
        aa = float(a_arr[start])
        bb = float(b_arr[start])
        cc = float(c_arr[start])
        segment = x[start:end]
        drive = aa * segment
        if bb != 0.0:
            drive = drive.copy()
            drive[0] += bb * previous_x
            if end - start > 1:
                drive[1:] += bb * segment[:-1]
        size = end - start
        if cc == 0.0:
            block_out = drive
        else:
            powers = cc ** np.arange(size, dtype=np.float64)
            block_out = (cc ** np.arange(1, size + 1, dtype=np.float64)) * state
            block_out = block_out + np.convolve(powers, drive)[:size]
        y[start:end] = block_out
        state = float(block_out[-1])
        previous_x = float(segment[-1])
    return y
