from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class SegmentationConfig:
    sampling_rate_hz: float
    cycle_count: int
    cycle_duration_s: float
    nominal_rest_duration_s: float
    nominal_hold_duration_s: float
    rms_window_s: float
    smoothing_window_s: float
    onset_search_before_s: float
    onset_search_after_s: float
    offset_search_before_s: float
    offset_search_after_s: float
    activation_threshold_fraction: float
    minimum_sustain_s: float
    minimum_channel_hold_rest_ratio: float
    margin_after_onset_s: float
    margin_before_offset_s: float
    minimum_median_hold_rest_ratio: float
    minimum_active_channels: int
    maximum_boundary_deviation_s: float
    minimum_stable_duration_s: float
    maximum_stable_duration_s: float


def rms_envelope(samples: np.ndarray, sampling_rate_hz: float, window_s: float, smoothing_s: float) -> np.ndarray:
    """Return a centered RMS envelope with optional second-stage smoothing."""
    rms_size = max(1, int(round(window_s * sampling_rate_hz)))
    smooth_size = max(1, int(round(smoothing_s * sampling_rate_hz)))
    mean_square = ndimage.uniform_filter1d(np.square(samples), size=rms_size, axis=0, mode="nearest")
    envelope = np.sqrt(np.maximum(mean_square, 0.0))
    return ndimage.uniform_filter1d(envelope, size=smooth_size, axis=0, mode="nearest")


def _seconds_to_index(seconds: float, sampling_rate_hz: float, sample_count: int) -> int:
    return int(np.clip(round(seconds * sampling_rate_hz), 0, sample_count))


def _stable_crossing(mask: np.ndarray, minimum_samples: int) -> int | None:
    """Return the first index beginning a sustained True interval."""
    if len(mask) < minimum_samples:
        return None
    run = np.convolve(mask.astype(np.int16), np.ones(minimum_samples, dtype=np.int16), mode="valid")
    candidates = np.flatnonzero(run == minimum_samples)
    return int(candidates[0]) if len(candidates) else None


def _reference_slice(envelope: np.ndarray, start_s: float, end_s: float, fs: float) -> np.ndarray:
    start = _seconds_to_index(start_s, fs, len(envelope))
    end = _seconds_to_index(end_s, fs, len(envelope))
    if end <= start:
        return np.full(envelope.shape[1], np.nan)
    return np.median(envelope[start:end], axis=0)


def segment_recording(processed: np.ndarray, config: SegmentationConfig) -> list[dict[str, object]]:
    """Detect five protocol-anchored hold intervals in one preprocessed recording."""
    fs = config.sampling_rate_hz
    duration_s = len(processed) / fs
    envelope = rms_envelope(processed, fs, config.rms_window_s, config.smoothing_window_s)
    minimum_sustain = max(1, int(round(config.minimum_sustain_s * fs)))
    rows: list[dict[str, object]] = []

    for cycle_index in range(config.cycle_count):
        cycle_start = cycle_index * config.cycle_duration_s
        nominal_onset = cycle_start + config.nominal_rest_duration_s
        nominal_offset = nominal_onset + config.nominal_hold_duration_s

        # Reference regions deliberately avoid the nominal transition edges.
        rest_reference = _reference_slice(envelope, cycle_start + 0.5, nominal_onset - 0.75, fs)
        hold_reference = _reference_slice(
            envelope,
            nominal_onset + 0.75,
            min(nominal_offset - 0.75, duration_s),
            fs,
        )
        ratios = np.divide(
            hold_reference,
            rest_reference,
            out=np.full_like(hold_reference, np.nan),
            where=np.isfinite(rest_reference) & (rest_reference > 0),
        )
        active_channels = np.flatnonzero(
            np.isfinite(ratios) & (ratios >= config.minimum_channel_hold_rest_ratio)
        )
        flags: list[str] = []
        if len(active_channels) < config.minimum_active_channels:
            finite_delta = np.where(np.isfinite(hold_reference - rest_reference), hold_reference - rest_reference, -np.inf)
            active_channels = np.array([int(np.argmax(finite_delta))])
            flags.append("insufficient_active_channels")

        delta = hold_reference[active_channels] - rest_reference[active_channels]
        usable = np.isfinite(delta) & (delta > 0)
        if not np.any(usable):
            score = np.zeros(len(envelope), dtype=np.float64)
            flags.append("invalid_activity_reference")
        else:
            channels = active_channels[usable]
            normalized = np.divide(
                envelope[:, channels] - rest_reference[channels],
                delta[usable],
                out=np.zeros((len(envelope), len(channels)), dtype=np.float64),
                where=delta[usable] > 0,
            )
            score = np.median(normalized, axis=1)

        onset_search_start = max(cycle_start, nominal_onset - config.onset_search_before_s)
        onset_search_end = min(nominal_offset, nominal_onset + config.onset_search_after_s, duration_s)
        onset_start_index = _seconds_to_index(onset_search_start, fs, len(processed))
        onset_end_index = _seconds_to_index(onset_search_end, fs, len(processed))
        onset_local = _stable_crossing(
            score[onset_start_index:onset_end_index] >= config.activation_threshold_fraction,
            minimum_sustain,
        )
        if onset_local is None:
            detected_onset = min(nominal_onset, duration_s)
            onset_source = "nominal_fallback"
            flags.append("onset_not_detected")
        else:
            detected_onset = (onset_start_index + onset_local) / fs
            onset_source = "envelope"

        offset_search_start = max(detected_onset + config.minimum_sustain_s, nominal_offset - config.offset_search_before_s)
        offset_search_end = min(duration_s, nominal_offset + config.offset_search_after_s)
        offset_start_index = _seconds_to_index(offset_search_start, fs, len(processed))
        offset_end_index = _seconds_to_index(offset_search_end, fs, len(processed))
        offset_local = _stable_crossing(
            score[offset_start_index:offset_end_index] < config.activation_threshold_fraction,
            minimum_sustain,
        )
        if offset_local is None:
            detected_offset = min(nominal_offset, duration_s)
            if cycle_index == config.cycle_count - 1:
                # The protocol ends immediately after the fifth hold, so there may
                # be no post-hold rest from which an offset can be confirmed.
                offset_source = "protocol_end_fallback"
            else:
                offset_source = "nominal_fallback"
                flags.append("offset_not_detected")
        else:
            detected_offset = (offset_start_index + offset_local) / fs
            offset_source = "envelope"

        # Use the intersection of detected and nominal stable intervals. This is
        # deliberately conservative: detected delays shorten a segment, while
        # early onsets or late offsets cannot leak into neighbouring rest blocks.
        stable_start = max(
            detected_onset + config.margin_after_onset_s,
            nominal_onset + config.margin_after_onset_s,
        )
        stable_end = min(
            detected_offset - config.margin_before_offset_s,
            nominal_offset - config.margin_before_offset_s,
        )
        stable_duration = stable_end - stable_start
        onset_deviation = detected_onset - nominal_onset
        offset_deviation = detected_offset - nominal_offset
        median_ratio = float(np.nanmedian(ratios)) if np.any(np.isfinite(ratios)) else float("nan")

        if np.isfinite(median_ratio) and median_ratio < config.minimum_median_hold_rest_ratio:
            flags.append("weak_hold_rest_separation")
        if abs(onset_deviation) > config.maximum_boundary_deviation_s:
            flags.append("large_onset_deviation")
        if abs(offset_deviation) > config.maximum_boundary_deviation_s:
            flags.append("large_offset_deviation")
        if stable_duration < config.minimum_stable_duration_s:
            flags.append("stable_region_too_short")
        if stable_duration > config.maximum_stable_duration_s:
            flags.append("stable_region_too_long")
        if stable_end <= stable_start:
            flags.append("invalid_stable_region")

        rows.append(
            {
                "cycle_index": cycle_index + 1,
                "nominal_rest_start_s": cycle_start,
                "nominal_onset_s": nominal_onset,
                "nominal_offset_s": nominal_offset,
                "detected_onset_s": detected_onset,
                "detected_offset_s": detected_offset,
                "onset_deviation_s": onset_deviation,
                "offset_deviation_s": offset_deviation,
                "onset_source": onset_source,
                "offset_source": offset_source,
                "stable_start_s": stable_start,
                "stable_end_s": stable_end,
                "stable_duration_s": stable_duration,
                "stable_start_sample": _seconds_to_index(stable_start, fs, len(processed)),
                "stable_end_sample": _seconds_to_index(stable_end, fs, len(processed)),
                "median_hold_rest_envelope_ratio": median_ratio,
                "active_channel_count": int(len(active_channels)),
                "channel_hold_rest_ratios": ratios.tolist(),
                "segmentation_status": "warning" if flags else "pass",
                "segmentation_flags": ";".join(dict.fromkeys(flags)),
            }
        )
    return rows
