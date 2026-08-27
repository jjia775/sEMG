from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import h5py
import numpy as np


@dataclass(frozen=True)
class RecordingMetadata:
    sampling_rate_hz: float
    channel_names: tuple[str, ...]
    logical_channels: tuple[int, ...]
    unit: str
    device_min: float
    device_max: float
    hardware_filters: tuple[tuple[float, float, float], ...]


def _decode_scalar(dataset: h5py.Dataset) -> str:
    value = dataset[0]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _xml_text(root: ElementTree.Element, path: str, default: str = "") -> str:
    node = root.find(path)
    return node.text.strip() if node is not None and node.text else default


def read_metadata(handle: h5py.File) -> RecordingMetadata:
    acquisition = ElementTree.fromstring(_decode_scalar(handle["RawData/AcquisitionTaskDescription"]))
    device = ElementTree.fromstring(_decode_scalar(handle["RawData/DAQDeviceDescription"]))
    channels = acquisition.findall("./ChannelProperties/ChannelProperties")
    channel_names = tuple(_xml_text(channel, "ChannelName") for channel in channels)
    logical_channels = tuple(int(_xml_text(channel, "LogicalChannelNumber", "-1")) for channel in channels)
    hardware_filters = tuple(
        (
            float(_xml_text(channel, "HighpassFilter", "-1")),
            float(_xml_text(channel, "LowpassFilter", "-1")),
            float(_xml_text(channel, "NotchFilter", "-1")),
        )
        for channel in channels
    )
    return RecordingMetadata(
        sampling_rate_hz=float(_xml_text(acquisition, "SamplingFrequency")),
        channel_names=channel_names,
        logical_channels=logical_channels,
        unit=_xml_text(device, "Unit"),
        device_min=float(_xml_text(device, "MinValue")),
        device_max=float(_xml_text(device, "MaxValue")),
        hardware_filters=hardware_filters,
    )


def load_recording(path: Path) -> tuple[np.ndarray, RecordingMetadata]:
    with h5py.File(path, "r") as handle:
        samples = np.asarray(handle["RawData/Samples"], dtype=np.float64)
        metadata = read_metadata(handle)
    if samples.ndim != 2:
        raise ValueError(f"Expected a 2D signal array, got shape {samples.shape}")
    if samples.shape[1] != len(metadata.channel_names) and samples.shape[0] == len(metadata.channel_names):
        samples = samples.T
    if samples.shape[1] != len(metadata.channel_names):
        raise ValueError(
            f"Signal/channel metadata mismatch: signal={samples.shape}, names={metadata.channel_names}"
        )
    return samples, metadata


def validate_recording_metadata(
    metadata: RecordingMetadata,
    expected_channels: tuple[str, ...],
    expected_sampling_rate: float,
    expected_unit: str,
) -> list[str]:
    issues: list[str] = []
    if metadata.channel_names != expected_channels:
        issues.append(f"channels:{metadata.channel_names!r}")
    if metadata.sampling_rate_hz != expected_sampling_rate:
        issues.append(f"sampling_rate:{metadata.sampling_rate_hz}")
    if metadata.unit.lower() != expected_unit.lower():
        issues.append(f"unit:{metadata.unit}")
    if any(values != (-1.0, -1.0, -1.0) for values in metadata.hardware_filters):
        issues.append(f"unexpected_hardware_filters:{metadata.hardware_filters!r}")
    return issues
