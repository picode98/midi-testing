import dataclasses
from math import pi
from abc import ABC
from collections import OrderedDict
import pathlib
import json
from typing import Any, Type

import numpy as np
from pygame import midi
import dataclasses_json
# import resampy

from sample_editor_effect import EffectSettings, SampleEffect, LoopedRegion, FrequencyDomainModifier, TimeDomainModifier, SampleEditorSnapshot, SnapshotExternalWAVFile
from midi_utils import *
from midi_utils import KeyOffMessage, KeyOnMessage, np
from utils import CustomOsc, Fadeable, read_wav_file, write_wav_file, sentence_from_list

import sample_editor_native_ui

def wrap_waveform(sample: np.ndarray):
    int_parts = np.floor(sample)
    result = sample - int_parts
    reflect_mask = (int_parts % 2 == 1)
    result[reflect_mask] = 1 - result[reflect_mask]

    return result

def triangle_waveform(num_wavelengths: float, num_samples: int):
    return wrap_waveform(np.linspace(0.5, 2.0 * num_wavelengths + 0.5, num_samples, endpoint=False)) * 2.0 - 1.0

def sawtooth_waveform(num_wavelengths: float, num_samples: int):
    return np.fmod(np.linspace(1.0, 2.0 * num_wavelengths + 1.0, num_samples, endpoint=False), 2.0) - 1.0

def sine_waveform(num_wavelengths: float, num_samples: int):
    return np.sin(np.linspace(0.0, 2.0 * np.pi * num_wavelengths, num_samples, endpoint=False))

def square_waveform(num_wavelengths: float, num_samples: int, duty_cycle: float):
    sawtooth_wave = sawtooth_waveform(num_wavelengths, num_samples)
    mask = sawtooth_wave > (duty_cycle * 2.0 - 1.0)
    sawtooth_wave[mask] = 1.0
    sawtooth_wave[~mask] = -1.0

    return sawtooth_wave

# Outside-feathering version:
# def boolean_mask_feather(data: np.ndarray, radius: float):
#     add_mask = data
#     int_result = data.astype(np.int64)
#     num_iter = int(radius)
#     for _ in range(num_iter):
#        add_mask = add_mask | np.roll(add_mask, (-1,)) | np.roll(add_mask, (1,))
#        int_result += add_mask

#     result = (int_result - (num_iter + 1)) / radius + 1.0
#     result[result < 0.0] = 0.0
#     return result

def boolean_mask_feather(data: np.ndarray, radius: float):
    add_mask = data
    int_result = data.astype(np.int64)

    if radius == 0.0:
        return int_result

    num_iter = int(radius)
    for _ in range(num_iter):
        add_mask = add_mask & np.roll(add_mask, (-1,)) & np.roll(add_mask, (1,))
        int_result += add_mask

    result = int_result / radius
    result[result > 1.0] = 1.0
    return result


# @Fadeable
# class SampleRepeatingOsc(CustomOsc):
#     def __init__(self, sample_buf: np.ndarray, num_wavelengths: int, looped_regions: List[LoopedRegion], frequency: float, amplitude: float, sample_rate=44100):
#         super().__init__(sample_rate)
#         self.sample_buf = sample_buf
#         self.sample_offset = 0.0
#         self.sample_time = 0.0
#         self.looped_regions = [LoopedRegion(0.0, float(num_wavelengths), float('inf'))] + sorted(looped_regions, key=lambda region: region.end)
#         self.active_loop_counts = dict()
#         self.next_looped_region_idx = 0
#         self.frequency = frequency
#         self.sample_frequency = sample_rate * num_wavelengths / self.sample_buf.shape[0]
#         self.samples_per_wavelength = self.sample_buf.shape[0] / num_wavelengths
#         self.amplitude = amplitude
    
#     def play_frames(self, num_frames: int):
#         result_frames = 0
#         resampled_buf = np.zeros((num_frames,), dtype=self.sample_buf.dtype)
#         while result_frames < num_frames:
#             wavelengths_to_generate = self.frequency * (num_frames - result_frames) / self.sample_rate
#             next_sample_offset = self.sample_offset + wavelengths_to_generate
#             for idx, looped_region in enumerate(self.looped_regions):
#                 if looped_region.end < self.sample_offset:
#                     continue

#                 if looped_region.end - self.sample_offset <= wavelengths_to_generate:
#                     wavelengths_to_generate = looped_region.end - self.sample_offset
#                     self.active_loop_counts[idx] = self.active_loop_counts.get(idx, 0)
#                     next_sample_offset = looped_region.start
#                 elif looped_region.start - self.sample_offset < wavelengths_to_generate and idx not in self.active_loop_counts:
#                     self.active_loop_counts[idx] = 0

#             for idx, loop_count in list(self.active_loop_counts.items()):
#                 elapsed_wavelengths = (loop_count * (self.looped_regions[idx].end - self.looped_regions[idx].start) + max(self.sample_offset - self.looped_regions[idx].start, 0.0))
#                 if self.looped_regions[idx].loop_duration * self.frequency - elapsed_wavelengths <= wavelengths_to_generate:
#                     wavelengths_to_generate = self.looped_regions[idx].loop_duration * self.frequency - elapsed_wavelengths
#                     del self.active_loop_counts[idx]
#                     next_sample_offset = self.looped_regions[idx].end

#             frame_indices = np.arange(self.sample_offset, self.sample_offset + wavelengths_to_generate, step=self.frequency / self.sample_rate) * self.samples_per_wavelength
#             frame_indices = frame_indices[:num_frames - result_frames]
#             resampled_buf[result_frames:result_frames + len(frame_indices)] = np.interp(frame_indices, np.arange(self.sample_buf.shape[0]), self.sample_buf)
#             result_frames += len(frame_indices)

#             self.sample_offset = next_sample_offset

#         return np.transpose(np.tile(self.amplitude * resampled_buf, (2, 1)))

@Fadeable
class SampleRepeatingOsc(CustomOsc):
    def __init__(self, sample_buf: np.ndarray, num_wavelengths: int, looped_region_tree: LoopedRegion, fd_modifiers: List[FrequencyDomainModifier], td_modifiers: List[TimeDomainModifier], frequency: float, amplitude: float, sample_rate=44100):
        super().__init__(sample_rate)
        self.sample_buf = sample_buf
        self.sample_offset = 0.0
        self.total_frames_played = 0
        self.looped_region: LoopedRegion = looped_region_tree
        self.fd_modifiers: List[FrequencyDomainModifier] = fd_modifiers
        self.td_modifiers: List[TimeDomainModifier] = td_modifiers
        self.current_child_osc: Optional[SampleRepeatingOsc] = None
        # self.active_loop_counts = dict()
        # self.next_looped_region_idx = 0
        self.frequency = frequency
        self.num_wavelengths = num_wavelengths
        self.sample_frequency = sample_rate * num_wavelengths / self.sample_buf.shape[0]
        self.samples_per_wavelength = self.sample_buf.shape[0] / num_wavelengths
        self.amplitude = amplitude
    
    def play_frames(self, num_frames: int):
        if self.looped_region.loop_duration is not None:
            num_frames = min(num_frames, int(self.looped_region.loop_duration * self.sample_rate) - self.total_frames_played)

        result_frames = 0
        resampled_buf = np.zeros((num_frames,), dtype=self.sample_buf.dtype)
        while result_frames < num_frames:
            if self.current_child_osc is None:
                frame_frequencies = np.full((num_frames - result_frames,), self.frequency, dtype=np.float64)
                for modifier in self.fd_modifiers:
                    frame_frequencies = modifier.apply(frame_frequencies, self.sample_rate)

                wavelength_offsets = np.cumsum(frame_frequencies / self.sample_rate)
                wavelengths_covered = wavelength_offsets[-1]

                frames_to_generate = num_frames - result_frames
                buf_max_index = self.sample_buf.shape[0] - 1
                # frames_covered = frames_to_generate * (self.frequency / self.sample_frequency)
                if len(self.looped_region.sub_loops) > 0:
                    loop_range_frames = [(int((0.0 if loop.start is None else loop.start) * self.samples_per_wavelength),
                                          int((self.num_wavelengths if loop.end is None else loop.end) * self.samples_per_wavelength)) for loop in self.looped_region.sub_loops]
                    loop_idx, next_loop_start_dist = min(((i, start - self.sample_offset if start >= self.sample_offset else len(self.sample_buf) - (self.sample_offset - start)) for i, (start, end) in enumerate(loop_range_frames)), key=lambda x: x[1])
                    if next_loop_start_dist <= wavelengths_covered:
                        print(f'Starting loop {loop_idx} after generating {next_loop_start_dist} frames, sample_offset = {self.sample_offset}')
                        wavelengths_covered = next_loop_start_dist
                        frames_to_generate = np.searchsorted(wavelength_offsets, [wavelengths_covered], side='left')[0]
                        child_loop = self.looped_region.sub_loops[loop_idx]
                        self.current_child_osc = SampleRepeatingOsc(self.sample_buf[loop_range_frames[loop_idx][0]:loop_range_frames[loop_idx][1]],
                            (loop_range_frames[loop_idx][1] - loop_range_frames[loop_idx][0]) / self.samples_per_wavelength,
                            child_loop, self.fd_modifiers, self.td_modifiers, self.frequency, self.amplitude, self.sample_rate)

                frame_indices = ((wavelength_offsets[:frames_to_generate] + self.sample_offset) * self.samples_per_wavelength) % buf_max_index
                # print(frame_indices)
                # assert frame_indices.shape[0] == frames_to_generate
                self.sample_offset = (self.sample_offset + wavelengths_covered) % buf_max_index
                resampled_buf[result_frames:result_frames + len(frame_indices)] = np.interp(frame_indices, np.arange(self.sample_buf.shape[0]), self.sample_buf)
                result_frames += len(frame_indices)

                for modifier in self.td_modifiers:
                    resampled_buf = modifier.apply(resampled_buf, self.sample_rate)
            else:
                child_frames = self.current_child_osc.play_frames(num_frames - result_frames)
                resampled_buf[result_frames:result_frames + len(child_frames)] = child_frames
                result_frames += len(child_frames)
                if result_frames < num_frames:
                    print(f'Ending loop after {self.current_child_osc.total_frames_played} frames, sample_offset = {self.sample_offset}')
                    self.sample_offset = (self.num_wavelengths if self.current_child_osc.looped_region.end is None else self.current_child_osc.looped_region.end) * self.samples_per_wavelength
                    self.current_child_osc = None

            # wavelengths_to_generate = self.frequency * (num_frames - result_frames) / self.sample_rate
            # next_sample_offset = self.sample_offset + wavelengths_to_generate
            # for idx, looped_region in enumerate(self.looped_regions):
            #     if looped_region.end < self.sample_offset:
            #         continue

            #     if looped_region.end - self.sample_offset <= wavelengths_to_generate:
            #         wavelengths_to_generate = looped_region.end - self.sample_offset
            #         self.active_loop_counts[idx] = self.active_loop_counts.get(idx, 0)
            #         next_sample_offset = looped_region.start
            #     elif looped_region.start - self.sample_offset < wavelengths_to_generate and idx not in self.active_loop_counts:
            #         self.active_loop_counts[idx] = 0

            # for idx, loop_count in list(self.active_loop_counts.items()):
            #     elapsed_wavelengths = (loop_count * (self.looped_regions[idx].end - self.looped_regions[idx].start) + max(self.sample_offset - self.looped_regions[idx].start, 0.0))
            #     if self.looped_regions[idx].loop_duration * self.frequency - elapsed_wavelengths <= wavelengths_to_generate:
            #         wavelengths_to_generate = self.looped_regions[idx].loop_duration * self.frequency - elapsed_wavelengths
            #         del self.active_loop_counts[idx]
            #         next_sample_offset = self.looped_regions[idx].end

            # frame_indices = np.arange(self.sample_offset, self.sample_offset + wavelengths_to_generate, step=self.frequency / self.sample_rate) * self.samples_per_wavelength
            # frame_indices = frame_indices[:num_frames - result_frames]
            # resampled_buf[result_frames:result_frames + len(frame_indices)] = np.interp(frame_indices, np.arange(self.sample_buf.shape[0]), self.sample_buf)
            # result_frames += len(frame_indices)

            # self.sample_offset = next_sample_offset

        self.total_frames_played += num_frames
        return 0.2 * resampled_buf # np.transpose(np.tile(self.amplitude * resampled_buf, (2, 1)))

# test_buf = np.sin(np.linspace(0.0, 80 * (2.0 * pi), 80 * 1000, endpoint=False))
# test_osc = SampleRepeatingOsc(test_buf, 80, LoopedRegion(None, None, None, [LoopedRegion(10.0, 20.0, 10.0, [])]), 441.0, 1.0)
# result = test_osc.play_frames(44100 * 10)

@dataclasses.dataclass
class FrequencyModulator(FrequencyDomainModifier):
    value_buffer_offset: int = dataclasses.field(default=0, metadata=dataclasses_json.config(exclude=lambda _: True))

    def apply(self, sample: np.ndarray, sample_rate: int):
        assert self.value_buffer is not None and self.value_buffer.values is not None
        offsets = (np.arange(sample.shape[0]) + self.value_buffer_offset) % self.value_buffer.values.shape[0]
        self.value_buffer_offset = (offsets[-1] + 1) % self.value_buffer.values.shape[0]
        return sample * (self.value_buffer.values[offsets] * 0.25 + 1.0)

@dataclasses.dataclass
class AmplitudeModulator(TimeDomainModifier):
    value_buffer_offset: int = dataclasses.field(default=0, metadata=dataclasses_json.config(exclude=lambda _: True))

    def apply(self, sample: np.ndarray, sample_rate: int):
        assert self.value_buffer is not None and self.value_buffer.values is not None
        offsets = (np.arange(sample.shape[0]) + self.value_buffer_offset) % self.value_buffer.values.shape[0]
        self.value_buffer_offset = (offsets[-1] + 1) % self.value_buffer.values.shape[0]
        return np.clip(sample * (self.value_buffer.values[offsets] + 1.0), -1.0, 1.0)

class TremoloEffect(SampleEffect):
    def __init__(self, wavelength: float):
        super().__init__()
        self.wavelength = wavelength

    def apply_step(self, sample: np.ndarray, resolution: int, magnitude: float):
        multipliers = np.sin(2.0 * np.pi * np.arange(len(sample)) / (self.wavelength * resolution)) * (0.002 * magnitude) + (1.0 - (0.002 * magnitude))
        sample *= multipliers

    def get_settings(self):
        return {**super().get_settings(), 'wavelength': EffectSettings('Wavelength', float, 0.0, None)}
    
class VibratoEffect(SampleEffect):
    def __init__(self, wavelength: float):
        super().__init__()
        self.wavelength = wavelength

    def apply_step(self, sample: np.ndarray, resolution: int, magnitude: float):
        base_indices = np.arange(len(sample))
        sampling_indices = base_indices + (magnitude / 10.0) * np.sin(2.0 * np.pi * base_indices / (self.wavelength * resolution))
        sample[:] = np.interp(sampling_indices, base_indices, sample)

    def get_settings(self):
        return {**super().get_settings(), 'wavelength': EffectSettings('Wavelength', float, 0.0, None)}

class PowerFadeEffect(SampleEffect):
    def apply_step(self, sample: np.ndarray, resolution: int, magnitude: float):
        sample[:] = (np.absolute(sample) ** (1.0 + magnitude / 100.0)) * np.sign(sample)
        print(sample[:10])

class PowerStrengthenEffect(SampleEffect):
    def apply_step(self, sample: np.ndarray, resolution: int, magnitude: float):
        sample[:] = (np.absolute(sample) ** (1.0 - magnitude / 100.0)) * np.sign(sample)
        print(sample[:10])

class SimpleDistortEffect(SampleEffect):
    def apply_step(self, sample: np.ndarray, resolution: int, magnitude: float):
        max_threshold = np.max(sample)
        min_threshold = np.min(sample)
        sample *= (1.0 + magnitude / 1000.0)
        sample[sample >= max_threshold] = max_threshold
        sample[sample <= min_threshold] = min_threshold

class FractionalWavelengthEffect(SampleEffect):
    def __init__(self, multiple: int):
        super().__init__()
        self.multiple = multiple

    def apply_step(self, sample: np.ndarray, resolution: int, magnitude: float):
        interpolated = np.interp(np.linspace(0, len(sample), len(sample) * self.multiple, endpoint=False), np.arange(len(sample)), sample)
        for i in range(0, len(interpolated), len(sample)):
            sample += interpolated[i:i + len(sample)] * magnitude / 100.0

    def get_settings(self):
        return {**super().get_settings(), 'multiple': EffectSettings('Wavelength multiple', int, 2, 20)}

class SmoothingEffect(SampleEffect):
    def __init__(self, window_size: int):
        super().__init__()
        self.window_size = window_size

    def apply_step(self, sample: np.ndarray, resolution: int, magnitude: float):
        smoothing_term = sample * magnitude / (100.0 * self.window_size)
        sample *= 1.0 - magnitude / 100.0
        idx_range = np.arange(sample.shape[0])
        for i in range(1, self.window_size + 1):
            sample += smoothing_term[(idx_range + i * 5) % sample.shape[0]]

    def get_settings(self):
        return {**super().get_settings(), 'window_size': EffectSettings('Window size', int, 0, 100)}

class QuantizeEffect(SampleEffect):
    def __init__(self, factor: float):
        super().__init__()
        self.factor = factor

    def apply_step(self, sample: np.ndarray, resolution: int, magnitude: float):
        rounded_values = np.round(sample * self.factor) / self.factor
        sample -= (sample - rounded_values) * (magnitude / 100.0)

    def get_settings(self):
        return {**super().get_settings(), 'factor': EffectSettings('Quantization factor', float, 1.0, None)}

class NoiseEffect(SampleEffect):
    def apply_step(self, sample: np.ndarray, resolution: int, magnitude: float):
        sample += (magnitude / 100.0) * (np.random.random(len(sample)) - 0.5)
        sample[:] = np.clip(sample, -1.0, 1.0)

class SilenceEffect(SampleEffect):
    def apply_step(self, sample: np.ndarray, resolution: int, magnitude: float):
        sample[:] = np.maximum(np.abs(sample) - (magnitude / 100.0), 0.0) * np.sign(sample)

class NonDistortingAmplifyEffect(SampleEffect):
    def apply_step(self, sample: np.ndarray, resolution: int, magnitude: float):
        max_magnitude = np.max(np.abs(sample))
        if max_magnitude > 0.0:
            sample *= min(1.0 + magnitude / 100.0, 1.0 / max_magnitude)

class MixWithStaticSampleEffect(SampleEffect):
    def __init__(self):
        super().__init__()
        self.mix_sample: Optional[np.ndarray] = None
        self.frequency_multiple = 1.0
        self._cached_frequency_multiple = self.frequency_multiple

    def generate_sample(self, length: int, num_wavelengths: float) -> np.ndarray:
        return NotImplemented

    def apply_step(self, sample: np.ndarray, resolution: int, magnitude: float):
        if self.mix_sample is None or len(self.mix_sample) <  len(sample) or self.frequency_multiple != self._cached_frequency_multiple:
            self.mix_sample = self.generate_sample(len(sample), self.frequency_multiple * len(sample) / resolution)
            self._cached_frequency_multiple = self.frequency_multiple
        
        sample[:] = sample * (1.0 - magnitude / 100.0) + self.mix_sample[:len(sample)] * (magnitude / 100.0)

    def get_settings(self):
        return {**super().get_settings(), 'frequency_multiple': EffectSettings('Frequency multiple', float, 0.0, None)}

class MixWithTriangleWaveEffect(MixWithStaticSampleEffect):
    def generate_sample(self, length: int, num_wavelengths: float):
        return triangle_waveform(num_wavelengths, length)
    
class MixWithSawtoothWaveEffect(MixWithStaticSampleEffect):
    def generate_sample(self, length: int, num_wavelengths: float):
        return sawtooth_waveform(num_wavelengths, length)
    
class MixWithSineWaveEffect(MixWithStaticSampleEffect):
    def generate_sample(self, length: int, num_wavelengths: float):
        return sine_waveform(num_wavelengths, length)
    
class MixWithSquareWaveEffect(MixWithStaticSampleEffect):
    def __init__(self):
        super().__init__()
        self.duty_cycle = 0.5

    def generate_sample(self, length: int, num_wavelengths: float):
        return square_waveform(num_wavelengths, length, self.duty_cycle)
    
    def get_settings(self):
        return {**super().get_settings(), 'duty_cycle': EffectSettings('Duty cycle', float, 0.0, 1.0)}

# @dataclasses.dataclass
# class SampleEditorSnapshot(dataclasses_json.DataClassJsonMixin):
#     path: str
#     num_wavelengths: int
#     loop_tree: LoopedRegion
#     description: str

@dataclasses.dataclass
class SampleEditorProjectSettings(dataclasses_json.DataClassJsonMixin):
    enable_auto_loop_regions: Optional[bool] = None

    snapshots: List[SampleEditorSnapshot] = dataclasses.field(default_factory=lambda: [])
    effect_setting_values: Dict[str, Dict[str, int | float | str]] = dataclasses.field(default_factory=lambda: dict())

    @classmethod
    def from_dict_polymorphic(cls, values: Dict, fd_modifier_class_map: Dict[str, Type[FrequencyDomainModifier]], td_modifier_class_map: Dict[str, Type[TimeDomainModifier]]) -> 'SampleEditorProjectSettings':
        result = cls.from_dict({**values, 'snapshots': []})
        result.snapshots = [SampleEditorSnapshot.from_dict_polymorphic(snapshot_data, fd_modifier_class_map, td_modifier_class_map) for snapshot_data in values['snapshots']]

        return result

    def to_dict_polymorphic(self):
        return {**self.to_dict(), 'snapshots': [snapshot.to_dict_polymorphic() for snapshot in self.snapshots]}

class SampleEditorProjectManager:
    def __init__(self):
        self.project_folder: Optional[pathlib.Path] = None
        self.settings = SampleEditorProjectSettings()
        # self.snapshot_data = []

    def append_snapshot(self, sample_data: np.ndarray, num_wavelengths: int, loop_tree: LoopedRegion, sample_desc: str, fd_modifiers: List[FrequencyDomainModifier], td_modifiers: List[TimeDomainModifier]):
        new_snapshot_path = f'{len(self.settings.snapshots) + 1:05d}.wav'
        copied_fd_modifiers = [dataclasses.replace(modifier, value_buffer=SnapshotExternalWAVFile(f'{len(self.settings.snapshots) + 1:05d}_FD_{i:05d}.wav', modifier.value_buffer.values.copy())) for i, modifier in enumerate(fd_modifiers)]
        copied_td_modifiers = [dataclasses.replace(modifier, value_buffer=SnapshotExternalWAVFile(f'{len(self.settings.snapshots) + 1:05d}_TD_{i:05d}.wav', modifier.value_buffer.values.copy())) for i, modifier in enumerate(td_modifiers)]
        # self.snapshot_data.append((new_snapshot_path, sample_data.copy()))
        new_snapshot = SampleEditorSnapshot(SnapshotExternalWAVFile(new_snapshot_path, sample_data.copy()), num_wavelengths, loop_tree.deep_copy(), sample_desc, copied_fd_modifiers, copied_td_modifiers)
        self.settings.snapshots.append(new_snapshot)
        return new_snapshot

    def write_project(self):
        assert self.project_folder is not None
        self.project_folder.mkdir(exist_ok=True)

        proj_data_obj = self.settings.to_dict_polymorphic()
        with (self.project_folder / 'project.json').open('w') as proj_file:
            json.dump(proj_data_obj, proj_file)

        for snapshot in self.settings.snapshots:
            snapshot.save(self.project_folder)

        # for rel_path, sample_data in self.snapshot_data:
        #     try:
        #         with (self.project_folder / rel_path).open('xb') as created_data_file:
        #             write_wav_file(created_data_file, sample_data)
        #     except FileExistsError:
        #         pass

    def set_project_folder(self, new_path: pathlib.Path):
        self.project_folder = new_path

        try:
            with (new_path / 'project.json').open('r') as proj_file:
                proj_data = json.load(proj_file)
        except FileNotFoundError:
            self.write_project()
            return
        
        self.settings = SampleEditorProjectSettings.from_dict_polymorphic(proj_data, {'FrequencyModulator': FrequencyModulator}, {'AmplitudeModulator': AmplitudeModulator})
        for snapshot in self.settings.snapshots:
            snapshot.load(self.project_folder)
        
        # self.snapshot_data: List[Tuple[str, np.ndarray]] = []
        # for snapshot in self.settings.snapshots:
        #     frames, sample_rate = read_wav_file(str(self.project_folder / snapshot.path))
        #     self.snapshot_data.append((snapshot.path, frames))





class SampleEditorSynth(CustomSynth):
    def __init__(self, num_wavelengths: int, bank_switch_key: int, effect_map: List[Dict[int, SampleEffect]], sample_resolution: int = 1000):
        super().__init__(output=sd.OutputStream(device=0, samplerate=44100, latency=0.05))
        self.master_sample = np.sin(np.linspace(0.0, num_wavelengths * (2.0 * pi), num_wavelengths * sample_resolution))
        self.master_sample_wavelengths = num_wavelengths
        self.master_sample_edit_mask: Optional[np.ndarray] = None
        self.loop_region_tree = LoopedRegion(None, None, None, [])
        self.sample_resolution = sample_resolution
        self.effect_map = effect_map
        self.fd_modifiers = [FrequencyModulator(SnapshotExternalWAVFile('', np.sin(np.linspace(0.0, 1.0 * (2.0 * pi), 22050, endpoint=False))))]
        self.td_modifiers = [AmplitudeModulator(SnapshotExternalWAVFile('', np.full((22050,), 0.0, dtype=np.float64)))]
        self.editing_modifier_index: Optional[int] = None
        self.modifier_sample_edit_masks: List[Optional[np.ndarray]] = [None] * (len(self.fd_modifiers) + len(self.td_modifiers))
        self.applying_effects = False
        self.current_effects: OrderedDict[int, Tuple[SampleEffect, float]] = OrderedDict()
        self.effects_since_last_checkpoint: List[SampleEffect] = []
        self.edit_min_sample: int = 0
        self.edit_max_sample: int = len(self.master_sample)
        self.bank_switch_key = bank_switch_key
        self.current_bank_index = 0
        self.effect_feather_size = 500
        self.effect_feather_ramp = np.linspace(0.0, 1.0, self.effect_feather_size, endpoint=False)

    def on_key_on(self, instrument: midi.Input, event: KeyOnMessage, oscs: List[CustomOsc]):
        if event.key_num == self.bank_switch_key:
            self.current_bank_index = (self.current_bank_index + 1) % len(self.effect_map)
            print('Switched to bank ' + str(self.current_bank_index))
        elif event.key_num in self.effect_map[self.current_bank_index]:
            new_effect = self.effect_map[self.current_bank_index][event.key_num]
            self.current_effects[event.key_num] = (new_effect, event.velocity / 10.0)
            self.effects_since_last_checkpoint.append(new_effect)
        else:
            note_frequency = get_piano_key_frequency(event.key_num)
            oscs += [SampleRepeatingOsc(self.master_sample, self.master_sample_wavelengths, self.loop_region_tree, [dataclasses.replace(modifier) for modifier in self.fd_modifiers],
                                        [dataclasses.replace(modifier) for modifier in self.td_modifiers], note_frequency, event.velocity / 10.0)]

    def on_key_off(self, instrument: midi.Input, event: KeyOffMessage, oscs: List[CustomOsc]):
        if event.key_num in self.current_effects:
            del self.current_effects[event.key_num]
        else:
            for osc in oscs:
                osc.fade_rate = 5.0

    def update_output(self):
        self.apply_effects(self.current_effects.values())
        super().update_output()

        is_checkpoint = self.applying_effects and len(self.current_effects) == 0
        self.applying_effects = len(self.current_effects) > 0

        if is_checkpoint:
            effect_list = self.effects_since_last_checkpoint
            self.effects_since_last_checkpoint = []
        else:
            effect_list = None

        return is_checkpoint, effect_list

    def apply_effects(self, effects: Iterable[Tuple[SampleEffect, float]]):
        editing_sample = self.master_sample if self.editing_modifier_index is None else (self.fd_modifiers + self.td_modifiers)[self.editing_modifier_index].value_buffer.values
        editing_mask = self.master_sample_edit_mask if self.editing_modifier_index is None else self.modifier_sample_edit_masks[self.editing_modifier_index]
        for effect, magnitude in effects:
            # if self.effect_feather_size is not None and (self.edit_min_sample > 0 or self.edit_max_sample < len(editing_sample)):
            #     begin_slice = slice(self.edit_min_sample, self.edit_min_sample + self.effect_feather_size)
            #     end_slice = slice(self.edit_max_sample - self.effect_feather_size, self.edit_max_sample)
            #     feather_start_region = editing_sample[begin_slice].copy()
            #     feather_stop_region =  editing_sample[end_slice].copy()
            if editing_mask is not None:
                original_sample = editing_sample.copy()

            effect.apply_step(editing_sample, self.sample_resolution, magnitude * effect.sensitivity)

            if editing_mask is not None:
                editing_sample[:] = editing_sample * editing_mask + original_sample * (1.0 - editing_mask)

            # if self.effect_feather_size is not None and (self.edit_min_sample > 0 or self.edit_max_sample < len(editing_sample)):
            #     editing_sample[begin_slice] = editing_sample[begin_slice] * self.effect_feather_ramp + (1.0 - self.effect_feather_ramp) * feather_start_region
            #     editing_sample[end_slice] = editing_sample[end_slice] * self.effect_feather_ramp[::-1] + (1.0 - self.effect_feather_ramp[::-1]) * feather_stop_region

        if self.editing_modifier_index is None:
            max_val = np.max(np.abs(self.master_sample))
            if max_val > 1.0:
                self.master_sample /= max_val

    def set_edit_mask(self, modifier_idx: Optional[int], mask: Optional[np.ndarray], feather_radius: float):
        if modifier_idx is None:
            self.master_sample_edit_mask = (None if mask is None else boolean_mask_feather(mask, feather_radius))
        else:
            self.modifier_sample_edit_masks[modifier_idx] = (None if mask is None else boolean_mask_feather(mask, feather_radius))

        editing_sample = self.master_sample if modifier_idx is None else (self.fd_modifiers + self.td_modifiers)[modifier_idx].value_buffer.values
        if mask is None:
            self.edit_min_sample, self.edit_max_sample = 0, editing_sample.shape[0]
        else:
            nz_elems = np.nonzero(mask)[0]
            if len(nz_elems) >= 1:
                self.edit_min_sample, self.edit_max_sample = nz_elems[0].item(), nz_elems[-1].item() + 1
            else:
                self.edit_min_sample, self.edit_max_sample = 0, editing_sample.shape[0]

    # def set_edit_params(self, min_sample: int, max_sample: int):
    #     editing_sample = self.master_sample if self.editing_modifier_index is None else (self.fd_modifiers + self.td_modifiers)[self.editing_modifier_index].value_buffer.values
    #     self.edit_min_sample, self.edit_max_sample = max(min(min_sample, len(editing_sample)), 0), max(min(max_sample, len(editing_sample)), 0)
    
    def set_master_sample(self, new_sample: np.ndarray, new_num_wavelengths: int):
        self.master_sample_wavelengths = new_num_wavelengths

        self.master_sample = new_sample
        for osc_list in self.active_oscs.values():
            for osc in osc_list:
                osc.sample_buf = self.master_sample
                if osc.sample_offset >= len(self.master_sample):
                    osc.sample_offset = 0

    def set_modifiers(self, fd_modifiers: List[FrequencyDomainModifier], td_modifiers: List[TimeDomainModifier]):
        synth.fd_modifiers = [modifier.deep_copy() for modifier in fd_modifiers]
        synth.td_modifiers = [modifier.deep_copy() for modifier in td_modifiers]

        for osc_list in self.active_oscs.values():
            for osc in osc_list:
                osc.fd_modifiers = [dataclasses.replace(modifier) for modifier in self.fd_modifiers]
                osc.td_modifiers = [dataclasses.replace(modifier) for modifier in self.td_modifiers]

    def resize_master_sample(self, new_num_wavelengths: int, add_mode: sample_editor_native_ui.SampleExtendMode):
        new_sample = np.resize(self.master_sample, (new_num_wavelengths * self.sample_resolution,))

        if len(new_sample) > len(self.master_sample):
            # Looping occurs by default; we only need to consider the other modes
            if add_mode == sample_editor_native_ui.SampleExtendMode.ADD_SILENCE:
                new_sample[len(self.master_sample):] = 0.0
            elif add_mode == sample_editor_native_ui.SampleExtendMode.ADD_SINE_WAVE:
                sine_points = np.sin(np.linspace(-2.0 * np.pi * (len(new_sample) - len(self.master_sample)) / self.sample_resolution, 0.0, len(new_sample) - len(self.master_sample)))
                new_sample[len(self.master_sample):] = sine_points

        self.set_master_sample(new_sample, new_num_wavelengths)

    def get_modifier_sample_length(self, modifier_idx: int):
        value_buf = (self.fd_modifiers + self.td_modifiers)[modifier_idx].value_buffer.values
        return value_buf.shape[0] / self.output_stream.samplerate

    def resize_modifier_sample(self, modifier_idx: int, new_length: float, add_mode: sample_editor_native_ui.SampleExtendMode):
        value_buf = (self.fd_modifiers + self.td_modifiers)[modifier_idx].value_buffer
        new_sample = np.resize(value_buf.values, (int(new_length * self.output_stream.samplerate),))

        if len(new_sample) > len(value_buf.values):
            # Looping occurs by default; we only need to consider the other modes
            if add_mode == sample_editor_native_ui.SampleExtendMode.ADD_SILENCE:
                new_sample[len(value_buf.values):] = 0.0

        value_buf.values = new_sample

        for osc_list in self.active_oscs.values():
            for osc in osc_list:
                (osc.fd_modifiers + osc.td_modifiers)[modifier_idx].value_buffer.values = new_sample

    def add_auto_loop_region(self, sample_range: Tuple[int, int], basis_frequency: float = 440.0):
        current_region = self.loop_region_tree
        current_global_offset = 0.0
        while True:
            sample_start_local_wavelengths = (sample_range[0] / self.sample_resolution) - current_global_offset - (0.0 if current_region.start is None else current_region.start)
            sample_end_local_wavelengths = (sample_range[1] / self.sample_resolution) - current_global_offset - (0.0 if current_region.start is None else current_region.start)

            if any(region for region in current_region.sub_loops if (region.start is not None and (sample_start_local_wavelengths < region.start < sample_end_local_wavelengths))
                                                                    or (region.end is not None and (sample_start_local_wavelengths < region.end < sample_end_local_wavelengths))):
                return

            if sub_region := next((region for region in current_region.sub_loops if (region.start is None or sample_start_local_wavelengths >= region.start) and
                                                                                    (region.end is None or sample_end_local_wavelengths <= region.end)), None):
                current_global_offset += (0.0 if current_region.start is None else current_region.start)
                current_region = sub_region
            else:
                new_region = LoopedRegion(sample_start_local_wavelengths, sample_end_local_wavelengths,
                                        ((sample_range[1] - sample_range[0]) / self.sample_resolution) / basis_frequency, [])
                current_region.sub_loops.append(new_region)
                return new_region

    def set_sample_from_file(self, file_path: pathlib.Path, modifier_idx: Optional[int]):
        sample_data, sample_rate = read_wav_file(str(file_path))
        # TODO: Resample to project sample rate

        if modifier_idx is None:
            # TODO: Prompt for or auto-determine number of wavelengths
            self.set_master_sample(sample_data, self.master_sample_wavelengths)
        else:
            for osc_list in self.active_oscs.values():
                for osc in osc_list:
                    (osc.fd_modifiers + osc.td_modifiers)[modifier_idx].value_buffer.values = sample_data

# test_region = LoopedRegion(None, None, None, [])
# add_auto_loop_region(test_region, (10000, 20000), 1000)
# add_auto_loop_region(test_region, (12000, 18000), 1000)
# add_auto_loop_region(test_region, (8000, 9000), 1000)
# add_auto_loop_region(test_region, (8500, 9500), 1000)

# def visualization_worker(wave_queue: mp.Queue, edit_params_queue: mp.Queue):
#     import matplotlib.pyplot as plt
#     from matplotlib.animation import FuncAnimation

#     wave_graph = plt.figure()
#     wave_axes = None
#     wave_artist = None
#     existing_x_bounds = None
#     def draw_wave(_):
#         nonlocal wave_axes, wave_artist, existing_x_bounds
#         new_wave = None
#         try:
#             while True:
#                 new_wave = wave_queue.get_nowait()
#         except queue.Empty:
#             pass

#         if new_wave is not None:
#             if wave_axes is None:
#                 wave_axes = wave_graph.gca()
#                 wave_artist = wave_axes.plot(np.arange(new_wave.shape[0]), new_wave)[0]
#                 new_x_bound_min, new_x_bound_max = wave_axes.get_xbound()
#                 existing_x_bounds = (int(round(new_x_bound_min)), int(round(new_x_bound_max)))

#             wave_artist.set_ydata(new_wave)

#         new_x_bound_min, new_x_bound_max = wave_axes.get_xbound()
#         new_x_bounds = (int(round(new_x_bound_min)), int(round(new_x_bound_max)))
#         if new_x_bounds != existing_x_bounds:
#             existing_x_bounds = new_x_bounds
#             edit_params_queue.put_nowait(existing_x_bounds)

#         return wave_artist

#     wave_anim = FuncAnimation(wave_graph, draw_wave)
#     wave_anim.resume()
#     plt.show(block=True)

if __name__ == '__main__':
    synth = SampleEditorSynth(num_wavelengths=80, bank_switch_key=77 + 20,
                              effect_map=[{78 + 20: SilenceEffect(),
                                           79 + 20: NonDistortingAmplifyEffect(),
                                           80 + 20: MixWithTriangleWaveEffect(),
                                           81 + 20: MixWithSawtoothWaveEffect(),
                                           82 + 20: MixWithSineWaveEffect(),
                                           83 + 20: MixWithSquareWaveEffect()},
                                          {80 + 20: TremoloEffect(50.0),
                                           81 + 20: VibratoEffect(20.0),
                                           82 + 20: FractionalWavelengthEffect(2),
                                           83 + 20: NoiseEffect(), 84 + 20: QuantizeEffect(20.0),
                                           85 + 20: PowerFadeEffect(),
                                           86 + 20: PowerStrengthenEffect(),
                                           87 + 20: SimpleDistortEffect(),
                                           88 + 20: SmoothingEffect(5)}], sample_resolution=1000)

    proj_manager = SampleEditorProjectManager()
    proj_manager.append_snapshot(synth.master_sample, synth.master_sample_wavelengths, synth.loop_region_tree, 'Default sine-wave sample', synth.fd_modifiers, synth.td_modifiers)
    # wave_queue = mp.Queue()
    # edit_params_queue = mp.Queue()
    effects_by_type = {type(effect).__name__: effect for bank_map in synth.effect_map for effect in bank_map.values()}
    all_settings_info = {effect_type: effect.get_settings() for effect_type, effect in effects_by_type.items()}
    initial_setting_values = {effect_type: {setting_key: getattr(effects_by_type[effect_type], setting_key) for setting_key in effect_settings.keys()} for effect_type, effect_settings in all_settings_info.items()}
    proj_manager.settings.effect_setting_values = initial_setting_values

    editor_ui = sample_editor_native_ui.SampleEditorNativeUI(all_settings_info)
    editor_ui.load_project_data(None, proj_manager.settings.snapshots, proj_manager.settings.effect_setting_values)
    # editor_ui.update_current_sample(proj_manager.settings.snapshots[0], True, '')
    # vis_process = mp.Process(target=visualization_worker, args=(wave_queue, edit_params_queue))
    # vis_process.start()
    i = 0
    while True:
        is_checkpoint, effects_since_last_checkpoint = synth.update_output()
        sample_desc = ''

        for event in editor_ui.get_events():
            if event[0] == sample_editor_native_ui.OutgoingMessageType.SET_PROJECT_FOLDER:
                _, new_folder = event
                proj_manager.set_project_folder(new_folder)
                if len(proj_manager.settings.snapshots) > 0:
                    synth.set_master_sample(proj_manager.settings.snapshots[-1].sample_file.values.copy(), proj_manager.settings.snapshots[-1].num_wavelengths)
                    synth.loop_region_tree = proj_manager.settings.snapshots[-1].loop_tree.deep_copy()
                    synth.set_modifiers(proj_manager.settings.snapshots[-1].fd_modifiers, proj_manager.settings.snapshots[-1].td_modifiers)

                for effect_name, effect_settings in proj_manager.settings.effect_setting_values.items():
                    for setting_key, setting_value in effect_settings.items():
                        setattr(effects_by_type[effect_name], setting_key, setting_value)

                editor_ui.load_project_data(new_folder, proj_manager.settings.snapshots, proj_manager.settings.effect_setting_values)
            elif event[0] == sample_editor_native_ui.OutgoingMessageType.SET_EDIT_SAMPLES:
                _, modifier_idx, sample_mask, feather_size = event
                print(event)
                synth.set_edit_mask(modifier_idx, sample_mask, feather_size)
            elif event[0] == sample_editor_native_ui.OutgoingMessageType.SET_LOOP_REGIONS:
                _, new_loop_tree = event
                new_loop_tree: LoopedRegion
                synth.loop_region_tree = new_loop_tree
            elif event[0] == sample_editor_native_ui.OutgoingMessageType.SET_ACTIVE_SNAPSHOT:
                snapshot_index: int
                _, snapshot_index = event
                new_snapshot = proj_manager.settings.snapshots[snapshot_index]
                synth.set_master_sample(new_snapshot.sample_file.values.copy(), new_snapshot.num_wavelengths)
                synth.loop_region_tree = new_snapshot.loop_tree.deep_copy()
                synth.set_modifiers(new_snapshot.fd_modifiers, new_snapshot.td_modifiers)
            elif event[0] == sample_editor_native_ui.OutgoingMessageType.SET_PROJECT_SETTING_VALUE:
                _, setting_key, new_value = event
                setattr(proj_manager.settings, setting_key, new_value)
                print(setting_key + ' was changed to ' + str(new_value) + '.')
            elif event[0] == sample_editor_native_ui.OutgoingMessageType.SET_EFFECT_SETTING_VALUE:
                _, effect_type_name, setting_key, new_value = event
                setattr(effects_by_type[effect_type_name], setting_key, new_value)
                print(setting_key + ' for ' + effect_type_name + ' was changed to ' + str(new_value) + '.')
            elif event[0] == sample_editor_native_ui.OutgoingMessageType.SET_ACTIVE_MODIFIER:
                _, modifier_idx = event
                synth.editing_modifier_index = modifier_idx
            elif event[0] == sample_editor_native_ui.OutgoingMessageType.SET_SAMPLE_SIZE:
                _, new_wavelengths, add_mode = event
                sample_desc = f'Resized sample from {synth.master_sample_wavelengths} to {new_wavelengths} wavelengths with mode {add_mode}.'
                synth.resize_master_sample(new_wavelengths, add_mode)
                is_checkpoint = True
            elif event[0] == sample_editor_native_ui.OutgoingMessageType.SET_MODIFIER_SAMPLE_SIZE:
                _, modifier_idx, new_length, add_mode = event
                sample_desc = f'Resized modifier sample from {synth.get_modifier_sample_length(modifier_idx):.2f} to {new_length:.2f} seconds with mode {add_mode}.'
                synth.resize_modifier_sample(modifier_idx, new_length, add_mode)
                is_checkpoint = True
            elif event[0] == sample_editor_native_ui.OutgoingMessageType.REPLACE_SAMPLE_WITH_FILE:
                _, sample_file_path, modifier_idx = event
                synth.set_sample_from_file(sample_file_path, modifier_idx)
                sample_desc = f'Replaced {"the primary sample" if modifier_idx is None else "a modifier sample"} with {sample_file_path.name}.'
                is_checkpoint = True
            elif event[0] == sample_editor_native_ui.OutgoingMessageType.APPLY_EFFECT_IMMEDIATE:
                _, effect_name, magnitude, steps = event
                for _ in range(steps):
                    synth.apply_effects([(effects_by_type[effect_name], magnitude)])

                sample_desc = f'Applied {effect_name} for {steps} steps with magnitude {magnitude:.2f}.'
                is_checkpoint = True
            elif event[0] == sample_editor_native_ui.OutgoingMessageType.RECORD_START:
                _, record_path = event
                synth.start_record(record_path, 2)
                editor_ui.update_recording_status(True, False, 0.0)
            elif event[0] == sample_editor_native_ui.OutgoingMessageType.RECORD_PAUSE:
                synth.pause_record()
                editor_ui.update_recording_status(True, True, synth.samples_recorded / synth.output_stream.samplerate)
            elif event[0] == sample_editor_native_ui.OutgoingMessageType.RECORD_CONTINUE:
                synth.resume_record()
                editor_ui.update_recording_status(True, False, synth.samples_recorded / synth.output_stream.samplerate)
            elif event[0] == sample_editor_native_ui.OutgoingMessageType.RECORD_STOP:
                synth.stop_record()
                editor_ui.update_recording_status(False, False, None)
            elif event[0] == sample_editor_native_ui.OutgoingMessageType.APPLICATION_EXIT:
                exit(0)


        if is_checkpoint:
            if proj_manager.settings.enable_auto_loop_regions:
                synth.add_auto_loop_region((synth.edit_min_sample, synth.edit_max_sample))

            if effects_since_last_checkpoint is not None:
                sample_desc = 'Applied ' + sentence_from_list([type(effect).__name__ for effect in effects_since_last_checkpoint])

            new_snapshot = proj_manager.append_snapshot(synth.master_sample, synth.master_sample_wavelengths, synth.loop_region_tree, sample_desc, synth.fd_modifiers, synth.td_modifiers)
            if proj_manager.project_folder is not None:
                proj_manager.write_project()

            editor_ui.update_current_sample(new_snapshot, True, (type(effects_since_last_checkpoint[-1]).__name__ if effects_since_last_checkpoint else ''), synth.editing_modifier_index)
        elif i % 10000 == 0 and len(synth.current_effects) > 0:
            temp_snapshot = SampleEditorSnapshot(SnapshotExternalWAVFile(None, synth.master_sample), synth.master_sample_wavelengths, synth.loop_region_tree, '', synth.fd_modifiers, synth.td_modifiers)
            editor_ui.update_current_sample(temp_snapshot, False, '', synth.editing_modifier_index)

        if i % 1000 == 0 and synth.record_stream is not None:
            editor_ui.update_recording_status(True, synth.record_paused, synth.samples_recorded / synth.output_stream.samplerate)
            # wave_queue.put(synth.master_sample)

            # new_edit_params = None
            # try:
            #     while True:wavelengths
            #         new_edit_params = edit_params_queue.get_nowait()
            # except queue.Empty:
            #     pass

            # if new_edit_params is not None:
            #     print(new_edit_params)
            #     synth.set_edit_params(new_edit_params[0], new_edit_params[1])


        i += 1


# osc1 = SampleRepeatingOsc(np.sin(np.linspace(0.0, 1 * (2.0 * pi), 4410)), 1, 449.7)
# buf1 = osc1.play_frames(20)
# osc2 = SampleRepeatingOsc(np.sin(np.linspace(0.0, 1 * (2.0 * pi), 4410)), 1, 449.7)
# buf2 = osc2.play_frames(10)
# buf3 = osc2.play_frames(10)
# print(buf1 - np.concatenate([buf2, buf3]))
# pass
