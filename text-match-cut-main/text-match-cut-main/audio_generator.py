"""
Audio Generator for Match Cut Sound Effects

This module generates synthetic match cut sound effects using numpy.
A match cut sound effect is typically a quick "whoosh" or "snap" sound that
emphasizes the transition between scenes.
"""

import numpy as np
from scipy.io import wavfile
import os
import tempfile


def generate_whoosh_sound(duration=0.5, frequency_range=(200, 2000), sample_rate=44100):
    """
    Generate a whoosh sound effect using a simple frequency sweep.
    
    Args:
        duration: Length of the sound in seconds (default 0.5s)
        frequency_range: Tuple of (start_freq, end_freq) for the sweep
        sample_rate: Audio sample rate in Hz (default 44100)
    
    Returns:
        numpy array of audio samples
    """
    samples = int(sample_rate * duration)
    t = np.arange(samples) / sample_rate
    
    # Create a simple frequency sweep (chirp)
    start_freq, end_freq = frequency_range
    # Linear frequency sweep
    freq_t = np.linspace(start_freq, end_freq, samples)
    # Integrate frequency to get phase
    phase = 2 * np.pi * np.cumsum(freq_t) / sample_rate
    whoosh = 0.5 * np.sin(phase)
    
    # Add amplitude envelope (fade in at start, fade out at end)
    fade_samples = int(sample_rate * 0.05)  # 50ms fade
    envelope = np.ones(samples)
    # Fade in
    envelope[:fade_samples] = np.linspace(0, 1, fade_samples)
    # Fade out
    envelope[-fade_samples:] = np.linspace(1, 0, fade_samples)
    
    whoosh = whoosh * envelope
    
    return whoosh.astype(np.float32)


def generate_snap_sound(duration=0.3, sample_rate=44100):
    """
    Generate a sharp snap/click sound effect (high-frequency burst).
    
    Args:
        duration: Length of the sound in seconds (default 0.3s)
        sample_rate: Audio sample rate in Hz (default 44100)
    
    Returns:
        numpy array of audio samples
    """
    samples = int(sample_rate * duration)
    t = np.arange(samples) / sample_rate
    
    # Create a high-frequency burst with rapid decay
    freq = 1500  # Hz
    snap = 0.5 * np.sin(2 * np.pi * freq * t)
    
    # Exponential decay envelope for the snap effect
    decay = np.exp(-10 * t)
    snap = snap * decay
    
    return snap.astype(np.float32)


def generate_frame_pulse_sound(duration=0.04, sample_rate=44100):
    """
    Generate a short per-frame pulse sound for rhythm/transition impact.
    """
    samples = int(sample_rate * duration)
    t = np.arange(samples) / sample_rate
    
    freq = 1200
    pulse = 0.4 * np.sin(2 * np.pi * freq * t)
    envelope = np.ones(samples, dtype=np.float32)
    fade_samples = max(1, int(sample_rate * 0.01))
    envelope[:fade_samples] = np.linspace(0, 1, fade_samples)
    envelope[-fade_samples:] = np.linspace(1, 0, fade_samples)
    pulse *= envelope * np.exp(-8 * t)
    return pulse.astype(np.float32)


def generate_tick_tock_sound(duration=0.6, sample_rate=44100):
    """
    Generate a documentary-style tick/tock rhythm.
    """
    pulse_duration = 0.04
    samples = int(sample_rate * duration)
    full_audio = np.zeros(samples, dtype=np.float32)
    tick = generate_frame_pulse_sound(duration=pulse_duration, sample_rate=sample_rate)
    tock = generate_frame_pulse_sound(duration=pulse_duration, sample_rate=sample_rate)
    
    # Make the tock slightly lower and softer
    t = np.arange(len(tock)) / sample_rate
    tock = tock * 0.7 * np.sin(2 * np.pi * 800 * t)
    tick = tick * np.sin(2 * np.pi * 1200 * np.arange(len(tick)) / sample_rate)
    
    interval = int(sample_rate * 0.15)
    for i, start_sample in enumerate(range(0, samples, interval)):
        end = min(samples, start_sample + len(tick))
        if i % 2 == 0:
            length = end - start_sample
            full_audio[start_sample:end] += tick[:length]
        else:
            length = end - start_sample
            full_audio[start_sample:end] += tock[:length]
    
    max_val = np.max(np.abs(full_audio))
    if max_val > 0:
        full_audio = full_audio / max_val * 0.9
    return full_audio.astype(np.float32)


def generate_shutter_sound(duration=0.12, sample_rate=44100):
    """
    Generate a short mechanical shutter / camera click sound.
    """
    samples = int(sample_rate * duration)
    t = np.arange(samples) / sample_rate

    # Primary shutter strike
    primary = 0.45 * np.sin(2 * np.pi * 2400 * t) * np.exp(-55 * t)
    primary += 0.14 * np.sin(2 * np.pi * 3200 * t) * np.exp(-70 * t)

    # Low-frequency body for weight
    body = 0.12 * np.sin(2 * np.pi * 1100 * t) * np.exp(-22 * t)

    # Secondary fast release click after the initial strike
    release = np.zeros_like(t)
    release_start = int(sample_rate * 0.03)
    if release_start < samples:
        release_t = t[: samples - release_start]
        release[release_start:] = 0.22 * np.sin(2 * np.pi * 2800 * release_t) * np.exp(-90 * release_t)

    shutter = primary + body + release
    envelope = np.exp(-10 * t)
    fade_samples = max(1, int(sample_rate * 0.005))
    fade = np.ones(samples, dtype=np.float32)
    fade[:fade_samples] = np.linspace(0, 1, fade_samples)
    fade[-fade_samples:] = np.linspace(1, 0, fade_samples)
    shutter *= envelope * fade

    max_val = np.max(np.abs(shutter))
    if max_val > 0:
        shutter = shutter / max_val * 0.9

    return shutter.astype(np.float32)


def generate_shutter_track(total_duration, sample_rate=44100, interval=0.45):
    """
    Generate a repeated shutter effect track covering the entire video.
    """
    total_samples = int(total_duration * sample_rate)
    shutter_audio = np.zeros(total_samples, dtype=np.float32)
    shutter = generate_shutter_sound(duration=0.12, sample_rate=sample_rate)
    step = int(sample_rate * interval)
    for start_sample in range(0, total_samples, step):
        end = min(total_samples, start_sample + len(shutter))
        length = end - start_sample
        if length > 0:
            shutter_audio[start_sample:end] += shutter[:length]
    max_val = np.max(np.abs(shutter_audio))
    if max_val > 0:
        shutter_audio = shutter_audio / max_val * 0.9
    return shutter_audio.astype(np.float32)


def create_camera_shutter_audio_array(total_duration, shutter_times=None, sample_rate=44100, volume=0.9):
    """
    Generate a full-duration stereo audio track for repeated camera shutter pulses.
    """
    total_samples = int(total_duration * sample_rate)
    output_audio = np.zeros(total_samples, dtype=np.float32)
    shutter_sound = generate_shutter_sound(duration=0.12, sample_rate=sample_rate)

    if shutter_times is None:
        if total_duration >= 2.5:
            shutter_times = [total_duration * 0.25, total_duration * 0.5, total_duration * 0.75]
        else:
            shutter_times = [total_duration * 0.5]

    for shutter_start in shutter_times:
        start_sample = int(shutter_start * sample_rate)
        end_sample = min(total_samples, start_sample + len(shutter_sound))
        if start_sample < total_samples:
            output_audio[start_sample:end_sample] += shutter_sound[: end_sample - start_sample]

    max_val = np.max(np.abs(output_audio))
    if max_val > 0:
        output_audio = output_audio / max_val * min(1.0, volume)

    stereo_audio = np.stack([output_audio, output_audio], axis=1)
    return np.clip(stereo_audio, -1.0, 1.0).astype(np.float32)


def generate_match_cut_sound(duration=0.6, sample_rate=44100, effect_type='whoosh'):
    """
    Generate a complete match cut sound effect by combining multiple elements.
    
    Args:
        duration: Total length of the sound in seconds (default 0.6s)
        sample_rate: Audio sample rate in Hz (default 44100)
        effect_type: Type of effect - 'whoosh', 'snap', or 'combo' (default 'whoosh')
    
    Returns:
        numpy array of normalized audio samples
    """
    if effect_type == 'snap':
        audio = generate_snap_sound(duration, sample_rate)
    elif effect_type == 'tick_tock':
        audio = generate_tick_tock_sound(duration, sample_rate)
    elif effect_type == 'shutter':
        audio = generate_shutter_sound(duration, sample_rate)
    elif effect_type == 'combo':
        # Combine whoosh and snap for a more impactful effect
        whoosh_duration = duration * 0.7
        whoosh = generate_whoosh_sound(whoosh_duration, (300, 1500), sample_rate)
        
        # Pad whoosh to full duration
        pad_samples = int(sample_rate * (duration - whoosh_duration))
        whoosh = np.pad(whoosh, (0, pad_samples), mode='constant')
        
        # Add snap at the peak
        snap = generate_snap_sound(duration * 0.3, sample_rate)
        snap_start = int(sample_rate * (duration * 0.35))
        snap = np.pad(snap, (snap_start, len(whoosh) - snap_start - len(snap)), mode='constant')
        
        audio = whoosh + snap * 0.5
    else:  # Default whoosh
        audio = generate_whoosh_sound(duration, (400, 1200), sample_rate)
    
    # Normalize to prevent clipping
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val * 0.9
    
    return audio.astype(np.float32)


def create_match_cut_audio_file(output_dir='output', effect_type='whoosh', duration=0.6):
    """
    Create a match cut audio file and save it as a WAV file.
    
    Args:
        output_dir: Directory to save the audio file
        effect_type: Type of effect ('whoosh', 'snap', or 'combo')
        duration: Duration of the sound in seconds
    
    Returns:
        Path to the created audio file
    """
    sample_rate = 44100
    audio = generate_match_cut_sound(duration, sample_rate, effect_type)
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Create a temporary file path
    audio_filename = f"match_cut_effect_{effect_type}.wav"
    audio_path = os.path.join(output_dir, audio_filename)
    
    # Convert to 16-bit integer format for WAV
    audio_int16 = (audio * 32767).astype(np.int16)
    
    # Convert mono to stereo (duplicate to both channels)
    if len(audio_int16.shape) == 1:
        audio_stereo = np.stack([audio_int16, audio_int16], axis=1)
    else:
        audio_stereo = audio_int16
    
    print(f"Saving audio to {audio_path}: shape={audio_stereo.shape}, dtype={audio_stereo.dtype}")
    
    # Save audio file
    wavfile.write(audio_path, sample_rate, audio_stereo)
    
    print(f"Audio file saved successfully")
    return audio_path


def get_match_cut_audio_array(effect_type='whoosh', duration=0.6, offset=0.2, total_duration=5, sample_rate=44100, frame_rate=None):
    """
    Get a complete audio track with the match cut effect positioned at an offset.
    Returns a full audio array that spans the entire video duration.
    
    Args:
        effect_type: Type of effect ('whoosh', 'snap', 'combo', 'frame_pulse', 'tick_tock', or 'shutter')
        duration: Duration of the sound effect in seconds
        offset: Time offset where the effect should start (in seconds)
        total_duration: Total duration of the audio track (matching video duration)
        sample_rate: Sample rate in Hz
        frame_rate: Optional frame rate to generate per-frame pulse rhythm
    
    Returns:
        Numpy array of audio samples (stereo, shape: (num_samples, 2))
    """
    total_samples = int(total_duration * sample_rate)
    full_audio = np.zeros((total_samples, 2), dtype=np.float32)

    if effect_type == 'frame_pulse':
        pulse = generate_frame_pulse_sound(duration=0.03, sample_rate=sample_rate)
        interval = int(sample_rate / max(1, frame_rate or 10))
        for start_sample in range(0, total_samples, interval):
            end_sample = start_sample + len(pulse)
            if end_sample > total_samples:
                end_sample = total_samples
            length = end_sample - start_sample
            if length > 0:
                full_audio[start_sample:end_sample, 0] += pulse[:length]
                full_audio[start_sample:end_sample, 1] += pulse[:length]
        max_val = np.max(np.abs(full_audio))
        if max_val > 0:
            full_audio = full_audio / max_val * 0.9
        return full_audio

    if effect_type == 'shutter':
        shutter_audio = generate_shutter_track(total_duration, sample_rate=sample_rate)
        full_audio[:len(shutter_audio), 0] = shutter_audio
        full_audio[:len(shutter_audio), 1] = shutter_audio
        max_val = np.max(np.abs(full_audio))
        if max_val > 0:
            full_audio = full_audio / max_val * 0.9
        return full_audio

    effect_audio = generate_match_cut_sound(duration, sample_rate, effect_type)
    start_sample = int(offset * sample_rate)
    end_sample = start_sample + len(effect_audio)
    if end_sample <= total_samples:
        full_audio[start_sample:end_sample, 0] += effect_audio
        full_audio[start_sample:end_sample, 1] += effect_audio
    else:
        trim_length = end_sample - total_samples
        full_audio[start_sample:, 0] += effect_audio[:-trim_length]
        full_audio[start_sample:, 1] += effect_audio[:-trim_length]

    if frame_rate is not None:
        pulse = generate_frame_pulse_sound(duration=0.03, sample_rate=sample_rate)
        interval = int(sample_rate / max(1, frame_rate))
        for start_sample in range(0, total_samples, interval):
            end_sample = start_sample + len(pulse)
            if end_sample > total_samples:
                end_sample = total_samples
            length = end_sample - start_sample
            if length > 0:
                full_audio[start_sample:end_sample, 0] += pulse[:length] * 0.35
                full_audio[start_sample:end_sample, 1] += pulse[:length] * 0.35

    max_val = np.max(np.abs(full_audio))
    if max_val > 0:
        full_audio = full_audio / max_val * 0.9

    return full_audio