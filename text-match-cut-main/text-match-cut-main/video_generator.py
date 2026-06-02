import os
import random
import time
import traceback
import uuid
import math

import matplotlib.font_manager as fm
import numpy as np
from PIL import Image
from scipy.io import wavfile
from moviepy import ImageSequenceClip, AudioFileClip, CompositeAudioClip, concatenate_audioclips
from moviepy.video.VideoClip import ColorClip, VideoClip
from moviepy.video.compositing.CompositeVideoClip import CompositeVideoClip
from moviepy.audio.AudioClip import AudioArrayClip

from config import (
    UPLOAD_FOLDER, FONT_DIR, MIN_LINES, MAX_LINES, VERTICAL_SPREAD_FACTOR,
    RADIAL_SHARPNESS_RADIUS_FACTOR, UNIQUE_TEXT_COUNT, FONT_SIZE_RATIO,
    MAX_FONT_RETRIES_PER_FRAME, ENABLE_CAMERA_SHUTTER,
    CAMERA_SHUTTER_DURATION_MS, CAMERA_SHUTTER_FLASH_INTENSITY,
    CAMERA_SHUTTER_SOUND_VOLUME, CAMERA_SHUTTER_INTERVAL_SECONDS
)
from utils import get_random_font, FontLoadError, FontDrawError
from text_generator import generate_vision_text_snippet, generate_random_text_snippet
from image_processor import create_text_image_frame
from audio_generator import create_match_cut_audio_file, get_match_cut_audio_array, create_camera_shutter_audio_array

def apply_pan_zoom(base_img, target_width, target_height, center_x, center_y,
                   num_frames, zoom_start=0.75, zoom_end=1.0):
    """
    Ken Burns effect: generates `num_frames` frames by smoothly panning
    and zooming from a wide view toward (center_x, center_y) on base_img.

    base_img: PIL Image (should be larger than target_width x target_height)
    center_x, center_y: focal point on the base_img to zoom toward
    Returns: list of numpy arrays (frames)
    """
    img_w, img_h = base_img.size
    frames = []

    for i in range(num_frames):
        t = i / max(num_frames - 1, 1)  # 0.0 → 1.0
        # Ease-in-out curve for smoother motion
        t_ease = 0.5 - 0.5 * math.cos(math.pi * t)

        zoom = zoom_start + (zoom_end - zoom_start) * t_ease
        crop_w = int(target_width / zoom)
        crop_h = int(target_height / zoom)

        # Pan: start slightly offset, end centered on target
        # Start position: offset from center by 15% of image size
        start_cx = img_w * 0.5
        start_cy = img_h * 0.4
        end_cx = min(max(center_x, crop_w // 2), img_w - crop_w // 2)
        end_cy = min(max(center_y, crop_h // 2), img_h - crop_h // 2)

        cx = start_cx + (end_cx - start_cx) * t_ease
        cy = start_cy + (end_cy - start_cy) * t_ease

        # Clamp crop region to image bounds
        x1 = int(max(0, cx - crop_w // 2))
        y1 = int(max(0, cy - crop_h // 2))
        x2 = int(min(img_w, x1 + crop_w))
        y2 = int(min(img_h, y1 + crop_h))

        # Adjust if we hit edges
        if x2 - x1 < crop_w:
            x1 = max(0, x2 - crop_w)
        if y2 - y1 < crop_h:
            y1 = max(0, y2 - crop_h)

        cropped = base_img.crop((x1, y1, x2, y2))
        resized = cropped.resize((target_width, target_height), Image.LANCZOS)
        frames.append(np.array(resized))

    return frames


def ease_in_out(t: float) -> float:
    """
    Smooth cubic ease-in-out blending curve.
    """
    return t * t * (3 - 2 * t)


def create_camera_shutter_overlay_clip(size, duration_ms=120, fps=30, flash_intensity=0.35):
    """
    Create a reusable camera shutter overlay clip.

    The returned clip can be inserted between two clips or composited over
    an existing clip. It uses a fast shutter close, a brief flash, and a
    cinematic re-open using smooth easing.
    """
    width, height = size
    duration = duration_ms / 1000.0

    def shutter_mask_frame(t):
        # This mask values control black overlay opacity. 0 = transparent, 1 = opaque.
        progress = np.clip(t / duration, 0.0, 1.0)

        if progress < 0.45:
            mask_strength = ease_in_out(progress / 0.45)
        elif progress < 0.55:
            mask_strength = 1.0
        else:
            mask_strength = 1.0 - ease_in_out((progress - 0.55) / 0.45)

        # Create a circular iris fade to simulate a camera shutter closing.
        y = np.linspace(-1.0, 1.0, height)[:, None]
        x = np.linspace(-1.0, 1.0, width)[None, :]
        radius = np.sqrt(x**2 + y**2) / np.sqrt(2)
        aperture = np.clip(1.0 - mask_strength * 0.95, 0.0, 1.0)
        mask = np.where(radius < aperture, 0.0, 1.0).astype(np.float32)

        # When the shutter is fully closed, force a total blackout.
        if progress >= 0.45 and progress <= 0.55:
            mask[:] = 1.0
        return mask

    def flash_mask_frame(t):
        progress = np.clip(t / duration, 0.0, 1.0)
        flash_value = 0.0

        if 0.4 <= progress <= 0.6:
            flash_value = flash_intensity * np.sin(np.pi * (progress - 0.4) / 0.2)
            flash_value = np.clip(flash_value, 0.0, flash_intensity)

        return np.full((height, width), flash_value, dtype=np.float32)

    black_mask = VideoClip(frame_function=shutter_mask_frame, is_mask=True, duration=duration)
    black_overlay = ColorClip((width, height), color=(0, 0, 0), duration=duration).with_mask(black_mask)

    flash_mask = VideoClip(frame_function=flash_mask_frame, is_mask=True, duration=duration)
    flash_overlay = ColorClip((width, height), color=(255, 255, 255), duration=duration).with_mask(flash_mask)

    transition_clip = CompositeVideoClip([black_overlay, flash_overlay], size=(width, height)).with_duration(duration)
    transition_clip = transition_clip.with_fps(fps)
    return transition_clip


def get_shutter_start_times(total_duration, interval_seconds=1.2):
    """Compute shutter transition start times across the video duration."""
    if total_duration <= 0:
        return []

    start_times = []
    current = interval_seconds
    while current < total_duration:
        start_times.append(current)
        current += interval_seconds
    if not start_times and total_duration > 0:
        start_times = [max(0.25, total_duration * 0.5)]
    return start_times


def generate_video(params):
    """Generates the video based on input parameters."""
    width = params['width']
    height = params['height']
    fps = params['fps']
    duration_seconds = params['duration']
    highlighted_text = params['highlighted_text']
    highlight_color = params['highlight_color']
    text_color = params['text_color']
    background_color = params['background_color']
    blur_type = params['blur_type']
    blur_radius = params['blur_radius']
    
    api_provider = params.get('api_provider', 'none')
    api_key = params.get('api_key', '')
    image_path = params.get('image_path', None)
    ollama_model = params.get('ollama_model', 'llava')
    cinematic_effect = params.get('cinematic_effect', False)
    frame_style = params.get('frame_style', 'classic')
    pan_zoom = params.get('pan_zoom', False)
    sound_effect = params.get('sound_effect', 'combo')
    enable_camera_shutter = params.get('enable_camera_shutter', False)
    camera_shutter_duration_ms = params.get('camera_shutter_duration_ms', 120)
    camera_flash_intensity = params.get('camera_flash_intensity', 0.35)
    camera_sound_volume = params.get('camera_sound_volume', 0.9)
    scrape_urls = params.get('scrape_urls_for_capture', [])

    print(f"Starting video generation with params: {params}")

    font_paths = []
    if FONT_DIR and os.path.isdir(FONT_DIR):
        print(f"Looking for fonts in specified directory: {FONT_DIR}")
        for filename in os.listdir(FONT_DIR):
            if filename.lower().endswith((".ttf", ".otf")):
                font_paths.append(os.path.join(FONT_DIR, filename))
    else:
        print("FONT_DIR not specified or invalid, searching system fonts...")
        try:
            font_paths = fm.findSystemFonts(fontpaths=None, fontext='ttf')
        except Exception as e:
            print(f"Error finding system fonts: {e}")

    if not font_paths:
        print("ERROR: No fonts found in font dir or system. Cannot proceed.")
        return None, "No fonts found. Please add fonts to the 'fonts' directory or install system fonts."

    print(f"Found {len(font_paths)} potential fonts.")

    text_snippets_pool = []
    
    # Skip text snippet generation for web_search mode — it uses browser screenshots instead
    if frame_style == 'web_search' and scrape_urls:
        print("Web screenshot mode: skipping text snippet generation.")
    elif params.get('text_source_mode') == 'manual':
        print("Using custom manual text entries for video generation...")
        custom_blocks = params.get('custom_texts', [])
        highlighted_lower = highlighted_text.strip().lower()
        
        for idx, block in enumerate(custom_blocks):
            raw_lines = [line.strip() for line in block.split('\n') if line.strip()]
            
            # Find the line containing the highlight
            highlight_index = -1
            for l_idx, line in enumerate(raw_lines):
                if highlighted_lower in line.lower():
                    highlight_index = l_idx
                    # Ensure exact case match for highlight token within the block
                    if highlighted_text not in line:
                        start_idx = line.lower().index(highlighted_lower)
                        raw_lines[l_idx] = line[:start_idx] + highlighted_text + line[start_idx + len(highlighted_text):]
                    break
            
            if highlight_index != -1:
                text_snippets_pool.append({"lines": raw_lines, "highlight_index": highlight_index})
                print(f"Block {idx+1}: Successfully processed custom text with {len(raw_lines)} lines. Highlight line: {highlight_index}.")
            else:
                print(f"Block {idx+1}: Highlighted text not found in lines.")
                
        if not text_snippets_pool:
            return None, f"Highlighted text '{highlighted_text}' not found in any of the custom text blocks."
    else:
        print(f"Generating text snippets (Provider: {api_provider})...")
        generation_attempts = 0
        max_generation_attempts = UNIQUE_TEXT_COUNT * 3

        while len(text_snippets_pool) < UNIQUE_TEXT_COUNT and generation_attempts < max_generation_attempts:
            generation_attempts += 1
            lines = None
            hl_index = -1
            
            if api_provider != 'none':
                print(f"  Attempting Vision/AI text generation (provider: {api_provider}, attempt: {generation_attempts})...")
                lines, hl_index = generate_vision_text_snippet(api_provider, api_key, highlighted_text, MIN_LINES, MAX_LINES, image_path, ollama_model)
                
                if lines is None or hl_index == -1:
                    print("    Vision/AI generation failed or invalid. Will retry or use random.")
                    time.sleep(0.5)
                    if generation_attempts >= max_generation_attempts:
                        print("    Vision/AI failed repeatedly, falling back to random.")
                        lines, hl_index = generate_random_text_snippet(highlighted_text, MIN_LINES, MAX_LINES)
                else:
                    print(f"    AI snippet generated successfully ({len(lines)} lines).")
            else:
                print("  Generating random text snippet...")
                lines, hl_index = generate_random_text_snippet(highlighted_text, MIN_LINES, MAX_LINES)

            if lines and hl_index != -1:
                text_snippets_pool.append({"lines": lines, "highlight_index": hl_index})

    if not text_snippets_pool:
        print("ERROR: Failed to generate any text snippets (AI or random).")
        return None, "Failed to generate text content for the video."

    print(f"Generated {len(text_snippets_pool)} text snippets for the pool.")

    total_frames = int(fps * duration_seconds)
    font_size = int(height * FONT_SIZE_RATIO)
    
    print(f"\nVideo Settings: {width}x{height} @ {fps}fps, {duration_seconds}s ({total_frames} frames)")
    print(f"Text Settings: Highlight='{highlighted_text}', Size={font_size}px")
    print(f"Effect Settings: BlurType='{blur_type}', BlurRadius={blur_radius}, HighlightColor='{highlight_color}'")

    # ============================================================
    #  SCREENSHOT-BASED WEB FRAME MODE
    # ============================================================
    if frame_style == 'web_search' and scrape_urls:
        from browser_capture import capture_highlighted_screenshots

        print("\nUsing real web screenshot mode...")
        all_screenshots = []
        for url in scrape_urls:
            print(f"  Capturing screenshots from: {url}")
            shots, err = capture_highlighted_screenshots(
                url, highlighted_text,
                viewport_width=width, viewport_height=height,
                max_screenshots=10
            )
            if err:
                print(f"    Warning: {err}")
                continue
            if shots:
                all_screenshots.extend(shots)

        if not all_screenshots:
            return None, f"Could not capture any screenshots with '{highlighted_text}' from the provided URLs."

        print(f"  Total screenshots captured: {len(all_screenshots)}")

        # Calculate how many sub-frames each screenshot gets
        frames_per_shot = max(1, total_frames // len(all_screenshots))
        leftover = total_frames - (frames_per_shot * len(all_screenshots))

        frames = []
        for shot_idx, shot in enumerate(all_screenshots):
            img = shot['image']
            bbox = shot['highlight_bbox']

            # How many frames for this shot (last one gets leftover)
            n_frames = frames_per_shot + (leftover if shot_idx == len(all_screenshots) - 1 else 0)

            if pan_zoom and n_frames > 1:
                # The screenshot is at 2x device_scale_factor, so coords need scaling
                scale = img.width / width
                cx = int(bbox['centerX'] * scale)
                cy = int(bbox['centerY'] * scale)

                pz_frames = apply_pan_zoom(
                    img, width, height, cx, cy,
                    num_frames=n_frames,
                    zoom_start=0.65, zoom_end=1.0
                )
                frames.extend(pz_frames)
            else:
                # Static: just resize and repeat
                resized = img.resize((width, height), Image.LANCZOS)
                frame_np = np.array(resized)
                frames.extend([frame_np] * n_frames)

            if (shot_idx + 1) % 3 == 0 or shot_idx == len(all_screenshots) - 1:
                print(f"  Progress: {len(frames)}/{total_frames} frames generated...")

        # Trim to exact total_frames
        frames = frames[:total_frames]

    # ============================================================
    #  CLASSIC TEXT RENDERING MODE
    # ============================================================
    else:
        frames = []
        failed_fonts = set()
        print("\nGenerating frames...")
        frame_num = 0
        while frame_num < total_frames:
            snippet = random.choice(text_snippets_pool)
            current_lines = snippet["lines"]
            highlight_idx = snippet["highlight_index"]

            font_retries = 0
            frame_generated = False
            while font_retries < MAX_FONT_RETRIES_PER_FRAME:
                current_font_path = get_random_font(font_paths, exclude_list=failed_fonts)
                if current_font_path is None:
                    return None, "No usable fonts available after multiple attempts."

                try:
                    if pan_zoom:
                        render_w, render_h = width * 2, height * 2
                        render_font_size = font_size * 2
                    else:
                        render_w, render_h = width, height
                        render_font_size = font_size

                    img = create_text_image_frame(
                        render_w, render_h,
                        current_lines, highlight_idx, highlighted_text,
                        current_font_path, render_font_size,
                        text_color, background_color, highlight_color,
                        blur_type, blur_radius, RADIAL_SHARPNESS_RADIUS_FACTOR,
                        VERTICAL_SPREAD_FACTOR,
                        cinematic_effect=cinematic_effect
                    )

                    if pan_zoom:
                        # Pan & zoom toward center (highlighted text is always centered)
                        pz_frames = apply_pan_zoom(
                            img, width, height,
                            render_w // 2, render_h // 2,
                            num_frames=max(1, fps),  # 1 second of pan-zoom per snippet
                            zoom_start=0.7, zoom_end=1.0
                        )
                        for pzf in pz_frames:
                            if frame_num >= total_frames:
                                break
                            frames.append(pzf)
                            frame_num += 1
                    else:
                        frame_np = np.array(img)
                        frames.append(frame_np)
                        frame_num += 1

                    frame_generated = True
                    break

                except (FontLoadError, FontDrawError) as e:
                    print(f"    Warning: Font '{os.path.basename(current_font_path)}' failed for frame {frame_num + 1}. ({e}). Retrying with another font.")
                    failed_fonts.add(current_font_path)
                    font_retries += 1
                    if len(failed_fonts) >= len(font_paths):
                         print(f"    ERROR: All available fonts failed for frame {frame_num + 1}. Trying system fallback once more.")
                         fallback_font = get_random_font([], exclude_list=failed_fonts)
                         if fallback_font and fallback_font not in failed_fonts:
                              failed_fonts.add(fallback_font)
                              font_retries = 0
                              print(f"    Attempting frame {frame_num + 1} with fallback font: {fallback_font}")
                              continue
                         else:
                              print(f"    ERROR: Even fallback font failed or wasn't found. Skipping frame {frame_num + 1}.")
                              frame_generated = False
                              break

                except Exception as e:
                    print(f"    ERROR: Unexpected error generating frame {frame_num + 1} with font {os.path.basename(current_font_path)}: {e}")
                    traceback.print_exc()
                    failed_fonts.add(current_font_path)
                    font_retries += 1

            if not frame_generated:
                print(f"ERROR: Failed to generate Frame {frame_num + 1} after {MAX_FONT_RETRIES_PER_FRAME} font attempts. Stopping video generation.")
                return None, f"Failed to generate frame {frame_num + 1}. Font issues likely. Check font compatibility."

            if frame_num % max(1, total_frames // 10) == 0 or frame_num == total_frames:
                 print(f"  Progress: {frame_num}/{total_frames} frames generated...")

    if not frames:
        print("ERROR: No frames were generated. Cannot create video.")
        return None, "No frames were generated, possibly due to persistent font errors."

    if len(frames) < total_frames:
        print(f"Warning: Only {len(frames)}/{total_frames} frames were generated due to errors. Video will be shorter.")

    unique_id = uuid.uuid4()
    output_filename = f"text_match_cut_{unique_id}.mp4"
    output_path = os.path.join(UPLOAD_FOLDER, output_filename)

    print(f"\nCompiling video to {output_path}...")
    try:
        if not isinstance(frames[0], np.ndarray):
             frames = [np.array(f) for f in frames]

        clip = ImageSequenceClip(frames, fps=fps)
        
        base_audio = None
        if sound_effect != 'none':
            try:
                print(f"Adding match cut sound effect: {sound_effect}...")
                
                # Create a full audio track with the effect positioned at offset
                audio_array = get_match_cut_audio_array(
                    effect_type=sound_effect,
                    duration=0.6,
                    offset=0.2,
                    total_duration=duration_seconds,
                    sample_rate=44100,
                    frame_rate=fps if sound_effect in ('combo', 'frame_pulse') else None
                )
                print(f"Audio array created: shape={audio_array.shape}, dtype={audio_array.dtype}")
                
                # Convert to 16-bit for saving
                audio_int16 = (audio_array * 32767).astype(np.int16)
                
                # Save as WAV file
                temp_audio_id = str(uuid.uuid4())[:8]
                temp_audio_path = os.path.join(UPLOAD_FOLDER, f"temp_audio_{temp_audio_id}.wav")
                
                wavfile.write(temp_audio_path, 44100, audio_int16)
                print(f"Temporary audio file saved: {temp_audio_path}")
                
                # Load the audio and set it on the clip
                audio_clip = AudioFileClip(temp_audio_path)
                print(f"Audio clip loaded. Duration: {audio_clip.duration}s")
                
                clip = clip.with_audio(audio_clip)
                base_audio = clip.audio
                print(f"Match cut sound effect ({sound_effect}) added successfully!")
                
            except Exception as e:
                print(f"Warning: Could not add match cut audio: {e}")
                import traceback as tb
                tb.print_exc()
                print("Continuing without audio...")
        else:
            print("Skipping audio (sound_effect is 'none')")

        if enable_camera_shutter:
            try:
                print("Adding camera shutter overlay transitions...")
                shutter_clip = create_camera_shutter_overlay_clip(
                    (width, height),
                    duration_ms=camera_shutter_duration_ms,
                    fps=fps,
                    flash_intensity=camera_flash_intensity
                )
                shutter_times = get_shutter_start_times(duration_seconds, CAMERA_SHUTTER_INTERVAL_SECONDS)
                shutter_overlays = [shutter_clip.with_start(start) for start in shutter_times]

                if shutter_overlays:
                    composite_clips = [clip] + shutter_overlays
                    clip = CompositeVideoClip(composite_clips, size=(width, height))
                    clip = clip.with_duration(duration_seconds)

                    shutter_audio_array = create_camera_shutter_audio_array(
                        duration_seconds,
                        shutter_times=shutter_times,
                        sample_rate=44100,
                        volume=camera_sound_volume
                    )
                    shutter_audio_clip = AudioArrayClip(shutter_audio_array, fps=44100).with_duration(duration_seconds)

                    if base_audio is not None:
                        clip = clip.with_audio(CompositeAudioClip([base_audio, shutter_audio_clip]))
                    else:
                        clip = clip.with_audio(shutter_audio_clip)

                    print(f"Camera shutter overlay transitions added at times: {shutter_times}")
                else:
                    print("No shutter start times were generated; skipping shutter overlay.")
            except Exception as e:
                print(f"Warning: Could not add camera shutter overlay: {e}")
                traceback.print_exc()
                print("Continuing without shutter transitions...")

        # Write video
        print(f"Writing video to disk with audio...")
        
        # Build video write parameters
        write_params = {
            'codec': 'libx264',
            'preset': 'medium',
            'fps': fps,
            'threads': max(1, os.cpu_count() // 2),
            'logger': None,
        }
        
        # Add audio codec if audio is present
        if sound_effect != 'none' and clip.audio is not None:
            write_params['audio_codec'] = 'mp3'  # Use mp3 for better compatibility
        
        clip.write_videofile(output_path, **write_params)

        clip.close()
        print(f"\nVideo saved successfully as '{output_filename}'")

        if failed_fonts:
            print("\nFonts that caused errors during generation:")
            for ff in sorted(list(failed_fonts)):
                print(f" - {os.path.basename(ff)}")

        return output_filename, None

    except Exception as e:
        print(f"\nError during video writing: {e}")
        traceback.print_exc()
        error_message = f"Error during video writing: {e}. Check server logs and FFmpeg installation/codec support (libx264)."
        if os.path.exists(output_path):
            try:
                os.remove(output_path)
            except OSError:
                pass
        return None, error_message
