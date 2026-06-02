import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageColor
from utils import FontLoadError, FontDrawError

def add_noise_texture(img, intensity=0.06):
    """Adds a subtle film grain/paper texture noise to the image."""
    img_array = np.array(img).astype(np.float32)
    noise = np.random.normal(0, intensity * 255, img_array.shape)
    noisy_img = np.clip(img_array + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy_img)

def draw_torn_rectangle(draw, bbox, fill_color, jaggedness=5, segment_length=10):
    """Draws a rectangle with jagged, randomized edges to look like torn paper."""
    x1, y1, x2, y2 = bbox
    points = []
    for x in range(int(x1), int(x2), segment_length):
        points.append((x, y1 + random.randint(-jaggedness, jaggedness)))
    for y in range(int(y1), int(y2), segment_length):
        points.append((x2 + random.randint(-jaggedness, jaggedness), y))
    for x in range(int(x2), int(x1), -segment_length):
        points.append((x, y2 + random.randint(-jaggedness, jaggedness)))
    for y in range(int(y2), int(y1), -segment_length):
        points.append((x1 + random.randint(-jaggedness, jaggedness), y))
    draw.polygon(points, fill=fill_color)


def create_radial_blur_mask(width, height, center_x, center_y, sharp_radius, fade_radius):
    """Creates a grayscale mask for radial blur (sharp center, fades out)."""
    mask = Image.new('L', (width, height), 0)
    draw = ImageDraw.Draw(mask)
    draw.ellipse(
        (center_x - sharp_radius, center_y - sharp_radius,
         center_x + sharp_radius, center_y + sharp_radius),
        fill=255
    )
    blur_amount = max(0.1, (fade_radius - sharp_radius) / 3.5)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=blur_amount))
    return mask

def create_text_image_frame(width, height, text_lines, highlight_line_index, highlighted_text,
                            font_path, font_size, text_color, bg_color, highlight_color,
                            blur_type, blur_radius, radial_sharp_radius_factor, vertical_spread_factor,
                            cinematic_effect=False):
    """Creates a single frame image with centered highlight and multi-line text."""
    try:
        font = ImageFont.truetype(font_path, font_size)
        bold_font = font
        common_bold_suffixes = ["bd.ttf", "-Bold.ttf", "b.ttf", "_Bold.ttf", " Bold.ttf"]
        base_name, _ = os.path.splitext(font_path)
        for suffix in common_bold_suffixes:
            potential_bold_path = base_name.replace("Regular", "").replace("regular", "") + suffix
            if os.path.exists(potential_bold_path):
                try:
                    bold_font = ImageFont.truetype(potential_bold_path, font_size)
                    break
                except IOError:
                    continue
            potential_bold_path = base_name + suffix
            if os.path.exists(potential_bold_path):
                try:
                    bold_font = ImageFont.truetype(potential_bold_path, font_size)
                    break
                except IOError:
                    continue

    except IOError as e:
        raise FontLoadError(f"Failed to load font: {font_path}") from e
    except Exception as e:
        raise FontLoadError(f"Unexpected error loading font {font_path}: {e}") from e

    try:
        try:
             ascent, descent = font.getmetrics()
             metric_height = ascent + abs(descent)
             line_height = int(metric_height * vertical_spread_factor)
        except AttributeError:
             bbox_line_test = font.getbbox("Ay", anchor="lt")
             line_height = int((bbox_line_test[3] - bbox_line_test[1]) * vertical_spread_factor)
        if line_height <= font_size * 0.8:
            line_height = int(font_size * 1.2 * vertical_spread_factor)

        highlight_width_bold = bold_font.getlength(highlighted_text)
        highlight_bbox_h = bold_font.getbbox(highlighted_text, anchor="lt")
        highlight_height_bold = highlight_bbox_h[3] - highlight_bbox_h[1]
        if highlight_width_bold <= 0 or highlight_height_bold <= 0:
             highlight_height_bold = int(font_size * 1.1)
             if highlight_width_bold <=0: highlight_width_bold = len(highlighted_text) * font_size * 0.6

        highlight_target_x = (width - highlight_width_bold) / 2
        highlight_target_y = (height - highlight_height_bold) / 2

        block_start_y = highlight_target_y - (highlight_line_index * line_height)

        highlight_line_full_text = text_lines[highlight_line_index]
        prefix_text = ""
        suffix_text = ""
        highlight_found_in_line = False
        try:
            start_index = highlight_line_full_text.index(highlighted_text)
            end_index = start_index + len(highlighted_text)
            prefix_text = highlight_line_full_text[:start_index]
            suffix_text = highlight_line_full_text[end_index:]
            highlight_found_in_line = True
        except ValueError: pass

        prefix_width_regular = font.getlength(prefix_text)
        bg_highlight_line_start_x = highlight_target_x - prefix_width_regular

    except AttributeError: raise FontDrawError("Font lacks methods.")
    except Exception as e: raise FontDrawError(f"Measurement fail: {e}") from e

    img_base = Image.new('RGB', (width, height), color=bg_color)
    draw_base = ImageDraw.Draw(img_base)
    try:
        current_y = block_start_y
        for i, line in enumerate(text_lines):
            line_x = 0.0
            if i == highlight_line_index and highlight_found_in_line:
                line_x = bg_highlight_line_start_x
            else:
                line_width = font.getlength(line)
                line_x = (width - line_width) / 2
            draw_base.text((line_x, current_y), line, font=font, fill=text_color, anchor="lt")
            current_y += line_height
    except Exception as e: raise FontDrawError(f"Base draw fail: {e}") from e

    img_blurred = None
    padding_for_blur = int(blur_radius * 3)

    if blur_type == 'gaussian' and blur_radius > 0:
        try:
            padded_width = width + 2 * padding_for_blur
            padded_height = height + 2 * padding_for_blur
            img_padded = Image.new('RGB', (padded_width, padded_height), color=bg_color)
            img_padded.paste(img_base, (padding_for_blur, padding_for_blur))
            img_padded_blurred = img_padded.filter(ImageFilter.GaussianBlur(radius=blur_radius))
            img_blurred = img_padded_blurred.crop((padding_for_blur, padding_for_blur,
                                                  padding_for_blur + width, padding_for_blur + height))
        except Exception as e:
            print(f"Error during padded Gaussian blur: {e}. Falling back to direct blur.")
            img_blurred = img_base.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    elif blur_type == 'radial' and blur_radius > 0:
        img_sharp = Image.new('RGB', (width, height), color=bg_color)
        draw_sharp = ImageDraw.Draw(img_sharp)
        try:
            current_y = block_start_y
            for i, line in enumerate(text_lines):
                if i == highlight_line_index and highlight_found_in_line:
                    prefix_x = highlight_target_x - prefix_width_regular
                    draw_sharp.text((prefix_x, current_y), prefix_text, font=font, fill=text_color, anchor="lt")
                    highlight_width_regular = font.getlength(highlighted_text)
                    draw_sharp.text((highlight_target_x, current_y), highlighted_text, font=font, fill=text_color, anchor="lt")
                    suffix_x = highlight_target_x + highlight_width_regular
                    draw_sharp.text((suffix_x, current_y), suffix_text, font=font, fill=text_color, anchor="lt")
                else:
                    line_width = font.getlength(line)
                    line_x = (width - line_width) / 2
                    draw_sharp.text((line_x, current_y), line, font=font, fill=text_color, anchor="lt")
                current_y += line_height
        except Exception as e:
             raise FontDrawError(f"Failed sharp text draw (parts): {e}") from e

        img_fully_blurred = img_base.filter(ImageFilter.GaussianBlur(radius=blur_radius * 1.5))
        sharp_center_radius = min(width, height) * radial_sharp_radius_factor
        fade_radius = sharp_center_radius + max(width, height) * 0.15
        mask = create_radial_blur_mask(width, height, width / 2, height / 2, sharp_center_radius, fade_radius)
        img_blurred = Image.composite(img_sharp, img_fully_blurred, mask)

    else:
        img_blurred = img_base.copy()

    final_img = img_blurred
    if cinematic_effect:
        final_img = add_noise_texture(final_img, intensity=0.06)

    overlay = Image.new('RGBA', (width, height), (0,0,0,0))
    draw_overlay = ImageDraw.Draw(overlay)
    
    try:
        padding = font_size * 0.15
        bbox = [
            highlight_target_x - padding, highlight_target_y - padding,
            highlight_target_x + highlight_width_bold + padding, highlight_target_y + highlight_height_bold + padding
        ]
        
        if cinematic_effect:
            shadow_offset = font_size * 0.08
            shadow_bbox = [b + shadow_offset for b in bbox]
            draw_torn_rectangle(draw_overlay, shadow_bbox, fill_color=(0,0,0, 150), jaggedness=6)
            
            try:
                rgb_highlight = ImageColor.getrgb(highlight_color)
            except ValueError:
                rgb_highlight = (255, 255, 0)
            rgba_highlight = rgb_highlight + (255,)
            
            draw_torn_rectangle(draw_overlay, bbox, fill_color=rgba_highlight, jaggedness=4)
        else:
            draw_overlay.rectangle([(bbox[0], bbox[1]), (bbox[2], bbox[3])], fill=highlight_color)

        draw_overlay.text(
            (highlight_target_x, highlight_target_y),
            highlighted_text,
            font=bold_font,
            fill=text_color,
            anchor="lt"
        )
        final_img.paste(overlay, (0,0), overlay)
    except Exception as e:
         raise FontDrawError(f"Failed final highlight draw: {e}") from e

    return final_img
