import os
import uuid
import traceback
from flask import Flask, request, render_template, send_from_directory, url_for, flash, redirect, jsonify

from config import (
    MISTRAL_AVAILABLE, UPLOAD_FOLDER, IMAGE_UPLOAD_FOLDER, FONT_DIR, MAX_CONTENT_LENGTH
)
from video_generator import generate_video, create_camera_shutter_overlay_clip
from url_scraper import scrape_text_blocks, extract_blocks_from_text
from utils import get_random_font
from image_processor import create_text_image_frame
import matplotlib.font_manager as fm

# --- Flask App Setup ---
app = Flask(__name__)
app.config['SECRET_KEY'] = os.urandom(24)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['IMAGE_UPLOAD_FOLDER'] = IMAGE_UPLOAD_FOLDER
app.config['FONT_DIR'] = FONT_DIR
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# --- Flask Routes ---

@app.route('/', methods=['GET'])
def index():
    """Renders the main form page."""
    return render_template('index.html', mistral_available=MISTRAL_AVAILABLE)

@app.route('/generate', methods=['POST'])
def generate():
    """Handles form submission, triggers video generation."""
    temp_image_path = None
    try:
        params = {
            'width': request.form.get('width', default=1024, type=int),
            'height': request.form.get('height', default=1024, type=int),
            'fps': request.form.get('fps', default=10, type=int),
            'duration': request.form.get('duration', default=5, type=int),
            'highlighted_text': request.form.get('highlighted_text', default="Missing Text"),
            'highlight_color': request.form.get('highlight_color', default='#FFFF00'),
            'text_color': request.form.get('text_color', default='#000000'),
            'background_color': request.form.get('background_color', default='#FFFFFF'),
            'blur_type': request.form.get('blur_type', default='gaussian'),
            'blur_radius': request.form.get('blur_radius', default=4.0, type=float),
            'api_provider': request.form.get('ai_provider', default='none'),
            'api_key': request.form.get('api_key', default=''),
            'ollama_model': request.form.get('ollama_model', default='llava'),
            'cinematic_effect': request.form.get('cinematic_effect', default=None) is not None,
            'text_source_mode': request.form.get('text_source_mode', default='generate'),
            'custom_texts': request.form.getlist('custom_texts'),
            'frame_style': request.form.get('frame_style', default='classic'),
            'pan_zoom': request.form.get('pan_zoom', default=None) is not None,
            'sound_effect': request.form.get('sound_effect', default='combo'),
            'enable_camera_shutter': request.form.get('enable_camera_shutter', default=None) is not None,
            'camera_shutter_duration_ms': request.form.get('camera_shutter_duration_ms', default=120, type=int),
            'camera_flash_intensity': request.form.get('camera_flash_intensity', default=0.35, type=float),
            'camera_sound_volume': request.form.get('camera_sound_volume', default=0.9, type=float),
        }

        if params['text_source_mode'] == 'manual':
            custom_text = request.form.get('custom_text', '')
            if not custom_text.strip():
                flash('You must paste text in Manual mode.', 'error')
                return redirect(url_for('index'))
                
            blocks, err = extract_blocks_from_text(custom_text, params['highlighted_text'])
            if err:
                flash(err, 'error')
                return redirect(url_for('index'))
                
            params['custom_texts'] = blocks

        if params['text_source_mode'] == 'url':
            scrape_urls = request.form.getlist('scrape_url')
            scrape_urls = [u for u in scrape_urls if u.strip()]
            if not scrape_urls:
                flash('At least one URL is required for URL Scraping mode.', 'error')
                return redirect(url_for('index'))
            
            # If frame_style is web_search, skip text scraping entirely —
            # the browser_capture module handles everything via screenshots.
            if params['frame_style'] == 'web_search':
                params['scrape_urls_for_capture'] = scrape_urls
                # Provide a dummy text block so the video generator doesn't complain
                params['custom_texts'] = [f"Browser capture for {params['highlighted_text']}"]
                params['text_source_mode'] = 'manual'
            else:
                all_blocks = []
                for url in scrape_urls:
                    blocks, err = scrape_text_blocks(url, params['highlighted_text'])
                    if err:
                        flash(f"Error scraping {url}: {err}", 'error')
                        return redirect(url_for('index'))
                    if blocks:
                        all_blocks.extend(blocks)
                        
                if not all_blocks:
                    flash(f"Highlight text '{params['highlighted_text']}' not found in any provided URLs.", 'error')
                    return redirect(url_for('index'))
                    
                params['custom_texts'] = all_blocks
                params['text_source_mode'] = 'manual'

        if not params['highlighted_text']:
            flash('Highlighted text cannot be empty.', 'error')
            return redirect(url_for('index'))
        if not (1 <= params['fps'] <= 60):
            flash('FPS must be between 1 and 60.', 'error')
            return redirect(url_for('index'))
        if not (1 <= params['duration'] <= 60):
             flash('Duration must be between 1 and 60 seconds.', 'error')
             return redirect(url_for('index'))
        if not (256 <= params['width'] <= 4096) or not (256 <= params['height'] <= 4096):
             flash('Width and Height must be between 256 and 4096 pixels.', 'error')
             return redirect(url_for('index'))
        if not (40 <= params['camera_shutter_duration_ms'] <= 1000):
             flash('Shutter Duration must be between 40 and 1000 milliseconds.', 'error')
             return redirect(url_for('index'))
        if not (0.0 <= params['camera_flash_intensity'] <= 1.0):
             flash('Flash Intensity must be between 0.0 and 1.0.', 'error')
             return redirect(url_for('index'))
        if not (0.0 <= params['camera_sound_volume'] <= 1.0):
             flash('Shutter Sound Volume must be between 0.0 and 1.0.', 'error')
             return redirect(url_for('index'))

        if 'context_image' in request.files:
            file = request.files['context_image']
            if file and file.filename != '':
                ext = os.path.splitext(file.filename)[1]
                unique_filename = f"context_{uuid.uuid4()}{ext}"
                temp_image_path = os.path.join(app.config['IMAGE_UPLOAD_FOLDER'], unique_filename)
                file.save(temp_image_path)
                params['image_path'] = temp_image_path
                print(f"Saved uploaded context photo: {temp_image_path}")

        generated_filename, error = generate_video(params)

        if error:
            return render_template('index.html', error=error, mistral_available=MISTRAL_AVAILABLE)
        else:
            return render_template('index.html', filename=generated_filename, mistral_available=MISTRAL_AVAILABLE)

    except Exception as e:
        print(f"An unexpected error occurred in /generate route: {e}")
        traceback.print_exc()
        return render_template('index.html', error=f"An unexpected server error occurred: {e}", mistral_available=MISTRAL_AVAILABLE)

    finally:
        if temp_image_path and os.path.exists(temp_image_path):
            try:
                os.remove(temp_image_path)
                print(f"Successfully cleaned up temporary context photo: {temp_image_path}")
            except OSError as e:
                print(f"Failed to remove temporary context photo {temp_image_path}: {e}")

@app.route('/output/<filename>')
def download_file(filename):
    """Serves the generated video file for download."""
    try:
        return send_from_directory(app.config["UPLOAD_FOLDER"], filename, as_attachment=True)
    except FileNotFoundError:
         flash('Error: File not found. It might have been deleted or generation failed.', 'error')
         return redirect(url_for('index'))
    except Exception as e:
         print(f"Error serving file {filename}: {e}")
         flash('An error occurred while trying to serve the file.', 'error')
         return redirect(url_for('index'))

@app.route('/preview', methods=['POST'])
def preview():
    """Generates a single frame for preview."""
    try:
        width = request.form.get('width', default=1024, type=int)
        height = request.form.get('height', default=1024, type=int)
        highlighted_text = request.form.get('highlighted_text', default="Missing Text")
        highlight_color = request.form.get('highlight_color', default='#FFFF00')
        text_color = request.form.get('text_color', default='#000000')
        background_color = request.form.get('background_color', default='#FFFFFF')
        blur_type = request.form.get('blur_type', default='gaussian')
        blur_radius = request.form.get('blur_radius', default=4.0, type=float)
        cinematic_effect = request.form.get('cinematic_effect', default=None) is not None
        
        font_paths = []
        if os.path.isdir(FONT_DIR):
            for filename in os.listdir(FONT_DIR):
                if filename.lower().endswith((".ttf", ".otf")):
                    font_paths.append(os.path.join(FONT_DIR, filename))
        if not font_paths:
            font_paths = fm.findSystemFonts(fontpaths=None, fontext='ttf')
            
        font_path = get_random_font(font_paths)
        if not font_path:
            return jsonify({'error': 'No fonts available for preview.'})
            
        font_size = int(height * 0.05) # FONT_SIZE_RATIO
        
        sample_lines = [
            "This is a sample text block",
            f"Here we see the {highlighted_text} phrase",
            "This shows how the text and background",
            "will be blurred and styled"
        ]
        
        img = create_text_image_frame(
            width, height, sample_lines, 1, highlighted_text,
            font_path, font_size, text_color, background_color, highlight_color,
            blur_type, blur_radius, 0.3, 1.5, cinematic_effect=cinematic_effect
        )
        
        preview_filename = f"preview_{uuid.uuid4()}.png"
        preview_path = os.path.join(app.config['UPLOAD_FOLDER'], preview_filename)
        img.save(preview_path)
        
        return jsonify({'url': url_for('download_file', filename=preview_filename)})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)})

@app.route('/preview_camera_shutter', methods=['POST'])
def preview_camera_shutter():
    """Generates a camera shutter transition preview video."""
    try:
        width = request.form.get('width', default=640, type=int)
        height = request.form.get('height', default=360, type=int)
        fps = request.form.get('fps', default=30, type=int)
        camera_shutter_duration_ms = request.form.get('camera_shutter_duration_ms', default=120, type=int)
        camera_flash_intensity = request.form.get('camera_flash_intensity', default=0.35, type=float)
        
        # Validate ranges
        if not (40 <= camera_shutter_duration_ms <= 1000):
            return jsonify({'error': 'Camera shutter duration must be between 40-1000 ms'})
        if not (0 <= camera_flash_intensity <= 1):
            return jsonify({'error': 'Flash intensity must be between 0-1'})
        
        # Create a 2-second shutter transition preview
        preview_duration = 2.0
        shutter_clip = create_camera_shutter_overlay_clip(
            (width, height),
            duration_ms=camera_shutter_duration_ms,
            fps=fps,
            flash_intensity=camera_flash_intensity
        )
        
        # Extend shutter clip to 2 seconds and add background
        from moviepy.video.io.VideoFileClip import VideoClip
        from moviepy.video.VideoClip import ColorClip
        background = ColorClip(size=(width, height), color=(64, 64, 64)).with_duration(preview_duration)
        
        # Composite the shutter effect on top of the background
        from moviepy.video.compositing.CompositeVideoClip import CompositeVideoClip
        preview_clip = CompositeVideoClip(
            [background, shutter_clip.with_position('center')],
            size=(width, height)
        ).with_duration(preview_duration).with_fps(fps)
        
        # Save preview video
        preview_filename = f"shutter_preview_{uuid.uuid4()}.mp4"
        preview_path = os.path.join(app.config['UPLOAD_FOLDER'], preview_filename)
        
        preview_clip.write_videofile(
            preview_path,
            codec='libx264',
            audio=False,
            verbose=False,
            logger=None
        )
        
        return jsonify({'url': url_for('download_file', filename=preview_filename)})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)})

# --- Main Execution ---
if __name__ == '__main__':
    print(f"Mistral AI Available: {MISTRAL_AVAILABLE}")
    app.run(debug=True, host='127.0.0.1', port=5000)