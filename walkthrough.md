# Text Match Cut — Full Line-by-Line Project Explanation

## 🏗️ Project Overview

This project is a **Flask web application** that generates short "match cut" style `.mp4` videos. The core idea:

1. The user enters a **highlighted phrase** (e.g. "Mother of Dragons").
2. The app generates multiple lines of text (either random or AI-generated) that contain that phrase.
3. Each frame of the video shows the text with the highlighted phrase **centered and bold** on a colored rectangle, while the surrounding text is optionally **blurred**.
4. Fonts change randomly frame-to-frame, creating a kinetic typography "match cut" effect.

```mermaid
graph LR
    A["User fills form in browser"] --> B["Flask /generate route"]
    B --> C["Generate text snippets (AI or random)"]
    C --> D["Render PIL image frames"]
    D --> E["Apply blur effects"]
    E --> F["Compile frames into MP4 via MoviePy"]
    F --> G["Serve download link"]
```

---

## 📁 Project File Structure

| File | Purpose |
|------|---------|
| [app.py](file:///c:/Users/bhjyo/Downloads/text-match-cut-main/text-match-cut-main/app.py) | Main Flask web app — routes + video generation engine |
| [text_effect.py](file:///c:/Users/bhjyo/Downloads/text-match-cut-main/text-match-cut-main/text_effect.py) | Standalone CLI version (same logic, runs from command line) |
| [index.html](file:///c:/Users/bhjyo/Downloads/text-match-cut-main/text-match-cut-main/templates/index.html) | HTML form for the web UI |
| [style.css](file:///c:/Users/bhjyo/Downloads/text-match-cut-main/text-match-cut-main/static/style.css) | CSS styling for the web page |
| [requirements.txt](file:///c:/Users/bhjyo/Downloads/text-match-cut-main/text-match-cut-main/requirements.txt) | Python package dependencies |
| [.env.example](file:///c:/Users/bhjyo/Downloads/text-match-cut-main/text-match-cut-main/.env.example) | Template for the Mistral API key environment variable |

---

## 📦 File 1: [requirements.txt](file:///c:/Users/bhjyo/Downloads/text-match-cut-main/text-match-cut-main/requirements.txt)

```
Flask>=2.0
Pillow>=9.0
moviepy>=1.0
numpy>=1.20
matplotlib>=3.4      # For font fallback mechanism
mistralai>=0.1       # Or the latest version
python-dotenv>=0.19  # To load environment variables from .env
```

| Line | Package | What it does |
|------|---------|-------------|
| 1 | `Flask>=2.0` | The web framework. Handles HTTP requests, routes, templates, and serves the page. |
| 2 | `Pillow>=9.0` | Python Imaging Library fork. Used to create each video frame as an image — drawing text, rectangles, applying blur filters. |
| 3 | `moviepy>=1.0` | Combines individual image frames into an `.mp4` video file. Depends on **FFmpeg** being installed on the system. |
| 4 | `numpy>=1.20` | Converts PIL Image objects to NumPy arrays so MoviePy can process them as video frames. |
| 5 | `matplotlib>=3.4` | Only used for `matplotlib.font_manager` — a fallback mechanism to find system fonts if the `fonts/` folder is empty. |
| 6 | `mistralai>=0.1` | Official Mistral AI Python client. Used to call the Mistral API for generating contextually relevant text. Optional. |
| 7 | `python-dotenv>=0.19` | Loads environment variables from a `.env` file so you can store your API key securely without hardcoding it. |

---

## 🔑 File 2: [.env.example](file:///c:/Users/bhjyo/Downloads/text-match-cut-main/text-match-cut-main/.env.example)

```ini
MISTRAL_API_KEY=your_actual_mistral_api_key_here
```

**Line 1**: This is a template. You create a file called `.env` (no "example" suffix) and replace the placeholder with your real Mistral API key. The `python-dotenv` library reads this file at startup and injects the value into `os.environ`, making it available to `os.environ.get("MISTRAL_API_KEY")`.

---

## 🐍 File 3: [app.py](file:///c:/Users/bhjyo/Downloads/text-match-cut-main/text-match-cut-main/app.py) — Main Flask Application (916 lines)

This is the heart of the project. It contains the Flask web server, all AI text generation logic, the image frame rendering engine, video compilation, and HTTP routes.

---

### Section 1: Imports (Lines 1–15)

```python
import os                   # File system operations (paths, directories, env vars)
import random               # Random number generation for text, fonts, snippets
import string               # Provides string.ascii_lowercase for random word generation
import time                 # time.sleep() for retry delays between API calls
import traceback            # traceback.print_exc() for detailed error logging in catch blocks
import uuid                 # uuid.uuid4() generates unique filenames for each video
import base64               # base64.b64encode() encodes uploaded images for API transmission
import requests             # HTTP client for calling Gemini and Ollama REST APIs

import matplotlib.font_manager as fm   # Font discovery — finds system fonts as a fallback
import numpy as np                     # Converts PIL Images to numpy arrays for MoviePy
from PIL import Image, ImageDraw, ImageFont, ImageFilter  # Core image creation & manipulation
from dotenv import load_dotenv         # Loads .env file variables into os.environ
from flask import Flask, request, render_template, send_from_directory, url_for, flash, redirect
# Flask components: Flask=app, request=form data, render_template=HTML rendering,
# send_from_directory=file serving, url_for=URL building, flash=status messages, redirect=navigation
from moviepy import ImageSequenceClip  # Takes a list of numpy arrays and creates a video clip
```

> [!NOTE]
> Each import is specifically needed:
> - `os` — paths, env vars, directory creation
> - `random` — randomizing fonts, text, line counts
> - `string` — character set for fallback random words
> - `uuid` — unique video filenames to prevent collisions
> - `base64` — encoding images to send to AI vision APIs
> - `requests` — HTTP calls to Gemini and Ollama (Mistral uses its own SDK)

---

### Section 2: Mistral AI Initialization (Lines 17–36)

```python
MISTRAL_AVAILABLE = False      # Flag: is the Mistral library usable?
MISTRAL_API_KEY = None         # Will hold the API key if found
try:
    from mistralai import UserMessage, SystemMessage, Mistral
    # Tries to import the Mistral SDK classes
    # UserMessage = wraps user prompts for the chat API
    # Mistral = the client class that makes API calls

    load_dotenv()  # Reads the .env file and sets os.environ variables
    MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY")
    # Retrieves the API key from environment variables

    if MISTRAL_API_KEY:
        MISTRAL_AVAILABLE = True   # Only enable if key exists
    else:
        print("Warning: MISTRAL_API_KEY not found in environment variables. AI disabled.")

except ImportError:
    # If `pip install mistralai` was never run
    UserMessage = None
    Mistral = None
    print("Warning: Mistral AI library not found. AI text generation disabled.")
    print("Install it using: pip install mistralai python-dotenv")

except Exception as _:
    # Any other initialization error
    print(f"Warning: Error initializing Mistral AI: {_}. AI disabled.")
```

**How it works**: This is a "graceful degradation" pattern. The app tries to load the Mistral SDK. If the library isn't installed or the API key is missing, it simply sets `MISTRAL_AVAILABLE = False` and the app falls back to random text generation. The app never crashes because of a missing optional dependency.

---

### Section 3: Flask App Setup (Lines 38–49)

```python
app = Flask(__name__)
# Creates the Flask application instance. __name__ tells Flask where to find templates/static files.

app.config['SECRET_KEY'] = os.urandom(24)
# Generates 24 random bytes as a secret key. Needed by Flask's `flash()` function
# (flash messages use sessions, which require a secret key for signing cookies).

app.config['UPLOAD_FOLDER'] = 'output'
# Directory where generated .mp4 videos are saved

app.config['IMAGE_UPLOAD_FOLDER'] = 'uploads'
# Directory where user-uploaded context photos are temporarily stored

app.config['FONT_DIR'] = 'fonts'
# Directory containing .ttf/.otf font files

app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024
# Limits file upload size to 10 MB (10 * 1024 KB * 1024 bytes)
# Flask will reject uploads larger than this with a 413 error

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['IMAGE_UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['FONT_DIR'], exist_ok=True)
# Creates all three directories if they don't already exist.
# exist_ok=True prevents an error if the directory already exists.
```

---

### Section 4: Configuration Constants (Lines 51–86)

```python
# --- Video settings ---
WIDTH = 1024              # Default video width in pixels
HEIGHT = 1024             # Default video height in pixels
FPS = 10                  # Frames per second (10 = smooth enough, low file size)
DURATION_SECONDS = 5      # Default video length

# --- Text & Highlighting settings ---
HIGHLIGHTED_TEXT = "Mother of Dragons"   # Default phrase to highlight
HIGHLIGHT_COLOR = "yellow"               # Color of the rectangle behind the highlight
TEXT_COLOR = "black"                     # Color of all text
BACKGROUND_COLOR = "white"              # Color of the video background
FONT_SIZE_RATIO = 0.05                  # Font size = height × 0.05 (e.g., 1024 × 0.05 = 51px)
MIN_LINES = 7                           # Minimum text lines per frame
MAX_LINES = 10                          # Maximum text lines per frame
VERTICAL_SPREAD_FACTOR = 1.5            # Line spacing multiplier (1.0=tight, 2.0=double-spaced)

# --- AI Text Generation Settings ---
AI_GENERATION_ENABLED = MISTRAL_AVAILABLE  # Auto-mirrors Mistral availability
UNIQUE_TEXT_COUNT = 2                      # How many distinct text blocks to pre-generate
MISTRAL_MODEL = "mistral-large-latest"     # Which Mistral model to use
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY")  # Re-reads API key (redundant but safe)

# --- Effect settings ---
BLUR_TYPE = 'radial'      # 'gaussian' = uniform blur, 'radial' = sharp center fading to blur
BLUR_RADIUS = 4.0         # How strong the blur is
RADIAL_SHARPNESS_RADIUS_FACTOR = 0.3  # For radial: 30% of image kept perfectly sharp

# --- Font settings ---
FONT_DIR = "fonts"                 # Font directory path
MAX_FONT_RETRIES_PER_FRAME = 5    # If a font fails, try up to 5 different fonts per frame
FALLBACK_CHAR_SET = string.ascii_lowercase + " "
# Characters used for random word generation: "abcdefghijklmnopqrstuvwxyz "
```

> [!IMPORTANT]
> These constants serve as **defaults**. When the web form is submitted, the actual values come from the form fields and override these defaults.

---

### Section 5: Custom Exceptions (Lines 88–90)

```python
class FontLoadError(Exception): pass
class FontDrawError(Exception): pass
```

Two custom exception classes with no extra logic. They exist so the frame generation function can raise specific errors that the retry loop can catch and handle differently from generic exceptions.
- `FontLoadError` — raised when a `.ttf` file can't be loaded (corrupted, missing, wrong format)
- `FontDrawError` — raised when text measurement or drawing fails with a particular font

---

### Section 6: [get_random_font](file:///c:/Users/bhjyo/Downloads/text-match-cut-main/text-match-cut-main/app.py#L92-L110) — Font Selection

```python
def get_random_font(font_paths, exclude_list=None):
    """Selects a random font file path from the list, avoiding excluded ones."""

    available_fonts = list(set(font_paths) - set(exclude_list or []))
    # set(font_paths) - set(exclude_list) = fonts that haven't failed yet
    # Converts to list because random.choice() needs an indexable sequence

    if not available_fonts:
        # ALL fonts have failed or list was empty from the start
        try:
            prop = fm.FontProperties(family='sans-serif')
            # Ask matplotlib for a sans-serif font
            fallback_path = fm.findfont(prop, fallback_to_default=True)
            # findfont searches the system's font directories
            # fallback_to_default=True means "if nothing matches, give me DejaVu Sans"
            if fallback_path:
                 print(f"Warning: No usable fonts found from list/system. Using fallback: {fallback_path}")
                 return fallback_path
            else:
                 print("ERROR: No fonts found in specified dir, system, or fallback. Cannot proceed.")
                 return None    # Signals total failure
        except Exception as e:
            print(f"ERROR: Font fallback mechanism failed: {e}. Cannot proceed.")
            return None

    return random.choice(available_fonts)
    # Randomly picks one font from the available (non-failed) fonts
```

**Why random fonts?** Each frame uses a different random font, creating the "kinetic typography" effect where the text style shifts rapidly.

---

### Section 7: [generate_random_words](file:///c:/Users/bhjyo/Downloads/text-match-cut-main/text-match-cut-main/app.py#L113-L120) — Random Word Generator

```python
def generate_random_words(num_words):
    """Generates a string of random 'words' using only FALLBACK_CHAR_SET."""
    words = []
    for _ in range(num_words):          # Generate num_words words
        length = random.randint(3, 8)   # Each word is 3-8 characters long
        word = ''.join(random.choice(FALLBACK_CHAR_SET.replace(" ", "")) for i in range(length))
        # FALLBACK_CHAR_SET.replace(" ", "") removes spaces so we only pick letters
        # Picks `length` random lowercase letters and joins them into a word
        words.append(word)
    return " ".join(words)              # Joins all words with spaces: "abc defgh ij"
```

This produces nonsense words like `"fkqwe tplm zxcvb"` — used when AI text generation is disabled.

---

### Section 8: [generate_random_text_snippet](file:///c:/Users/bhjyo/Downloads/text-match-cut-main/text-match-cut-main/app.py#L122-L143) — Random Text Block Generator

```python
def generate_random_text_snippet(highlighted_text, min_lines, max_lines):
    """Generates multiple lines of random text, ensuring MIN_LINES."""

    num_lines = random.randint(max(1, min_lines), max(min_lines, max_lines))
    # Picks a random number of lines between min_lines and max_lines
    # max(1, min_lines) ensures at least 1 line
    # max(min_lines, max_lines) ensures max is never less than min

    highlight_line_index = random.randint(0, num_lines - 1)
    # Randomly decides which line will contain the highlighted phrase

    lines = []
    min_words_around = 2
    max_words_around = 6

    for i in range(num_lines):
        if i == highlight_line_index:
            # This is the special line — embed the highlighted text between random words
            words_before = generate_random_words(random.randint(min_words_around, max_words_around))
            words_after = generate_random_words(random.randint(min_words_around, max_words_around))
            lines.append(f"{words_before} {highlighted_text} {words_after}")
            # Result: "xkq plm Mother of Dragons abc def"
        else:
            # Regular line — just random words (6 to 12 words)
            lines.append(generate_random_words(random.randint(max_words_around, max_words_around * 2)))

    if len(lines) < min_lines:
        # Safety check (should never trigger with the corrected randint above)
        print(f"Warning: Random generator created only {len(lines)} lines (min: {min_lines}).")
        return None, -1   # Return failure

    return lines, highlight_line_index
    # Returns: (list of text strings, index of the line containing the highlight)
```

**Example output**:
```
lines = [
    "kjdf plmq werty asdf",        # line 0 (random)
    "qwe rt Mother of Dragons abc", # line 1 (highlight line)
    "zxcvb nm lkjhg fdsa poiu",     # line 2 (random)
    ...
]
highlight_line_index = 1
```

---

### Section 9: [generate_ai_text_snippet](file:///c:/Users/bhjyo/Downloads/text-match-cut-main/text-match-cut-main/app.py#L146-L183) — Mistral AI Text Generator

```python
def generate_ai_text_snippet(client, model, highlighted_text, min_lines, max_lines):
    """Generates a text snippet using Mistral AI containing the highlighted text."""

    target_lines = random.randint(min_lines, max_lines)
    # How many lines we want the AI to generate

    prompt = (
        f"Generate a text block of approximately {target_lines} distinct lines..."
        f"One of the lines MUST contain the exact phrase: '{highlighted_text}'..."
        f"The surrounding text should be thematically related..."
        f"Format the output ONLY as the text lines..."
    )
    # A carefully crafted prompt that:
    # 1. Specifies the exact number of lines
    # 2. Requires the highlighted phrase to appear exactly as-is
    # 3. Asks for thematically related content
    # 4. Tells the AI not to add formatting/explanations

    try:
        messages = [UserMessage(content=prompt)]
        # Wraps the prompt in a UserMessage object (Mistral SDK format)

        chat_response = client.chat.complete(model=model, messages=messages,
                                             temperature=0.5, max_tokens=300)
        # Sends the prompt to Mistral's chat API
        # temperature=0.5: moderately creative (0=deterministic, 1=very random)
        # max_tokens=300: limits response length

        content = chat_response.choices[0].message.content.strip()
        # Extracts the text from the API response

        lines = [line for line in content.split('\n') if line.strip()]
        # Splits response by newlines, removes empty lines

        if len(lines) < min_lines:
            # AI didn't generate enough lines — reject this attempt
            return None, -1

        # Find which line contains the highlight
        highlight_line_index = -1
        for i, line in enumerate(lines):
            if highlighted_text in line:
                highlight_line_index = i
                break

        return lines, highlight_line_index

    except Exception as e:
        print(f"An unexpected error occurred during AI text generation: {e}")
        return None, -1   # Signal failure
```

---

### Section 10: [generate_vision_text_snippet](file:///c:/Users/bhjyo/Downloads/text-match-cut-main/text-match-cut-main/app.py#L186-L370) — Multi-Provider Vision AI

This is the **most complex function** in the project. It supports **3 different AI providers** for generating text that's contextually related to an uploaded image.

#### Common Setup (Lines 186–214)

```python
def generate_vision_text_snippet(api_provider, api_key, highlighted_text,
                                  min_lines, max_lines, image_path=None, ollama_model="llava"):

    target_lines = random.randint(min_lines, max_lines)

    prompt = (
        f"Generate a text block of approximately {target_lines} distinct lines...\n"
        f"One of the lines MUST contain the exact phrase: '{highlighted_text}'.\n"
        f"The surrounding text should be contextually and thematically related to the image...\n"
        f"Format the output ONLY as raw text lines..."
    )

    # --- Image encoding ---
    b64_data = None                # Will hold base64-encoded image data
    mime_type = "image/jpeg"       # Default MIME type

    if image_path and os.path.exists(image_path):
        # Detect actual MIME type from file extension
        filename = os.path.basename(image_path).lower()
        if filename.endswith(".png"):     mime_type = "image/png"
        elif filename.endswith(".gif"):   mime_type = "image/gif"
        elif filename.endswith(".webp"):  mime_type = "image/webp"

        with open(image_path, "rb") as image_file:
            b64_data = base64.b64encode(image_file.read()).decode('utf-8')
            # Reads the image as binary bytes, encodes to base64 string
            # This is how you send images to AI APIs — as a base64 text string
```

#### Provider 1: Google Gemini (Lines 217–278)

```python
    if api_provider == "gemini":
        active_key = api_key or os.environ.get("GEMINI_API_KEY")
        # Uses the user-provided key, or falls back to an environment variable

        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={active_key}"
        # Gemini REST API endpoint — the API key is passed as a URL parameter

        parts = [{"text": prompt}]
        if b64_data:
            parts.append({
                "inlineData": {
                    "mimeType": mime_type,
                    "data": b64_data
                }
            })
        # Builds the request payload: text prompt + optional image data

        payload = {"contents": [{"parts": parts}]}
        # Gemini's expected JSON structure

        response = requests.post(url, json=payload, headers={"Content-Type": "application/json"}, timeout=30)
        # Sends HTTP POST to the Gemini API with 30-second timeout

        resp_json = response.json()
        text = resp_json['candidates'][0]['content']['parts'][0]['text'].strip()
        # Navigates the nested JSON response to extract the generated text

        lines = [line.strip() for line in text.split('\n') if line.strip()]

        # Post-processing: find and fix the highlight
        highlight_line_index = -1
        for i, line in enumerate(lines):
            if highlighted_text.lower() in line.lower():
                # Case-insensitive search — AI might change casing
                if highlighted_text not in line:
                    # Fix the casing to match exactly
                    start_idx = line.lower().index(highlighted_text.lower())
                    lines[i] = line[:start_idx] + highlighted_text + line[start_idx + len(highlighted_text):]
                highlight_line_index = i
                break

        if highlight_line_index == -1:
            # AI completely ignored the instruction — force insert into middle line
            mid = len(lines) // 2
            lines[mid] = f"{lines[mid]} {highlighted_text}"
            highlight_line_index = mid

        return lines, highlight_line_index
```

#### Provider 2: Mistral (Lines 280–325)

Same logic as Gemini but uses the Mistral SDK client:
- Uses `pixtral-12b-2409` model if an image is provided (vision-capable model)
- Falls back to `mistral-large-latest` for text-only
- Sends content as a list of `{"type": "text"/"image_url"}` objects

#### Provider 3: Ollama Local (Lines 327–370)

Same logic but calls a **local** Ollama server at `http://localhost:11434/api/generate`:
- No API key needed (runs on your own machine)
- Supports vision models like `llava` or `bakllava`
- Images sent as base64 in the `"images"` field

---

### Section 11: [create_radial_blur_mask](file:///c:/Users/bhjyo/Downloads/text-match-cut-main/text-match-cut-main/app.py#L372-L385) — Radial Blur Mask Creator

```python
def create_radial_blur_mask(width, height, center_x, center_y, sharp_radius, fade_radius):
    """Creates a grayscale mask for radial blur (sharp center, fades out)."""

    mask = Image.new('L', (width, height), 0)
    # 'L' = grayscale (luminance) image, initialized to black (0)
    # Black = transparent in a composite, White = opaque

    draw = ImageDraw.Draw(mask)
    draw.ellipse(
        (center_x - sharp_radius, center_y - sharp_radius,
         center_x + sharp_radius, center_y + sharp_radius),
        fill=255
    )
    # Draws a white circle in the center of the mask
    # This circle defines the "sharp zone"

    blur_amount = max(0.1, (fade_radius - sharp_radius) / 3.5)
    # Calculates how much to blur the mask itself
    # The mask goes from white (sharp) to black (blurred) with a smooth gradient

    mask = mask.filter(ImageFilter.GaussianBlur(radius=blur_amount))
    # Blurring the mask creates a smooth falloff from sharp center to blurred edges

    return mask
```

**Visual concept**:
```
  ┌─────────────────────┐
  │ ░░░░░░░░░░░░░░░░░░░ │  ← Fully blurred (mask=0, black)
  │ ░░░░░▒▒▒▒▒▒▒░░░░░░░ │  ← Transition zone (mask=128, gray)
  │ ░░░░▒▒▒█████▒▒░░░░░ │  ← Sharp center (mask=255, white)
  │ ░░░░▒▒▒█████▒▒░░░░░ │
  │ ░░░░░▒▒▒▒▒▒▒░░░░░░░ │
  │ ░░░░░░░░░░░░░░░░░░░ │
  └─────────────────────┘
```

---

### Section 12: [create_text_image_frame](file:///c:/Users/bhjyo/Downloads/text-match-cut-main/text-match-cut-main/app.py#L388-L582) — The Core Frame Renderer

This is the **most important function** — it creates a single video frame. It has 5 stages:

#### Stage A: Font Loading (Lines 394–423)

```python
font = ImageFont.truetype(font_path, font_size)
# Loads the TrueType font file at the specified size

bold_font = font  # Default: use regular if no bold variant found

# Try to find the bold variant by checking common naming patterns
common_bold_suffixes = ["bd.ttf", "-Bold.ttf", "b.ttf", "_Bold.ttf", " Bold.ttf"]
base_name, ext = os.path.splitext(font_path)
# "fonts/Roboto-Regular.ttf" → base_name="fonts/Roboto-Regular", ext=".ttf"

for suffix in common_bold_suffixes:
    potential_bold_path = base_name.replace("Regular", "").replace("regular", "") + suffix
    # "fonts/Roboto-Regular" → "fonts/Roboto-" → "fonts/Roboto--Bold.ttf"
    # Then also tries "fonts/Roboto-Regular-Bold.ttf"
    if os.path.exists(potential_bold_path):
        bold_font = ImageFont.truetype(potential_bold_path, font_size)
        break
```

> [!TIP]
> The bold font is used **only** for the highlighted phrase in the center. All other text uses the regular font.

#### Stage B: Position Calculations (Lines 426–473)

```python
# --- Line height ---
ascent, descent = font.getmetrics()
# ascent = pixels above baseline, descent = pixels below baseline
metric_height = ascent + abs(descent)        # Total height of a character
line_height = int(metric_height * vertical_spread_factor)  # Spaced-out height

# --- Highlight dimensions (using BOLD font) ---
highlight_width_bold = bold_font.getlength(highlighted_text)
# Pixel width of "Mother of Dragons" in bold font

highlight_bbox_h = bold_font.getbbox(highlighted_text, anchor="lt")
highlight_height_bold = highlight_bbox_h[3] - highlight_bbox_h[1]
# Bounding box [left, top, right, bottom] → height = bottom - top

# --- Center the highlight on screen ---
highlight_target_x = (width - highlight_width_bold) / 2   # Horizontal center
highlight_target_y = (height - highlight_height_bold) / 2  # Vertical center

# --- Calculate where the text block starts ---
block_start_y = highlight_target_y - (highlight_line_index * line_height)
# If the highlight is on line 3, and each line is 50px tall:
# block_start_y = 500 - (3 × 50) = 350
# This means line 0 starts at y=350, and by line 3, we reach y=500 (the center)

# --- Find prefix/suffix around the highlighted text ---
highlight_line_full_text = text_lines[highlight_line_index]
# e.g., "random words Mother of Dragons more words"

start_index = highlight_line_full_text.index(highlighted_text)
prefix_text = highlight_line_full_text[:start_index]       # "random words "
suffix_text = highlight_line_full_text[start_index + len(highlighted_text):]  # " more words"

prefix_width_regular = font.getlength(prefix_text)
# How wide "random words " is in regular font

bg_highlight_line_start_x = highlight_target_x - prefix_width_regular
# Where to start drawing the FULL line so that the highlight part lands exactly centered
```

**Visual explanation of the positioning math**:
```
                    ← width →
    ┌────────────────────────────────────┐
    │                                    │
    │   "random words"                   │  ← prefix_text
    │                  "Mother of..."    │  ← highlighted_text (centered!)
    │                                ... │  ← suffix_text
    │                                    │
    └────────────────────────────────────┘

    bg_highlight_line_start_x = center_x - prefix_width
    So when you draw the FULL line starting at bg_highlight_line_start_x,
    the "Mother of Dragons" part naturally falls at center_x.
```

#### Stage C: Base Image Drawing (Lines 477–490)

```python
img_base = Image.new('RGB', (width, height), color=bg_color)
# Creates a blank image filled with the background color

draw_base = ImageDraw.Draw(img_base)
# Creates a drawing context for this image

current_y = block_start_y
for i, line in enumerate(text_lines):
    if i == highlight_line_index and highlight_found_in_line:
        line_x = bg_highlight_line_start_x
        # Highlight line: position so the highlight phrase lands at center
    else:
        line_width = font.getlength(line)
        line_x = (width - line_width) / 2
        # Other lines: simply center horizontally

    draw_base.text((line_x, current_y), line, font=font, fill=text_color, anchor="lt")
    # anchor="lt" = left-top: x,y specifies the top-left corner of the text
    current_y += line_height
```

This draws ALL the text (including the highlight line) in the regular font. This is the **background layer** that will be blurred.

#### Stage D: Apply Blur (Lines 492–552)

**Gaussian Blur** (uniform blur):
```python
if blur_type == 'gaussian' and blur_radius > 0:
    # Trick: add padding around the image before blurring to prevent edge artifacts
    padded_width = width + 2 * padding_for_blur
    padded_height = height + 2 * padding_for_blur
    img_padded = Image.new('RGB', (padded_width, padded_height), color=bg_color)
    img_padded.paste(img_base, (padding_for_blur, padding_for_blur))
    # Paste the real image into the center of a larger canvas

    img_padded_blurred = img_padded.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    # Blur the entire padded image

    img_blurred = img_padded_blurred.crop((padding_for_blur, padding_for_blur,
                                          padding_for_blur + width, padding_for_blur + height))
    # Crop back to original size — the edges are now properly blurred
```

**Radial Blur** (sharp center, blurred edges):
```python
elif blur_type == 'radial' and blur_radius > 0:
    # Draw a SHARP version of the text (for the center)
    img_sharp = Image.new('RGB', (width, height), color=bg_color)
    draw_sharp = ImageDraw.Draw(img_sharp)
    # ... draws all text lines sharply ...

    # Fully blur the base image
    img_fully_blurred = img_base.filter(ImageFilter.GaussianBlur(radius=blur_radius * 1.5))

    # Create the circular mask
    mask = create_radial_blur_mask(width, height, width/2, height/2,
                                   sharp_center_radius, fade_radius)

    # Composite: sharp center + blurred edges
    img_blurred = Image.composite(img_sharp, img_fully_blurred, mask)
    # Where mask is white (center): use img_sharp
    # Where mask is black (edges): use img_fully_blurred
    # Where mask is gray (transition): blend between the two
```

#### Stage E: Final Highlight Overlay (Lines 555–582)

```python
final_img = img_blurred    # Start with the blurred image
draw_final = ImageDraw.Draw(final_img)

# 1. Draw the colored rectangle behind the highlight
padding = font_size * 0.10    # Small padding around the text
draw_final.rectangle(
    [
        (highlight_target_x - padding, highlight_target_y - padding),
        (highlight_target_x + highlight_width_bold + padding,
         highlight_target_y + highlight_height_bold + padding)
    ],
    fill=highlight_color       # e.g., yellow
)

# 2. Draw the BOLD highlight text on top of the rectangle
draw_final.text(
    (highlight_target_x, highlight_target_y),
    highlighted_text,
    font=bold_font,            # BOLD font for emphasis
    fill=text_color,
    anchor="lt"
)

return final_img
```

**Final frame visual**:
```
  ┌─────────────────────────────────┐
  │  ░░ blurred random text ░░░░░░ │
  │  ░░░░░░░░░░░░░░░░░░░░░░░░░░░░ │
  │  ░░░ blurred text ░░░░░░░░░░░░ │
  │  ░░░░┌─────────────────┐░░░░░░ │
  │  ░░░░│ Mother of Dragons│░░░░░░ │  ← BOLD, sharp, on yellow rectangle
  │  ░░░░└─────────────────┘░░░░░░ │
  │  ░░░░░░░░░░░░░░░░░░░░░░░░░░░░ │
  │  ░░ more blurred text ░░░░░░░░ │
  └─────────────────────────────────┘
```

---

### Section 13: [generate_video](file:///c:/Users/bhjyo/Downloads/text-match-cut-main/text-match-cut-main/app.py#L586-L815) — Video Generation Pipeline

This orchestrates the entire process:

```python
def generate_video(params):
    # 1. Unpack all parameters from the form submission dictionary
    width = params['width']
    height = params['height']
    # ... etc ...

    # 2. Font Discovery
    font_paths = []
    for filename in os.listdir(font_dir):
        if filename.lower().endswith((".ttf", ".otf")):
            font_paths.append(os.path.join(font_dir, filename))
    # Scans the fonts/ directory for .ttf and .otf files

    # 3. Pre-generate Text Snippets (AI or random)
    text_snippets_pool = []
    while len(text_snippets_pool) < unique_text_count:
        if api_provider != 'none':
            lines, hl_index = generate_vision_text_snippet(...)
        else:
            lines, hl_index = generate_random_text_snippet(...)
        if lines and hl_index != -1:
            text_snippets_pool.append({"lines": lines, "highlight_index": hl_index})
    # Creates a pool of 2 text blocks to randomly pick from

    # 4. Generate Frames
    total_frames = int(fps * duration_seconds)  # e.g., 10 FPS × 5 sec = 50 frames
    font_size = int(height * font_size_ratio)   # e.g., 1024 × 0.05 = 51px
    frames = []
    failed_fonts = set()

    frame_num = 0
    while frame_num < total_frames:
        snippet = random.choice(text_snippets_pool)   # Pick a random text block
        # Try up to 5 different fonts for this frame
        for font_retries in range(MAX_FONT_RETRIES_PER_FRAME):
            current_font_path = get_random_font(font_paths, exclude_list=failed_fonts)
            try:
                img = create_text_image_frame(...)    # Render the frame
                frame_np = np.array(img)              # Convert PIL Image → numpy array
                frames.append(frame_np)               # Add to frame list
                break                                 # Success — next frame
            except (FontLoadError, FontDrawError):
                failed_fonts.add(current_font_path)   # Mark this font as bad
                # Try another font

    # 5. Compile Video
    unique_id = uuid.uuid4()
    output_filename = f"text_match_cut_{unique_id}.mp4"
    output_path = os.path.join('output', output_filename)

    clip = ImageSequenceClip(frames, fps=fps)
    # MoviePy takes the list of numpy arrays and creates a video clip

    clip.write_videofile(output_path,
                         codec='libx264',         # H.264 codec (widely compatible)
                         preset='medium',          # Encoding speed/quality balance
                         fps=fps,
                         threads=max(1, os.cpu_count() // 2),  # Use half CPU cores
                         logger=None,              # Suppress progress bar in server logs
                         audio=False)              # No audio track
    clip.close()

    return output_filename, None   # Success: return filename, no error
```

---

### Section 14: Flask Routes (Lines 818–916)

#### Route 1: `GET /` — [index](file:///c:/Users/bhjyo/Downloads/text-match-cut-main/text-match-cut-main/app.py#L820-L824)

```python
@app.route('/', methods=['GET'])
def index():
    """Renders the main form page."""
    return render_template('index.html', mistral_available=MISTRAL_AVAILABLE)
    # Renders the HTML template, passing whether Mistral AI is available
```

Simply shows the form page.

#### Route 2: `POST /generate` — [generate](file:///c:/Users/bhjyo/Downloads/text-match-cut-main/text-match-cut-main/app.py#L826-L894)

```python
@app.route('/generate', methods=['POST'])
def generate():
    """Handles form submission, triggers video generation."""
    temp_image_path = None
    try:
        # Extract all form fields into a params dictionary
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
        }
        # request.form.get() reads values from the submitted HTML form
        # `default` provides a fallback, `type` auto-converts the string

        # Input validation
        if not params['highlighted_text']:
            flash('Highlighted text cannot be empty.', 'error')
            return redirect(url_for('index'))
        # flash() stores a message in the session; the next page load can display it
        # redirect() sends the browser back to the index page

        # Handle uploaded image
        if 'context_image' in request.files:
            file = request.files['context_image']
            if file and file.filename != '':
                ext = os.path.splitext(file.filename)[1]           # e.g., ".jpg"
                unique_filename = f"context_{uuid.uuid4()}{ext}"    # e.g., "context_abc123.jpg"
                temp_image_path = os.path.join('uploads', unique_filename)
                file.save(temp_image_path)
                params['image_path'] = temp_image_path

        # Generate the video
        generated_filename, error = generate_video(params)

        if error:
            return render_template('index.html', error=error, mistral_available=MISTRAL_AVAILABLE)
        else:
            return render_template('index.html', filename=generated_filename, mistral_available=MISTRAL_AVAILABLE)

    finally:
        # Always clean up the temporary uploaded image
        if temp_image_path and os.path.exists(temp_image_path):
            os.remove(temp_image_path)
```

#### Route 3: `GET /output/<filename>` — [download_file](file:///c:/Users/bhjyo/Downloads/text-match-cut-main/text-match-cut-main/app.py#L897-L909)

```python
@app.route('/output/<filename>')
def download_file(filename):
    """Serves the generated video file for download."""
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename, as_attachment=True)
    # send_from_directory securely serves a file from the output/ folder
    # as_attachment=True triggers a browser download dialog
```

#### Entry Point (Lines 911–916)

```python
if __name__ == '__main__':
    print(f"Mistral AI Available: {MISTRAL_AVAILABLE}")
    app.run(debug=True, host='127.0.0.1', port=5000)
    # Starts the Flask development server:
    # debug=True: auto-reloads on code changes, shows detailed error pages
    # host='127.0.0.1': only accessible from this computer (not the network)
    # port=5000: http://127.0.0.1:5000/
```

---

## 🖥️ File 4: [text_effect.py](file:///c:/Users/bhjyo/Downloads/text-match-cut-main/text-match-cut-main/text_effect.py) — Standalone CLI Version (543 lines)

This file is a **standalone command-line version** of the same video generator. It contains nearly identical code to `app.py` but:

| Difference | `app.py` | `text_effect.py` |
|------------|----------|-------------------|
| Interface | Flask web app | Command-line script |
| Configuration | Form inputs | Hardcoded constants |
| Output | Served via HTTP | Saved to `text_match_cut_video_v2.mp4` |
| AI providers | Gemini, Mistral, Ollama | Mistral only |
| Error handling | Returns errors to browser | Calls `sys.exit(1)` |
| Entry point | `app.run()` | `main()` function |

Key differences in the CLI version:

```python
# It uses sys.exit() instead of returning errors
if not font_paths:
    print("ERROR: No fonts found.")
    sys.exit(1)

# It outputs to a hardcoded filename
OUTPUT_FILENAME = "text_match_cut_video_v2.mp4"

# It uses moviepy's logger='bar' for a terminal progress bar
clip.write_videofile(OUTPUT_FILENAME, codec='libx264', fps=FPS, logger='bar')

# Entry point
if __name__ == "__main__":
    main()
```

All the helper functions (`get_random_font`, `generate_random_words`, `generate_random_text_snippet`, `generate_ai_text_snippet`, `create_radial_blur_mask`, `create_text_image_frame`) are **identical** between the two files.

> [!NOTE]
> `text_effect.py` was likely the **original script** that was later wrapped in Flask to create `app.py`. It's kept for users who prefer running from the command line.

---

## 🌐 File 5: [index.html](file:///c:/Users/bhjyo/Downloads/text-match-cut-main/text-match-cut-main/templates/index.html) — Frontend Template (180 lines)

This is a **Jinja2 template** — Flask renders it by replacing `{{ }}` and `{% %}` tags with actual values.

### Head Section (Lines 1–23)

```html
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <!-- Character encoding: UTF-8 supports all Unicode characters -->

    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <!-- Makes the page responsive on mobile devices -->

    <title>Text Match Cut Video Generator</title>
    <!-- Browser tab title -->

    <link rel="stylesheet" href="{{ url_for('static', filename='style.css') }}">
    <!-- Links to the external CSS file. url_for('static', ...) generates the correct URL
         regardless of where Flask is hosted (e.g., /static/style.css) -->

    <style>
        /* Inline fallback styles — duplicates of style.css in case it doesn't load */
        body { font-family: sans-serif; line-height: 1.6; padding: 20px; }
        .form-group { margin-bottom: 15px; }
        /* ... etc ... */
    </style>
</head>
```

### Error/Success Messages (Lines 27–38)

```html
{% if error %}
    <!-- Jinja2 conditional: only shown if the `error` variable was passed from Flask -->
    <div class="error">
        <strong>Error:</strong> {{ error }}
        <!-- {{ error }} inserts the error message text -->
    </div>
{% endif %}

{% if filename %}
    <!-- Only shown if video generation succeeded and a filename was returned -->
    <div class="result">
        <p>Video generated successfully!</p>
        <a href="{{ url_for('download_file', filename=filename) }}" download>
            Download {{ filename }}
        </a>
        <!-- url_for('download_file', filename=...) generates /output/text_match_cut_xxx.mp4 -->
        <!-- The `download` attribute tells the browser to download instead of navigate -->
    </div>
{% endif %}
```

### The Form (Lines 40–133)

```html
<form method="POST" action="{{ url_for('generate') }}" id="videoForm" enctype="multipart/form-data">
<!-- method="POST": sends data in the request body (not the URL)
     action=".../generate": submits to the /generate route
     enctype="multipart/form-data": required for file uploads -->

    <!-- Text Input -->
    <input type="text" id="highlighted_text" name="highlighted_text"
           value="Mother of Dragons" required>
    <!-- name="highlighted_text" matches request.form.get('highlighted_text') in Flask -->

    <!-- File Upload -->
    <input type="file" id="context_image" name="context_image" accept="image/*">
    <!-- accept="image/*" limits the file picker to image files only -->

    <!-- AI Provider Dropdown -->
    <select id="ai_provider" name="ai_provider">
        <option value="gemini" selected>Google Gemini (Free Tier)</option>
        <option value="mistral">Mistral AI</option>
        <option value="ollama">Ollama (Local / Free)</option>
        <option value="none">Disable AI (Use Random Words)</option>
    </select>

    <!-- Ollama Model Name (hidden by default, shown via JavaScript) -->
    <div id="ollama_model_group" style="display: none;">
        <input type="text" id="ollama_model" name="ollama_model" value="llava">
    </div>

    <!-- API Key -->
    <input type="password" id="api_key" name="api_key" placeholder="Paste your API key here...">
    <!-- type="password" hides the text with dots for security -->

    <!-- Video Settings -->
    <input type="number" id="duration" name="duration" value="5" min="1" max="30">
    <input type="number" id="fps" name="fps" value="10" min="1" max="30">
    <input type="number" id="width" name="width" value="1024" min="256" max="1920">
    <input type="number" id="height" name="height" value="1024" min="256" max="1920">

    <!-- Color Pickers -->
    <input type="color" id="highlight_color" name="highlight_color" value="#ffff00">
    <input type="color" id="text_color" name="text_color" value="#000000">
    <input type="color" id="background_color" name="background_color" value="#ffffff">
    <!-- type="color" renders a native color picker widget in the browser -->

    <!-- Blur Settings -->
    <select id="blur_type" name="blur_type">
        <option value="gaussian">Gaussian</option>
        <option value="radial" selected>Radial</option>
        <option value="none">None</option>
    </select>
    <input type="number" id="blur_radius" name="blur_radius" value="4.0" step="0.1">

    <button type="submit" id="generateButton">Generate Video</button>
</form>
```

### Loading Indicator (Lines 135–139)

```html
<div class="loading" id="loadingIndicator">
    <p>Generating video... This may take a minute or two.</p>
    <img src="https://i.gifer.com/ZZ5H.gif" alt="Loading..." width="50">
    <!-- An animated GIF spinner loaded from an external URL -->
</div>
```

### JavaScript (Lines 141–177)

```javascript
const form = document.getElementById('videoForm');
const loadingIndicator = document.getElementById('loadingIndicator');
const submitButton = document.getElementById('generateButton');
const aiProvider = document.getElementById('ai_provider');
const apiKeyGroup = document.getElementById('api_key_group');
const apiKeyHelp = document.getElementById('api_key_help');
const ollamaModelGroup = document.getElementById('ollama_model_group');
// Cache references to DOM elements for performance

function updateApiFields() {
    const provider = aiProvider.value;
    if (provider === 'none') {
        apiKeyGroup.style.display = 'none';       // Hide API key field
        ollamaModelGroup.style.display = 'none';  // Hide Ollama model field
    } else if (provider === 'ollama') {
        apiKeyGroup.style.display = 'none';       // Ollama doesn't need an API key
        ollamaModelGroup.style.display = 'block'; // Show model name field
    } else {
        apiKeyGroup.style.display = 'block';      // Show API key for Gemini/Mistral
        ollamaModelGroup.style.display = 'none';
        // Update help text based on provider
        if (provider === 'gemini') {
            apiKeyHelp.innerHTML = '...Google AI Studio link...';
        } else if (provider === 'mistral') {
            apiKeyHelp.innerHTML = '...Mistral Console link...';
        }
    }
}

aiProvider.addEventListener('change', updateApiFields);
// When the user changes the AI provider dropdown, show/hide relevant fields

updateApiFields();
// Run once on page load to set initial visibility

form.addEventListener('submit', function() {
    submitButton.disabled = true;              // Prevent double-clicks
    submitButton.textContent = 'Generating...'; // Visual feedback
    loadingIndicator.style.display = 'block';  // Show the loading spinner
});
// When the form is submitted, disable the button and show a loading indicator
```

---

## 🎨 File 6: [style.css](file:///c:/Users/bhjyo/Downloads/text-match-cut-main/text-match-cut-main/static/style.css) — Stylesheet (114 lines)

```css
/* --- Page Layout --- */
body {
    font-family: sans-serif;       /* Browser default sans-serif font */
    line-height: 1.6;              /* 1.6× line spacing for readability */
    padding: 20px;                 /* Inner spacing from browser edges */
    max-width: 800px;              /* Limits content width on wide screens */
    margin: 20px auto;             /* Centers the body horizontally */
    background-color: #f4f4f4;     /* Light gray page background */
}

h1 {
    color: #333;                   /* Dark gray heading */
    text-align: center;
    margin-bottom: 30px;
}

/* --- Form Container --- */
form {
    background: #fff;              /* White card background */
    padding: 25px;
    border-radius: 8px;            /* Rounded corners */
    box-shadow: 0 2px 5px rgba(0,0,0,0.1);  /* Subtle drop shadow */
}

/* --- Form Fields --- */
.form-group {
    margin-bottom: 20px;           /* Space between form fields */
}

label {
    display: block;                /* Each label on its own line */
    margin-bottom: 8px;
    font-weight: bold;
    color: #555;                   /* Medium gray */
}

input[type="text"], input[type="number"], input[type="color"], select {
    width: 100%;                   /* Full width of container */
    padding: 10px;
    border: 1px solid #ccc;        /* Light gray border */
    border-radius: 4px;
    box-sizing: border-box;        /* Include padding in width calculation */
    max-width: 400px;              /* Don't stretch too wide */
}

/* --- Button --- */
button {
    padding: 12px 25px;
    cursor: pointer;               /* Hand cursor on hover */
    background-color: #007bff;     /* Bootstrap blue */
    color: white;
    border: none;
    border-radius: 4px;
    font-size: 1em;
    transition: background-color 0.3s ease;  /* Smooth color change animation */
}

button:hover {
    background-color: #0056b3;     /* Darker blue on hover */
}

button:disabled {
    background-color: #cccccc;     /* Gray when disabled (during generation) */
    cursor: not-allowed;           /* "No entry" cursor */
}

/* --- Result/Error Messages --- */
.result {
    background-color: #d4edda;     /* Light green = success */
    border: 1px solid #c3e6cb;
    color: #155724;                /* Dark green text */
}

.error {
    background-color: #f8d7da;     /* Light red = error */
    border: 1px solid #f5c6cb;
    color: #721c24;                /* Dark red text */
}

/* --- Loading Indicator --- */
.loading {
    display: none;                 /* Hidden by default */
    text-align: center;
    margin-top: 20px;
    padding: 20px;
    background: #fff;
    border-radius: 8px;
    box-shadow: 0 2px 5px rgba(0,0,0,0.1);
}
```

---

## 🔄 Complete Data Flow

Here's how a complete request flows through the application:

```mermaid
sequenceDiagram
    participant User as 🧑 Browser
    participant Flask as 🐍 Flask Server
    participant AI as 🤖 AI API
    participant PIL as 🖼️ Pillow
    participant MP as 🎬 MoviePy

    User->>Flask: GET /
    Flask-->>User: index.html (form page)

    User->>Flask: POST /generate (form data + optional image)
    Flask->>Flask: Validate inputs (FPS, size, etc.)
    Flask->>Flask: Save uploaded image to /uploads

    loop For each text snippet needed (2)
        alt AI Provider != 'none'
            Flask->>AI: Send prompt + optional base64 image
            AI-->>Flask: Return generated text lines
        else Random mode
            Flask->>Flask: Generate random words
        end
    end

    loop For each frame (FPS × duration)
        Flask->>Flask: Pick random snippet + random font
        Flask->>PIL: create_text_image_frame()
        PIL->>PIL: Draw text → Apply blur → Draw highlight
        PIL-->>Flask: Return PIL Image
        Flask->>Flask: Convert to numpy array
    end

    Flask->>MP: ImageSequenceClip(frames)
    MP->>MP: Encode to H.264 MP4 via FFmpeg
    MP-->>Flask: Save to /output/text_match_cut_UUID.mp4

    Flask->>Flask: Clean up uploaded image
    Flask-->>User: Render page with download link

    User->>Flask: GET /output/filename.mp4
    Flask-->>User: Download the video file
```

---

## 🗂️ fonts/ Directory

Contains 10 `.ttf` font files (5 font families × 2 weights each):

| Font Family | Regular | Bold |
|-------------|---------|------|
| Lato | Lato-Regular.ttf | Lato-Bold.ttf |
| Montserrat | Montserrat-Regular.ttf | Montserrat-Bold.ttf |
| Open Sans | OpenSans-Regular.ttf | OpenSans-Bold.ttf |
| Roboto | Roboto-Regular.ttf | Roboto-Bold.ttf |
| Source Serif 4 | SourceSerif4-Regular.ttf | SourceSerif4-Bold.ttf |

The app randomly picks from these fonts each frame, automatically finding the bold variant for the highlight text.
