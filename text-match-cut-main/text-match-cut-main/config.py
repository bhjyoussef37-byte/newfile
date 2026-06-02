import os
import string
from dotenv import load_dotenv

# --- Initialize Environment ---
load_dotenv() # Load environment variables from .env file

# --- Mistral AI Integration Availability ---
MISTRAL_AVAILABLE = False
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY")
try:
    from mistralai import Mistral
    if MISTRAL_API_KEY:
        MISTRAL_AVAILABLE = True
except ImportError:
    pass

# --- Flask App Directories ---
UPLOAD_FOLDER = 'output'
IMAGE_UPLOAD_FOLDER = 'uploads'
FONT_DIR = 'fonts'
MAX_CONTENT_LENGTH = 10 * 1024 * 1024 # Limit upload size to 10MB

# Ensure output, uploads, and font directories exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(IMAGE_UPLOAD_FOLDER, exist_ok=True)
os.makedirs(FONT_DIR, exist_ok=True)

# --- Configuration Parameters ---

# Video settings (Defaults)
WIDTH = 1024
HEIGHT = 1024
FPS = 10
DURATION_SECONDS = 5

# Text & Highlighting settings (Defaults)
HIGHLIGHTED_TEXT = "Mother of Dragons"
HIGHLIGHT_COLOR = "yellow"
TEXT_COLOR = "black"
BACKGROUND_COLOR = "white"
FONT_SIZE_RATIO = 0.05
MIN_LINES = 7
MAX_LINES = 10
VERTICAL_SPREAD_FACTOR = 1.5

# AI Text Generation Settings
AI_GENERATION_ENABLED = MISTRAL_AVAILABLE
UNIQUE_TEXT_COUNT = 2
MISTRAL_MODEL = "mistral-large-latest"

# Effect settings (Defaults)
BLUR_TYPE = 'radial'
BLUR_RADIUS = 4.0
RADIAL_SHARPNESS_RADIUS_FACTOR = 0.3

# Camera shutter transition defaults
ENABLE_CAMERA_SHUTTER = False
CAMERA_SHUTTER_DURATION_MS = 120
CAMERA_SHUTTER_FLASH_INTENSITY = 0.35
CAMERA_SHUTTER_SOUND_VOLUME = 0.9
CAMERA_SHUTTER_INTERVAL_SECONDS = 1.2

# Font settings
MAX_FONT_RETRIES_PER_FRAME = 5
# Generate random words only using ASCII lowercase for fallback/disabled AI
FALLBACK_CHAR_SET = string.ascii_lowercase + " "
