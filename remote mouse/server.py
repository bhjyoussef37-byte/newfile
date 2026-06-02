import eventlet
eventlet.monkey_patch()

from flask import Flask, render_template
from flask_socketio import SocketIO
import socket
import ctypes
import threading
import time

# ============================================================
#  Flask + SocketIO
# ============================================================
app = Flask(__name__)
app.config['SECRET_KEY'] = 'remote-mouse-secret'
socketio = SocketIO(
    app,
    cors_allowed_origins="*",
    async_mode='eventlet',
    ping_interval=10,
    ping_timeout=30,
    max_http_buffer_size=1_000_000,
)

# ============================================================
#  Windows API — simple, safe ctypes calls (no COM issues)
# ============================================================
user32 = ctypes.windll.user32

class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

# Constants
MOUSEEVENTF_LEFTDOWN   = 0x0002
MOUSEEVENTF_LEFTUP     = 0x0004
MOUSEEVENTF_RIGHTDOWN  = 0x0008
MOUSEEVENTF_RIGHTUP    = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP   = 0x0040
MOUSEEVENTF_WHEEL      = 0x0800

_pt = POINT()  # reuse single struct to avoid allocations

def get_pos():
    user32.GetCursorPos(ctypes.byref(_pt))
    return _pt.x, _pt.y

def move(dx, dy):
    x, y = get_pos()
    user32.SetCursorPos(int(x + dx), int(y + dy))

def mouse_evt(flags, data=0):
    """Safe wrapper — all args are plain ints, no pointer issues."""
    user32.mouse_event(flags, 0, 0, data, 0)

def click(button):
    if button == 'left':
        mouse_evt(MOUSEEVENTF_LEFTDOWN)
        mouse_evt(MOUSEEVENTF_LEFTUP)
    elif button == 'right':
        mouse_evt(MOUSEEVENTF_RIGHTDOWN)
        mouse_evt(MOUSEEVENTF_RIGHTUP)
    elif button == 'middle':
        mouse_evt(MOUSEEVENTF_MIDDLEDOWN)
        mouse_evt(MOUSEEVENTF_MIDDLEUP)

def scroll(dy):
    mouse_evt(MOUSEEVENTF_WHEEL, int(-dy * 8))

# ============================================================
#  Ultra-fast batching  (5 ms tick = 200 Hz)
# ============================================================
_batch_dx = 0.0
_batch_dy = 0.0
_batch_lock = threading.Lock()
DPI_FACTOR = 1.2
BATCH_SEC = 0.005

def _flush():
    global _batch_dx, _batch_dy
    while True:
        time.sleep(BATCH_SEC)
        with _batch_lock:
            dx, dy = _batch_dx, _batch_dy
            _batch_dx = _batch_dy = 0.0
        if dx or dy:
            move(dx * DPI_FACTOR, dy * DPI_FACTOR)

threading.Thread(target=_flush, daemon=True).start()

# ============================================================
#  Routes
# ============================================================
@app.route('/')
def index():
    return render_template('index.html')

# ============================================================
#  Socket.IO handlers
# ============================================================
@socketio.on('m')
def handle_move(data):
    global _batch_dx, _batch_dy
    with _batch_lock:
        _batch_dx += data[0]
        _batch_dy += data[1]

@socketio.on('mouse_move')
def handle_move_legacy(data):
    global _batch_dx, _batch_dy
    with _batch_lock:
        _batch_dx += data.get('dx', 0)
        _batch_dy += data.get('dy', 0)

@socketio.on('c')
def handle_click_short(data):
    click(data.get('b', 'left'))

@socketio.on('mouse_click')
def handle_click(data):
    click(data.get('button', 'left'))

@socketio.on('mouse_double_click')
def handle_double(data):
    btn = data.get('button', 'left')
    click(btn)
    click(btn)

@socketio.on('mouse_long_press')
def handle_long(data):
    b = data.get('button', 'left')
    if b == 'left':
        mouse_evt(MOUSEEVENTF_LEFTDOWN)
    elif b == 'middle':
        mouse_evt(MOUSEEVENTF_MIDDLEDOWN)
    else:
        mouse_evt(MOUSEEVENTF_RIGHTDOWN)

@socketio.on('mouse_release')
def handle_release(data):
    b = data.get('button', 'left')
    if b == 'left':
        mouse_evt(MOUSEEVENTF_LEFTUP)
    elif b == 'middle':
        mouse_evt(MOUSEEVENTF_MIDDLEUP)
    else:
        mouse_evt(MOUSEEVENTF_RIGHTUP)

@socketio.on('s')
def handle_scroll_short(data):
    scroll(data[0])

@socketio.on('mouse_scroll')
def handle_scroll(data):
    scroll(data.get('dy', 0))

@socketio.on('mouse_dpi_change')
def handle_dpi(data):
    global DPI_FACTOR
    try:
        DPI_FACTOR = max(0.3, min(3.0, float(data.get('factor', 1.0))))
    except Exception:
        DPI_FACTOR = 1.0

@socketio.on('mouse_move_abs')
def handle_move_abs(data):
    user32.SetCursorPos(int(data.get('x', 0)), int(data.get('y', 0)))

# ============================================================
#  Network helpers
# ============================================================
def list_local_ips():
    ips = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith('127.'):
                ips.add(ip)
    except Exception:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))
        ips.add(s.getsockname()[0])
        s.close()
    except Exception:
        pass
    return ips

# ============================================================
#  Main
# ============================================================
if __name__ == '__main__':
    print()
    print('=' * 50)
    print('  PRO REMOTE MOUSE — Ultra-Fast Edition')
    print('=' * 50)
    ips = list_local_ips()
    if ips:
        print()
        print('  Open one of these on your phone:')
        for ip in sorted(ips):
            print(f'    👉  http://{ip}:5000')
        print()
        print('  TIP: If using Bluetooth PAN, use the')
        print('  IP that starts with a different subnet')
        print('  than your WiFi (e.g. 192.168.137.x)')
    else:
        print('  ⚠️  No local IPs found!')
    print('=' * 50)
    print()
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)
