// ============================================================
//  PRO REMOTE MOUSE — Ultra-Fast Client
//  Uses short event names + array payloads to minimize bytes
// ============================================================

const socket = io({
  transports: ['websocket'],   // skip HTTP long-polling entirely
  upgrade: false,              // never downgrade
  reconnectionDelay: 500,
  reconnectionAttempts: Infinity,
});

// ---- UI Elements ----
const trackpad   = document.getElementById('trackpad');
const scrollbar  = document.getElementById('scrollbar');
const leftBtn    = document.getElementById('left-click');
const rightBtn   = document.getElementById('right-click');
const dragBtn    = document.getElementById('drag-lock-btn');
const kbdBtn     = document.getElementById('kbd-btn');
const midBtn     = document.getElementById('middle-click-btn');
const dot        = document.getElementById('connection-dot');
const statusText = document.getElementById('connection-text');

// ---- State ----
let DPI = 1.2;
let dragLocked = false;

// ============================================================
//  TRACKPAD — Ultra-fast move with requestAnimationFrame
// ============================================================
let lastX = null, lastY = null;
let accumDx = 0, accumDy = 0;
let rafId = null;
let touchCount = 0;
let touchStartTime = 0;
let moved = false;
let longPressTimer = null;

// Flush accumulated movement at screen refresh rate (~60-120Hz)
function flushMove() {
  if (accumDx !== 0 || accumDy !== 0) {
    socket.volatile.emit('m', [accumDx * DPI, accumDy * DPI]);
    accumDx = 0;
    accumDy = 0;
  }
  rafId = null;
}

function scheduleFlush() {
  if (!rafId) {
    rafId = requestAnimationFrame(flushMove);
  }
}

trackpad.addEventListener('touchstart', e => {
  e.preventDefault();
  touchCount = e.touches.length;
  touchStartTime = performance.now();
  moved = false;

  if (touchCount === 1) {
    lastX = e.touches[0].clientX;
    lastY = e.touches[0].clientY;

    // Long press detection (500ms)
    longPressTimer = setTimeout(() => {
      if (!moved) {
        socket.emit('mouse_long_press', { button: 'left' });
        trackpad.classList.add('dragging');
      }
    }, 500);
  } else if (touchCount === 2) {
    // Cancel single-finger actions
    clearTimeout(longPressTimer);
    lastX = e.touches[0].clientX;
    lastY = e.touches[0].clientY;
  }
}, { passive: false });

trackpad.addEventListener('touchmove', e => {
  e.preventDefault();
  moved = true;
  clearTimeout(longPressTimer);

  if (e.touches.length === 1 && touchCount === 1) {
    // ---- Single finger: MOVE CURSOR ----
    const t = e.touches[0];
    const dx = t.clientX - lastX;
    const dy = t.clientY - lastY;
    lastX = t.clientX;
    lastY = t.clientY;
    accumDx += dx;
    accumDy += dy;
    scheduleFlush();

  } else if (e.touches.length === 2) {
    // ---- Two fingers: SCROLL ----
    const curY = e.touches[0].clientY;
    if (lastY !== null) {
      const dy = curY - lastY;
      if (Math.abs(dy) > 0.5) {
        socket.volatile.emit('s', [dy]);
      }
    }
    lastY = curY;
  }
}, { passive: false });

trackpad.addEventListener('touchend', e => {
  e.preventDefault();
  clearTimeout(longPressTimer);

  // Flush any remaining movement
  if (accumDx !== 0 || accumDy !== 0) {
    flushMove();
  }

  const duration = performance.now() - touchStartTime;

  if (!moved && duration < 250) {
    if (touchCount === 1) {
      // Single tap → left click
      socket.emit('c', { b: 'left' });
    } else if (touchCount >= 2) {
      // Two-finger tap → right click
      socket.emit('c', { b: 'right' });
    }
  }

  // Release long-press drag
  if (trackpad.classList.contains('dragging')) {
    socket.emit('mouse_release', { button: 'left' });
    trackpad.classList.remove('dragging');
  }

  lastX = lastY = null;
  touchCount = 0;
}, { passive: false });

// ============================================================
//  SCROLLBAR (dedicated right-side strip)
// ============================================================
let scrollLastY = null;

if (scrollbar) {
  scrollbar.addEventListener('touchstart', e => {
    e.preventDefault();
    scrollLastY = e.touches[0].clientY;
  }, { passive: false });

  scrollbar.addEventListener('touchmove', e => {
    e.preventDefault();
    const curY = e.touches[0].clientY;
    if (scrollLastY !== null) {
      const dy = curY - scrollLastY;
      if (Math.abs(dy) > 0.5) {
        socket.volatile.emit('s', [dy]);
        scrollLastY = curY;
      }
    }
  }, { passive: false });

  scrollbar.addEventListener('touchend', e => {
    e.preventDefault();
    scrollLastY = null;
  }, { passive: false });
}

// ============================================================
//  BUTTONS
// ============================================================
if (leftBtn) {
  leftBtn.addEventListener('touchstart', e => {
    e.preventDefault();
    socket.emit('c', { b: 'left' });
  }, { passive: false });
}

if (rightBtn) {
  rightBtn.addEventListener('touchstart', e => {
    e.preventDefault();
    socket.emit('c', { b: 'right' });
  }, { passive: false });
}

// ---- Drag Lock ----
if (dragBtn) {
  dragBtn.addEventListener('touchstart', e => {
    e.preventDefault();
    dragLocked = !dragLocked;
    dragBtn.classList.toggle('active', dragLocked);

    if (dragLocked) {
      socket.emit('mouse_long_press', { button: 'left' });
      trackpad.classList.add('dragging');
    } else {
      socket.emit('mouse_release', { button: 'left' });
      trackpad.classList.remove('dragging');
    }
  }, { passive: false });
}

// ---- Keyboard ----
if (kbdBtn) {
  kbdBtn.addEventListener('touchstart', e => {
    e.preventDefault();
    const inp = document.getElementById('keyboard-input');
    if (inp) {
      inp.style.pointerEvents = 'auto';
      inp.focus();
      setTimeout(() => { inp.style.pointerEvents = 'none'; }, 200);
    }
  }, { passive: false });
}

// ---- Middle Click ----
if (midBtn) {
  midBtn.addEventListener('touchstart', e => {
    e.preventDefault();
    socket.emit('c', { b: 'middle' });
  }, { passive: false });
}

// ============================================================
//  CONNECTION STATUS
// ============================================================
socket.on('connect', () => {
  if (dot) dot.classList.add('connected');
  if (statusText) statusText.innerText = 'Connected';
});

socket.on('disconnect', () => {
  if (dot) dot.classList.remove('connected');
  if (statusText) statusText.innerText = 'Disconnected';
});
