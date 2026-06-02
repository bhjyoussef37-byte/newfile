import time
import threading
from pynput.mouse import Button, Controller
from pynput.keyboard import Listener, Key
import tkinter as tk
from tkinter import messagebox
import sys

class ClickMouse(threading.Thread):
    def __init__(self):
        super(ClickMouse, self).__init__()
        self.delay = 0.01 # default 100 cps
        self.button = Button.left
        self.running = False
        self.program_running = True

    def start_clicking(self):
        self.running = True

    def stop_clicking(self):
        self.running = False

    def exit(self):
        self.stop_clicking()
        self.program_running = False

    def run(self):
        mouse = Controller()
        while self.program_running:
            while self.running:
                mouse.click(self.button)
                time.sleep(self.delay)
            time.sleep(0.1)

# Initialize the thread
click_thread = ClickMouse()
start_stop_key = Key.f8
exit_key = Key.esc

def on_press(key):
    if key == start_stop_key:
        if click_thread.running:
            click_thread.stop_clicking()
            root.after(0, update_status, "Status: Stopped", "red")
        else:
            click_thread.start_clicking()
            root.after(0, update_status, "Status: Clicking...", "green")
    elif key == exit_key:
        on_closing()

# GUI Setup
def update_status(text, color):
    status_label.config(text=text, fg=color)

def update_cps():
    try:
        cps = float(cps_entry.get())
        if cps <= 0:
            raise ValueError
        click_thread.delay = 1.0 / cps
        messagebox.showinfo("Success", f"CPS updated to {cps}")
    except ValueError:
        messagebox.showerror("Error", "Please enter a valid positive number for CPS.")

def on_closing():
    click_thread.exit()
    listener.stop()
    root.destroy()
    sys.exit()

root = tk.Tk()
root.title("Roblox Autoclicker")
root.geometry("300x250")
root.protocol("WM_DELETE_WINDOW", on_closing)

# Start the click thread
click_thread.start()

# Start keyboard listener
listener = Listener(on_press=on_press)
listener.start()

title_label = tk.Label(root, text="Roblox Autoclicker", font=("Arial", 16, "bold"))
title_label.pack(pady=10)

hotkey_label = tk.Label(root, text="Toggle Hotkey: F8\nExit Hotkey: ESC", font=("Arial", 10))
hotkey_label.pack(pady=5)

cps_frame = tk.Frame(root)
cps_frame.pack(pady=10)

tk.Label(cps_frame, text="Clicks per second (CPS):").pack(side=tk.LEFT)
cps_entry = tk.Entry(cps_frame, width=8)
cps_entry.insert(0, "100")  # Default to 100 CPS
cps_entry.pack(side=tk.LEFT, padx=5)

update_btn = tk.Button(root, text="Update CPS", command=update_cps)
update_btn.pack(pady=5)

status_label = tk.Label(root, text="Status: Stopped", font=("Arial", 12, "italic"), fg="red")
status_label.pack(pady=10)

root.mainloop()
