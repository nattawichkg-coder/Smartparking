import cv2
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
from pathlib import Path
from detect_slots import Parking

VIDEO_PATH = str(Path(__file__).with_name("parking.mp4"))

root = tk.Tk()
root.title('Smart Parking System')
root.configure(bg='#111827')
root.geometry('1100x600')
root.minsize(650, 380)

try:
    parking = Parking(VIDEO_PATH)
except (ValueError, cv2.error) as error:
    messagebox.showerror('Smart Parking', str(error), parent=root)
    root.destroy()
    raise SystemExit

tk.Label(root, text='SMART PARKING', font=('Arial', 24, 'bold'),
         bg='#111827', fg='white').pack(pady=12)

cards = tk.Frame(root, bg='#111827')
cards.pack(fill='x', padx=20, pady=(0, 12))
values = []

for name, color in [('Total Spaces', 'white'),
                    ('Available', '#4ade80'),
                    ('Occupied', '#f87171')]:
    card = tk.Frame(cards, bg='#1e293b')
    card.pack(side='left', expand=True, fill='x', padx=5)
    tk.Label(card, text=name, bg='#1e293b', fg='#cbd5e1',
             font=('Arial', 11)).pack(anchor='w', padx=12, pady=(8, 0))
    value = tk.Label(card, text='--', bg='#1e293b', fg=color,
                     font=('Arial', 23, 'bold'))
    value.pack(anchor='w', padx=12, pady=(0, 8))
    values.append(value)

video = tk.Label(root, bg='#0f172a')
video.pack(fill='both', expand=True, padx=25, pady=(0, 20))

def update():
    result = parking.read()
    if result is None:
        messagebox.showerror('Smart Parking', 'Cannot read video', parent=root)
        close()
        return

    frame, free, occupied = result
    for label, number in zip(values, (len(parking.slots), free, occupied)):
        label.config(text=str(number))

    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    image.thumbnail((max(1, video.winfo_width()), max(1, video.winfo_height())))
    video.image = ImageTk.PhotoImage(image)
    video.config(image=video.image)
    root.after(30, update)


def close():
    parking.cap.release()
    root.destroy()

root.protocol('WM_DELETE_WINDOW', close)
root.after(30, update)
root.mainloop()
