import tkinter as tk
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from tensorflow import keras

# Ucitavanje modela iz train_model.py
model = keras.models.load_model("mnist_model.keras")

CANVAS_SIZE = 280
PEN_WIDTH = 18


class App:
    def __init__(self, root):
        root.title("Napisi cifru")

        self.canvas = tk.Canvas(root, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="white")
        self.canvas.grid(row=0, column=0, columnspan=3)
        self.canvas.bind("<B1-Motion>", self.paint)  # pomjeranje kursora
        self.canvas.bind("<Button-1>", self.paint)   # lijevi klik

        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 255)
        self.draw = ImageDraw.Draw(self.image)

        tk.Button(root, text="Prepoznaj", command=self.predict).grid(row=1, column=0)
        tk.Button(root, text="Obrisi", command=self.clear).grid(row=1, column=1)
        self.label = tk.Label(root, text="Napisi cifru (0-9)", font=("Arial", 16))
        self.label.grid(row=1, column=2)

    def paint(self, event):
        x, y = event.x, event.y
        r = PEN_WIDTH // 2

        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="black", outline="black")
        self.draw.ellipse([x - r, y - r, x + r, y + r], fill=0)

    def clear(self):
        self.canvas.delete("all")
        self.draw.rectangle([0, 0, CANVAS_SIZE, CANVAS_SIZE], fill=255)
        self.label.config(text="Napisi cifru (0-9)")

    # Funkcija za predikciju
    def predict(self):
        img = self.preprocess()
        if img is None:
            self.label.config(text="Canvas je prazan")
            return
        probs = model.predict(img, verbose=0)[0]
        digit = int(np.argmax(probs))
        confidence = float(np.max(probs)) * 100
        self.label.config(text=f"Cifra: {digit}  ({confidence:.0f}%)")

    # Funkcija za procesiranje kanvasa u sliku (img atribut)
    def preprocess(self):
        # Invertovanje crne i bijele boje da bi odgovaralo datasetu
        img = ImageOps.invert(self.image)

        # Dobijanje bounding boxa nacrtane cifre
        bbox = img.getbbox()
        if bbox is None:
            return None
        img = img.crop(bbox)

        # Resizing da bi odgovaralo datasetu
        w, h = img.size
        scale = 20.0 / max(w, h)
        new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
        img = img.resize(new_size, Image.LANCZOS)

        # Kreiranje finalne slike
        final = Image.new("L", (28, 28), 0)
        offset = ((28 - new_size[0]) // 2, (28 - new_size[1]) // 2)
        final.paste(img, offset)

        # Smanjivanje kvaliteta sa 255 vrijednosti po pixelu na 1 ili 0
        arr = np.array(final).astype("float32") / 255.0
        return arr.reshape(1, 28, 28)


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
