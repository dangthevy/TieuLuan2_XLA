import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk

class PhotoEditor:
    def __init__(self, root):
        self.root = root
        self.root.title("Mini Photo Editor")
        
        self.image = None
        self.processed = None

        # Buttons
        tk.Button(root, text="Open Image", command=self.load_image).pack()
        tk.Button(root, text="Save Image", command=self.save_image).pack()

        # Dropdown menu for filters
        self.filter_var = tk.StringVar()
        filters = ["Blur", "Gaussian", "Median", "Sharpen", "Sobel", "Laplacian", "Canny"]
        self.filter_box = ttk.Combobox(root, textvariable=self.filter_var, values=filters)
        self.filter_box.pack()
        self.filter_box.current(0)

        tk.Button(root, text="Apply Filter", command=self.apply_filter).pack()

        # Sliders for parameters
        self.kernel_var = tk.IntVar(value=3)
        tk.Label(root, text="Kernel size").pack()
        tk.Scale(root, from_=1, to=15, orient="horizontal", variable=self.kernel_var).pack()

        self.sigma_var = tk.DoubleVar(value=1.0)
        tk.Label(root, text="Sigma (Gaussian)").pack()
        tk.Scale(root, from_=0, to=10, orient="horizontal", resolution=0.1, variable=self.sigma_var).pack()

        self.threshold_var = tk.IntVar(value=100)
        tk.Label(root, text="Threshold (Canny)").pack()
        tk.Scale(root, from_=0, to=255, orient="horizontal", variable=self.threshold_var).pack()

        # Canvas để hiển thị ảnh
        self.canvas = tk.Label(root)
        self.canvas.pack()

    def load_image(self):
        path = filedialog.askopenfilename()
        if path:
            self.image = cv2.imread(path)
            self.display_image(self.image)

    def save_image(self):
        if self.processed is not None:
            path = filedialog.asksaveasfilename(defaultextension=".jpg")
            if path:
                cv2.imwrite(path, self.processed)

    def apply_filter(self):
        if self.image is None:
            return
        
        kernel = self.kernel_var.get()
        if kernel % 2 == 0:  # kernel phải lẻ
            kernel += 1
        
        f = self.filter_var.get()
        img = self.image.copy()

        if f == "Blur":
            self.processed = cv2.blur(img, (kernel, kernel))
        elif f == "Gaussian":
            self.processed = cv2.GaussianBlur(img, (kernel, kernel), self.sigma_var.get())
        elif f == "Median":
            self.processed = cv2.medianBlur(img, kernel)
        elif f == "Sharpen":
            kernel_sharpen = np.array([[0, -1, 0],
                                       [-1, 5, -1],
                                       [0, -1, 0]])
            self.processed = cv2.filter2D(img, -1, kernel_sharpen)
        elif f == "Sobel":
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=kernel)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=kernel)
            self.processed = cv2.convertScaleAbs(cv2.magnitude(sobelx, sobely))
        elif f == "Laplacian":
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            lap = cv2.Laplacian(gray, cv2.CV_64F)
            self.processed = cv2.convertScaleAbs(lap)
        elif f == "Canny":
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            self.processed = cv2.Canny(gray, self.threshold_var.get(), 2*self.threshold_var.get())

        self.display_image(self.processed)

    def display_image(self, img):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if len(img.shape) == 3 else img
        if len(img.shape) == 2:  # grayscale
            img_pil = Image.fromarray(img_rgb)
        else:
            img_pil = Image.fromarray(img_rgb)
        img_tk = ImageTk.PhotoImage(image=img_pil)
        self.canvas.configure(image=img_tk)
        self.canvas.image = img_tk


if __name__ == "__main__":
    root = tk.Tk()
    app = PhotoEditor(root)
    root.mainloop()
