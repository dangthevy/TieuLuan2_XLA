# app.py
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
import os
import cv2
import numpy as np
import uuid
import base64
from io import BytesIO

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
RESULT_FOLDER = os.path.join(BASE_DIR, "static", "results")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# global last result path (used by /download)
LAST_RESULT = None

def make_odd(k):
    k = int(k)
    if k < 1:
        k = 1
    # for some ops kernel must be odd
    if k % 2 == 0:
        k += 1
    return k

def sanitize_sobel_ksize(k):
    # Sobel supports ksize = 1,3,5,7
    k = int(k)
    if k <= 1:
        return 1
    if k <= 3:
        return 3
    if k <= 5:
        return 5
    return 7

@app.route("/")
def index():
    # serve the img_filter page as the main page
    return render_template("img_filter.html")

@app.route("/upload", methods=["POST"])
def upload():
    try:
        file = request.files.get("file")
        if not file:
            return jsonify({"error": "No file uploaded"}), 400
        filename = secure_filename(file.filename)
        # prefix with uuid to avoid collisions
        unique_name = f"{uuid.uuid4().hex}_{filename}"
        save_path = os.path.join(UPLOAD_FOLDER, unique_name)
        file.save(save_path)
        # return only the unique filename (client stores this in uploadedPath)
        return jsonify({"path": unique_name})
    except Exception as e:
        app.logger.exception("Upload failed")
        return jsonify({"error": str(e)}), 500

@app.route("/apply_filter", methods=["POST"])
def apply_filter():
    global LAST_RESULT
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "Missing JSON body"}), 400

        image_name = data.get("image_path")  # client sends filename returned by /upload
        filter_type = (data.get("filter") or "").strip()
        kernel_raw = data.get("kernel", 3)
        sigma_raw = data.get("sigma", 1.0)
        threshold_raw = data.get("threshold", 128)

        if not image_name:
            return jsonify({"error": "image_path missing"}), 400

        image_path = os.path.join(UPLOAD_FOLDER, image_name)
        if not os.path.exists(image_path):
            return jsonify({"error": f"Image not found on server: {image_name}"}), 404

        # read image
        img = cv2.imread(image_path)
        if img is None:
            return jsonify({"error": "Failed to read image (cv2.imread returned None)"}), 400

        # coerce parameters
        try:
            k = int(float(kernel_raw))
        except:
            k = 3
        try:
            sigma = float(sigma_raw)
        except:
            sigma = 1.0
        try:
            thresh = int(float(threshold_raw))
        except:
            thresh = 128

        filter_lower = filter_type.lower()

        # Apply selected filter (with safety for kernel parity)
        if filter_lower == "blur":
            # cv2.blur accepts any positive kernel, keep as tuple
            kk = (max(1, k), max(1, k))
            result = cv2.blur(img, kk)
        elif filter_lower == "gaussian":
            kk = make_odd(k)
            # gaussian requires odd kernel size
            result = cv2.GaussianBlur(img, (kk, kk), sigmaX=sigma)
        elif filter_lower == "median":
            kk = make_odd(k)
            # medianBlur requires odd and >=1
            if kk < 1:
                kk = 1
            result = cv2.medianBlur(img, kk)
        elif filter_lower == "sharpen":
            kernel_sharpen = np.array([[0, -1, 0],
                                       [-1, 5, -1],
                                       [0, -1, 0]])
            result = cv2.filter2D(img, -1, kernel_sharpen)
        elif filter_lower == "sobel":
            # convert to gray, apply sobel x & y, then magnitude
            kk = sanitize_sobel_ksize(k)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=kk)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=kk)
            mag = cv2.magnitude(sobelx, sobely)
            mag_u8 = cv2.convertScaleAbs(mag)
            result = mag_u8
        elif filter_lower in ("laplacian", "laplacian"):  # accept both spellings
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            kk = sanitize_sobel_ksize(k)  # laplacian ksize accepts 1,3,5...
            lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=kk)
            lap_u8 = cv2.convertScaleAbs(lap)
            result = lap_u8
        elif filter_lower == "canny":
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            # use threshold and (threshold*2) as high
            low = max(0, min(255, thresh))
            high = max(1, min(255, thresh * 2))
            edges = cv2.Canny(gray, low, high)
            result = edges
        else:
            # unknown filter -> return original
            result = img

        # If result is single-channel (grayscale), keep as-is for encoding/saving.
        # Save result to RESULT_FOLDER/result.png (overwrite previous)
        result_filename = "result.png"
        result_path = os.path.join(RESULT_FOLDER, result_filename)

        # ensure proper type (uint8)
        if result.dtype != np.uint8:
            result = cv2.convertScaleAbs(result)

        # If grayscale (2D array), write as-is; else it's BGR
        cv2.imwrite(result_path, result)
        LAST_RESULT = result_path

        # return base64 for immediate preview
        _, buffer = cv2.imencode(".png", result)
        b64 = base64.b64encode(buffer).decode("utf-8")
        return jsonify({"result": f"data:image/png;base64,{b64}", "path": result_filename})
    except Exception as e:
        app.logger.exception("apply_filter failed")
        return jsonify({"error": str(e)}), 500

@app.route("/download")
def download():
    global LAST_RESULT
    if LAST_RESULT and os.path.exists(LAST_RESULT):
        # send last result as attachment
        return send_file(LAST_RESULT, as_attachment=True)
    return "No result image available", 404

if __name__ == "__main__":
    app.run(debug=True)
