import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
import tempfile
from yt_dlp import YoutubeDL

# ==============================
# LOAD MODEL + LABELS
# ==============================
model = load_model("model.h5")
class_names = np.load("labels.npy", allow_pickle=True)

img_size = 224

# ==============================
# FACE DETECTOR
# ==============================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

def detect_face(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        return face, (x, y, w, h)

    return frame, None

# ==============================
# PREDICT
# ==============================
def predict_frame(frame):
    img = cv2.resize(frame, (img_size, img_size))
    img = img / 255.0
    img = np.reshape(img, (1, img_size, img_size, 3))

    pred = model.predict(img)
    class_index = np.argmax(pred)
    confidence = np.max(pred)

    return class_names[class_index], confidence

# ==============================
# UI
# ==============================
st.title("🎯 Student Engagement Detection")

option = st.sidebar.selectbox(
    "Choose Input Type",
    ["Upload Image", "Upload Video", "YouTube Video", "Live Camera"]
)

# ==============================
# IMAGE
# ==============================
if option == "Upload Image":
    file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

    if file is not None:
        file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, 1)

        face, box = detect_face(frame)
        label, conf = predict_frame(face)

        if box:
            x, y, w, h = box
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

        cv2.putText(frame, f"{label} ({conf:.2f})", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        st.image(frame, channels="BGR")

# ==============================
# VIDEO
# ==============================
elif option == "Upload Video":
    file = st.file_uploader("Upload Video", type=["mp4", "avi"])

    if file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(file.read())

        cap = cv2.VideoCapture(tfile.name)
        stframe = st.empty()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            face, box = detect_face(frame)
            label, conf = predict_frame(face)

            if box:
                x, y, w, h = box
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

            cv2.putText(frame, f"{label} ({conf:.2f})", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

            stframe.image(frame, channels="BGR")

        cap.release()

# ==============================
# YOUTUBE
# ==============================
elif option == "YouTube Video":
    url = st.text_input("Enter YouTube URL")

    if url:
        ydl_opts = {'format': 'best'}

        with YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            video_url = info['url']

        cap = cv2.VideoCapture(video_url)
        stframe = st.empty()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            face, box = detect_face(frame)
            label, conf = predict_frame(face)

            if box:
                x, y, w, h = box
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

            cv2.putText(frame, f"{label} ({conf:.2f})", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

            stframe.image(frame, channels="BGR")

        cap.release()

# ==============================
# LIVE CAMERA
# ==============================
elif option == "Live Camera":
    run = st.checkbox("Start Camera")

    cap = cv2.VideoCapture(0)
    stframe = st.empty()

    while run:
        ret, frame = cap.read()
        if not ret:
            break

        face, box = detect_face(frame)
        label, conf = predict_frame(face)

        if box:
            x, y, w, h = box
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

        cv2.putText(frame, f"{label} ({conf:.2f})", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        stframe.image(frame, channels="BGR")

    cap.release()