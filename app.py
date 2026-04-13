
from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import pickle
import mediapipe as mp
from tensorflow.keras.models import load_model
from mistral_gguf import correct_text

history_data = [] #updated
auto_focus_enabled = False # 🔴 OFF by default

app = Flask(__name__)

# ✅ Load correct model (landmark model)
model = load_model("asl_model.h5")

with open("label_encoder.pkl", "rb") as f:
    encoder = pickle.load(f)

# ✅ Mediapipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


@app.route("/")
@app.route("/")
def index():
    import os

    image_folder = "static/images/asl"
    images = os.listdir(image_folder)

    return render_template("index.html", images=images)
@app.route("/history")
def history():
    return render_template("history.html")

@app.route("/settings")
def settings():
    return render_template("settings.html")

@app.route("/get_history")
def get_history():
    return jsonify(history_data[::-1])
@app.route("/save_history", methods=["POST"])
def save_history():
    data = request.json
    text = data.get("text", "")

    if text.strip():
        history_data.append(text)

    return jsonify({"status": "saved"})
@app.route("/reference")
def reference():
    import os

    images = os.listdir("static/images/asl")

    # sort alphabetically by letter
    images = sorted(images, key=lambda x: x.split('_')[0])

    return render_template("reference.html", images=images)
@app.route("/set_auto_focus", methods=["POST"])
def set_auto_focus():
    global auto_focus_enabled
    auto_focus_enabled = request.json.get("value", False)
    print("AUTO FOCUS:", auto_focus_enabled)
    return jsonify({"status": "ok"})

#crop hand ( function for autofocus)
def crop_hand(frame, hand_landmarks):
    import cv2

    h, w, _ = frame.shape

    x_coords = [lm.x for lm in hand_landmarks.landmark]
    y_coords = [lm.y for lm in hand_landmarks.landmark]

    xmin = int(min(x_coords) * w) - 20
    xmax = int(max(x_coords) * w) + 20
    ymin = int(min(y_coords) * h) - 20
    ymax = int(max(y_coords) * h) + 20

    xmin = max(0, xmin)
    ymin = max(0, ymin)
    xmax = min(w, xmax)
    ymax = min(h, ymax)

    return frame[ymin:ymax, xmin:xmax], [xmin, ymin, xmax, ymax]


# 🔥 PREDICT
@app.route("/predict", methods=["POST"])
def predict():
    if "frame" not in request.files:
        return jsonify({"letter": None, "confidence": 0, "box": None})

    file = request.files["frame"]

    npimg = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    if frame is None:
        return jsonify({"letter": None, "confidence": 0, "box": None})

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    box = None  # 👈 ADD THIS

    if result.multi_hand_landmarks:

        # 👇 CALCULATE BOX (ONLY IF AUTO-FOCUS ON)
        if auto_focus_enabled:
            h, w, _ = frame.shape

            x_coords = [lm.x for lm in result.multi_hand_landmarks[0].landmark]
            y_coords = [lm.y for lm in result.multi_hand_landmarks[0].landmark]

            xmin = int(min(x_coords) * w) - 20
            xmax = int(max(x_coords) * w) + 20
            ymin = int(min(y_coords) * h) - 20
            ymax = int(max(y_coords) * h) + 20

            xmin = max(0, xmin)
            ymin = max(0, ymin)
            xmax = min(w, xmax)
            ymax = min(h, ymax)

            box = [xmin, ymin, xmax, ymax]

        # 👇 LANDMARKS (NO CHANGE)
        landmarks = []

        for lm in result.multi_hand_landmarks[0].landmark:
            landmarks.append(lm.x)
            landmarks.append(lm.y)

        landmarks = np.array(landmarks).reshape(1, -1)

        pred = model.predict(landmarks, verbose=0)

        confidence = float(np.max(pred))
        label = encoder.inverse_transform([np.argmax(pred)])[0]
        print("AUTO:", auto_focus_enabled)
        print("BOX:", box)

        return jsonify({
            "letter": label,
            "confidence": confidence,
            "box": box# 👈 ADD THIS
        })
        print("AUTO:", auto_focus_enabled)

    return jsonify({"letter": None, "confidence": 0, "box": None})

# 🔥 CORRECT
@app.route("/correct", methods=["POST"])
def correct():
    data = request.json
    text = data.get("text", "")

    corrected = correct_text(text)

    return jsonify({"corrected": corrected})


if __name__ == "__main__":
    app.run(debug=True)