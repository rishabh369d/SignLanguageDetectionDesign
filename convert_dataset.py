import os
import cv2
import mediapipe as mp
import pandas as pd
from tqdm import tqdm

# Path to ASL Kaggle dataset
DATASET_PATH = "asl_alphabet_train"

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True)

data = []

print("Converting images to landmarks...")

for label in os.listdir(DATASET_PATH):
    folder = os.path.join(DATASET_PATH, label)

    if not os.path.isdir(folder):
        continue

    print(f"Processing {label}...")

    for img_name in tqdm(os.listdir(folder)):
        img_path = os.path.join(folder, img_name)

        img = cv2.imread(img_path)
        if img is None:
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                row = []
                for lm in hand_landmarks.landmark:
                    row.append(lm.x)
                    row.append(lm.y)

                row.append(label)
                data.append(row)

# Create column names
columns = []
for i in range(21):
    columns.append(f"x{i}")
    columns.append(f"y{i}")
columns.append("label")

df = pd.DataFrame(data, columns=columns)
df.to_csv("asl_landmarks.csv", index=False)

print("Conversion complete!")
print("Total samples:", len(df))