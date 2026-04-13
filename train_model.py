import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical

# -------------------------------
# 1. Load Dataset
# -------------------------------

print("Loading dataset...")

data = pd.read_csv("asl_landmarks.csv")

# Features (42 landmark values)
X = data.iloc[:, :-1].astype(float).values

# Labels (A,B,C...)
y = data.iloc[:, -1].values

print("Dataset shape:", X.shape)

# -------------------------------
# 2. Encode Labels
# -------------------------------

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Save label encoder for prediction later
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(encoder, f)

y_categorical = to_categorical(y_encoded)

# -------------------------------
# 3. Train Test Split
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_categorical,
    test_size=0.2,
    random_state=42
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# -------------------------------
# 4. Build Model
# -------------------------------

model = Sequential()

model.add(Dense(256, activation="relu", input_shape=(42,)))
model.add(Dropout(0.3))

model.add(Dense(128, activation="relu"))
model.add(Dropout(0.3))

model.add(Dense(64, activation="relu"))

model.add(Dense(y_categorical.shape[1], activation="softmax"))

# -------------------------------
# 5. Compile Model
# -------------------------------

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# -------------------------------
# 6. Train Model
# -------------------------------

print("Training model...")

model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=25,
    batch_size=32
)

# -------------------------------
# 7. Evaluate Model
# -------------------------------

loss, accuracy = model.evaluate(X_test, y_test)

print("\nTest Accuracy:", accuracy * 100, "%")

# -------------------------------
# 8. Save Model
# -------------------------------

model.save("asl_model.h5")

print("Model saved as asl_model.h5")
print("Label encoder saved as label_encoder.pkl")

print("Training complete!")