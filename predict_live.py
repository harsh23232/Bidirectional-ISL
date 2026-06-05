
import cv2
import mediapipe as mp
import numpy as np
import joblib
from collections import deque

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

knn = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")

def extract_two_hand_features(result):
    left = np.zeros(63, dtype=np.float32)
    right = np.zeros(63, dtype=np.float32)

    if not (result.multi_hand_landmarks and result.multi_handedness):
        return None

    for hand_landmarks, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
        vec = []
        for lm in hand_landmarks.landmark:
            vec.extend([lm.x, lm.y, lm.z])
        vec = np.array(vec, dtype=np.float32)

        label = handedness.classification[0].label  # "Left"/"Right"
        if label == "Left":
            left = vec
        else:
            right = vec

    return np.concatenate([left, right])  # (126,)

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera not accessible")
        return

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )

    buffer = deque(maxlen=10)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            for hlm in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hlm, mp_hands.HAND_CONNECTIONS)

        features = extract_two_hand_features(result)

        pred_text = "No hands"
        if features is not None:
            x = scaler.transform([features])
            pred = knn.predict(x)[0]
            buffer.append(pred)

            # Majority vote smoothing
            pred_text = max(set(buffer), key=buffer.count)

        cv2.putText(frame, f"Prediction: {pred_text}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 3)

        cv2.putText(frame, "ESC to exit", (10, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Live KNN A/B Test", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
