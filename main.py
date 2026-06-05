import cv2
import mediapipe as mp
import numpy as np
import os
import time

# ---------------- MediaPipe setup ----------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# ---------------- Dataset settings ----------------
LABEL = "z"   # change this to B, C, 1, 2, etc.
SAVE_DIR = f"../data_2hands/{LABEL}"
os.makedirs(SAVE_DIR, exist_ok=True)

SAVE_INTERVAL = 2.0  # seconds between auto-saves


def extract_two_hand_features(result):
    """
    Returns:
        np.ndarray of shape (126,)  -> [Left hand (63) + Right hand (63)]
        None if no hands detected
    """
    left = np.zeros(63, dtype=np.float32)
    right = np.zeros(63, dtype=np.float32)

    if not (result.multi_hand_landmarks and result.multi_handedness):
        return None

    for hand_landmarks, handedness in zip(
        result.multi_hand_landmarks, result.multi_handedness
    ):
        vec = []
        for lm in hand_landmarks.landmark:
            vec.extend([lm.x, lm.y, lm.z])
        vec = np.array(vec, dtype=np.float32)

        hand_label = handedness.classification[0].label  # "Left" or "Right"
        if hand_label == "Left":
            left = vec
        else:
            right = vec

    return np.concatenate([left, right])  # (126,)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Camera not accessible")
        return

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )

    count = 0
    last_save_time = 0

    print(f"✅ Collecting TWO-HAND samples for label '{LABEL}'")
    print(f"📁 Saving to: {SAVE_DIR}")
    print("⏱ Auto-capture enabled | Press ESC to exit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(frame_rgb)

        # ---------- FEATURE EXTRACTION ----------
        landmarks = extract_two_hand_features(result)

        # ---------- DRAW HANDS ----------
        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                )

        # ---------- AUTO SAVE ----------
        current_time = time.time()
        if landmarks is not None:
            if current_time - last_save_time >= SAVE_INTERVAL:
                np.save(f"{SAVE_DIR}/sample_{count}.npy", landmarks)
                print(f"✅ Saved sample_{count}.npy  shape={landmarks.shape}")
                count += 1
                last_save_time = current_time

        # ---------- UI ----------
        cv2.putText(frame, f"Label: {LABEL}", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.putText(frame, f"Samples: {count}", (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if landmarks is None:
            cv2.putText(frame, "Hands NOT detected", (10, 115),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            cv2.putText(frame, "Hands detected", (10, 115),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, "Auto-capture ON", (10, 155),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        cv2.putText(frame, "Hold gesture steady", (10, 195),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Two-Hand ISL Dataset Collection", frame)

        # ESC key to exit
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
