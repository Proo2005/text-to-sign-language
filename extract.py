# extract_keypoints.py
import cv2
import mediapipe as mp
import numpy as np

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
keypoints_list = []

with mp_holistic.Holistic(min_detection_confidence=0.5,
                          min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(image)

        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
        mp_drawing.draw_landmarks(frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        mp_drawing.draw_landmarks(frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

        # Save keypoints
        frame_keypoints = []
        if results.pose_landmarks:
            for lm in results.pose_landmarks.landmark:
                frame_keypoints.extend([lm.x, lm.y, lm.z])
        else:
            frame_keypoints.extend([0]*33*3)

        for hand in [results.left_hand_landmarks, results.right_hand_landmarks]:
            if hand:
                for lm in hand.landmark:
                    frame_keypoints.extend([lm.x, lm.y, lm.z])
            else:
                frame_keypoints.extend([0]*21*3)

        keypoints_list.append(frame_keypoints)

        cv2.imshow("Recording", frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC to stop
            break

cap.release()
cv2.destroyAllWindows()

np.save("dataset/love.npy", np.array(keypoints_list))
