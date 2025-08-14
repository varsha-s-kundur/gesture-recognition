import cv2
import mediapipe as mp
import numpy as np
import socket
from collections import deque

# UDP setup - Replace with IP of Laptop 2
UDP_IP = "192.168.1.198"  # 🔁 Replace this with actual IP of Laptop 2
UDP_PORT = 5005
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# Buffers for smoothing
pitch_buffer = deque(maxlen=5)
roll_buffer = deque(maxlen=5)

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Drawing utility
mp_draw = mp.solutions.drawing_utils

# Convert normalized landmark to pixel + depth coordinates
def to_pixel_coords(landmark, image_shape):
    h, w, _ = image_shape
    return np.array([landmark.x * w, landmark.y * h, landmark.z * w])  # z scaled like x

# Convert normal vector to tilt angles
def vector_to_angles(normal):
    pitch = np.arcsin(-normal[1])  # Tilt up/down
    roll = np.arctan2(normal[0], normal[2])  # Tilt left/right
    yaw = np.arctan2(normal[0], normal[1])  # Rotation around vertical axis
    return np.degrees([pitch, roll, yaw])

# Start webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Calibration reference
zero_pitch, zero_roll, zero_yaw = None, None, None

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # Flip and convert to RGB
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process frame
    results = hands.process(rgb)

    # Draw landmarks and compute tilt
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract key points
            wrist = to_pixel_coords(hand_landmarks.landmark[0], frame.shape)
            index_base = to_pixel_coords(hand_landmarks.landmark[5], frame.shape)
            pinky_base = to_pixel_coords(hand_landmarks.landmark[17], frame.shape)

            # Compute palm normal vector
            v1 = index_base - wrist
            v2 = pinky_base - wrist
            normal = np.cross(v1, v2)
            normal = normal / np.linalg.norm(normal)

            # Get tilt angles
            pitch, roll, yaw = vector_to_angles(normal)

            # Display raw angles
            cv2.putText(frame, f"Pitch: {pitch:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Roll: {roll:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.putText(frame, f"Yaw: {yaw:.2f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Display relative angles if calibrated
            if zero_pitch is not None:
                rel_pitch = pitch - zero_pitch
                rel_roll = roll - zero_roll
                rel_yaw = yaw - zero_yaw

                # Map all to 0–180 with center at 90
                mapped_pitch = max(0, min(180, 90 + rel_pitch))
                mapped_roll  = max(0, min(180, 90 + rel_roll))
                mapped_yaw   = max(0, min(180, 90 + rel_yaw))

                # Convert to -90 to 90 for receiver
                arduino_pitch = int(mapped_pitch - 90)
                arduino_roll = int(mapped_roll - 90)

                pitch_buffer.append(arduino_pitch)
                roll_buffer.append(arduino_roll)

                # Compute smoothed values
                smoothed_pitch = int(sum(pitch_buffer) / len(pitch_buffer))
                smoothed_roll = int(sum(roll_buffer) / len(roll_buffer))

                # Format message for UDP
                message = f"A{smoothed_pitch},{smoothed_roll}*"
                sock.sendto(message.encode(), (UDP_IP, UDP_PORT))

                # Display relative and mapped values
                cv2.putText(frame, f"Pitch Δ: {rel_pitch:.2f}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(frame, f"Roll Δ: {rel_roll:.2f}", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.putText(frame, f"Yaw Δ: {rel_yaw:.2f}", (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)

                cv2.putText(frame, f"Mapped Yaw: {mapped_yaw:.2f}", (10, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 255, 100), 2)
                cv2.putText(frame, f"Mapped Roll: {mapped_roll:.2f}", (10, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 255, 100), 2)

                cv2.putText(frame, f"Sent → Pitch: {smoothed_pitch}, Roll: {smoothed_roll}", (10, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Draw center guide before calibration
    if zero_pitch is None:
        h, w, _ = frame.shape
        center_x, center_y = w // 2, h // 2
        box_size = 100

        # Crosshair
        cv2.drawMarker(frame, (center_x, center_y), (200, 200, 200), markerType=cv2.MARKER_CROSS, markerSize=20, thickness=2)

        # Bounding box
        cv2.rectangle(frame, (center_x - box_size, center_y - box_size), (center_x + box_size, center_y + box_size), (100, 100, 100), 1)

        # Instruction text
        cv2.putText(frame, "Place hand in center & press 'C' to calibrate", (center_x - 180, center_y + box_size + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 2)

    # Show the frame
    cv2.imshow("Palm Tilt Tracker", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        zero_pitch, zero_roll, zero_yaw = pitch, roll, yaw
        print("✅ Calibrated neutral position!")

# Cleanup
cap.release()
cv2.destroyAllWindows()
