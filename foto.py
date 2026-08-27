import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)

# Mencoba membuka kamera default (0). Jika tidak bisa, ganti angka 0 ke 1 atau 2
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Kamera tidak dapat dibuka! Periksa akses izin kamera atau ganti indeks VideoCapture.")
    exit()

print("Kamera berhasil dibuka. Tekan 'q' di jendela kamera untuk keluar.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Gagal membaca frame dari kamera.")
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    # Frame default dibuat blur
    blurred_frame = cv2.GaussianBlur(frame, (51, 51), 0)

    # Jika tangan terdeteksi
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            finger_count = 0
            # Ibu jari
            if hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP].x < hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_IP].x:
                finger_count += 1
            # 4 jari lainnya
            for finger_tip_id in [mp_hands.HandLandmark.INDEX_FINGER_TIP, mp_hands.HandLandmark.MIDDLE_FINGER_TIP, mp_hands.HandLandmark.RING_FINGER_TIP, mp_hands.HandLandmark.PINKY_TIP]:
                if hand_landmarks.landmark[finger_tip_id].y < hand_landmarks.landmark[finger_tip_id - 2].y:
                    finger_count += 1

            # Jika terdeteksi tepat 2 jari diangkat, hilangkan blur (tampilkan gambar asli)
            if finger_count == 2:
                blurred_frame = frame

    cv2.imshow('Kamera - Gesture Blur', blurred_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()