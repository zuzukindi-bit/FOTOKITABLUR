import cv2
from cvzone.HandTrackingModule import HandDetector

# Inisialisasi pendeteksi tangan
detector = HandDetector(detectionCon=0.8, maxHands=1)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Kamera tidak ditemukan!")
    exit()

print("Kamera aktif! Tunjukkan 2 jari (Telunjuk & Tengah) untuk BLUR. Tekan 'q' untuk keluar.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # Deteksi tangan
    hands, img = detector.findHands(frame, draw=False)

    # Default: Layar jernih
    display_frame = frame

    if hands:
        hand = hands[0]
        fingers = detector.fingersUp(hand)

        # Penjelasan Indeks Array fingers:
        # fingers[0] = Ibu Jari
        # fingers[1] = Jari Telunjuk
        # fingers[2] = Jari Tengah
        # fingers[3] = Jari Manis
        # fingers[4] = Jari Kelingking

        # KONDISI KHUSUS: 
        # Telunjuk BERDIRI (1) + Tengah BERDIRI (1) + Manis MATI (0) + Kelingking MATI (0)
        # Ibu jari sengaja DIABAIKAN agar tidak terjadi perbedaan antara tangan kanan & kiri
        is_two_fingers = (fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 0 and fingers[4] == 0)

        if is_two_fingers:
            display_frame = cv2.GaussianBlur(frame, (85, 85), 0)

    cv2.imshow("Gesture Blur Camera (2 Jari = Blur)", display_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()