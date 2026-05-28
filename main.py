import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, HandLandmarkerResult
from mediapipe import Image, ImageFormat
import time, os, urllib.request

# ══════════════════════════════════════════════
#  KONFIGURASI
# ══════════════════════════════════════════════
CAMERA_INDEX    = 0
FLIP_HORIZONTAL = True
MODEL_FILENAME  = "hand_landmarker.task"
MODEL_URL       = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

# ══════════════════════════════════════════════
#  DATA TAMPILAN
# ══════════════════════════════════════════════
LABEL = {
    0:"NOL", 1:"SATU", 2:"DUA", 3:"TIGA", 4:"EMPAT",
    5:"LIMA", 6:"ENAM", 7:"TUJUH", 8:"DELAPAN", 9:"SEMBILAN", 10:"SEPULUH"
}

# Warna aksen per angka (BGR) — vivid neon palette
WARNA = {
    0:  (80,  80,  80),
    1:  (0,   200, 255),   # kuning
    2:  (80,  255, 80),    # hijau
    3:  (255, 180, 0),     # biru muda
    4:  (255, 80,  200),   # pink
    5:  (0,   140, 255),   # oranye
    6:  (200, 255, 80),    # lime
    7:  (255, 80,  80),    # biru
    8:  (80,  80,  255),   # merah
    9:  (255, 200, 80),    # cyan
    10: (255, 255, 255),
}

# Koneksi landmark tangan
KONEKSI = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17)
]

# ══════════════════════════════════════════════
#  DOWNLOAD MODEL
# ══════════════════════════════════════════════
def pastikan_model_ada():
    if os.path.exists(MODEL_FILENAME):
        print(f"[OK] Model: {MODEL_FILENAME}")
        return True
    print(f"[INFO] Download model (~3MB)...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILENAME)
        print(f"[OK] Model didownload.\n")
        return True
    except Exception as e:
        print(f"[ERROR] Gagal download: {e}")
        return False

# ══════════════════════════════════════════════
#  LOGIKA DETEKSI JARI
# ══════════════════════════════════════════════
def jarak(a, b):
    return ((a.x-b.x)**2 + (a.y-b.y)**2) ** 0.5

def sudut_vektor(a, b, c):
    ax, ay = a.x-b.x, a.y-b.y
    cx, cy = c.x-b.x, c.y-b.y
    dot = ax*cx + ay*cy
    mag = ((ax**2+ay**2)**0.5) * ((cx**2+cy**2)**0.5)
    if mag == 0: return 0.0
    return np.degrees(np.arccos(max(-1.0, min(1.0, dot/mag))))

def hitung_jari(landmarks, handedness_label):
    lm = landmarks
    count = 0
    sudut_ibu            = sudut_vektor(lm[2], lm[3], lm[4])
    dist_tip_ke_telunjuk = jarak(lm[4], lm[5])
    dist_referensi       = jarak(lm[0], lm[9])
    if sudut_ibu > 150 and dist_tip_ke_telunjuk > dist_referensi * 0.35:
        count += 1
    for mcp_i, pip_i, tip_i in [(5,6,8),(9,10,12),(13,14,16),(17,18,20)]:
        sudut = sudut_vektor(lm[mcp_i], lm[pip_i], lm[tip_i])
        if sudut > 155 and jarak(lm[tip_i], lm[mcp_i]) > jarak(lm[pip_i], lm[mcp_i]):
            count += 1
    return count

# ══════════════════════════════════════════════
#  HELPER GAMBAR
# ══════════════════════════════════════════════
def gambar_rounded_rect(img, pt1, pt2, color, alpha, radius=12):
    """Rounded rectangle semi-transparan."""
    x1,y1 = pt1; x2,y2 = pt2
    overlay = img.copy()
    cv2.rectangle(overlay, (x1+radius,y1), (x2-radius,y2), color, -1)
    cv2.rectangle(overlay, (x1,y1+radius), (x2,y2-radius), color, -1)
    for cx,cy in [(x1+radius,y1+radius),(x2-radius,y1+radius),
                  (x1+radius,y2-radius),(x2-radius,y2-radius)]:
        cv2.circle(overlay, (cx,cy), radius, color, -1)
    cv2.addWeighted(overlay, alpha, img, 1-alpha, 0, img)

def gambar_teks_shadow(img, text, pos, font, scale, color, thickness):
    """Teks dengan shadow untuk keterbacaan lebih baik."""
    x, y = pos
    cv2.putText(img, text, (x+2, y+2), font, scale, (0,0,0), thickness+2, cv2.LINE_AA)
    cv2.putText(img, text, (x,   y),   font, scale, color,   thickness,   cv2.LINE_AA)

def gambar_landmark(frame, landmarks, w, h, warna_aksen):
    """Landmark tangan bergaya — glow effect dengan double-line."""
    pts = [(int(lm.x*w), int(lm.y*h)) for lm in landmarks]

    # Garis luar (tebal, gelap) = efek glow
    for a, b in KONEKSI:
        cv2.line(frame, pts[a], pts[b], (0,0,0), 5, cv2.LINE_AA)
    # Garis dalam (tipis, berwarna)
    for a, b in KONEKSI:
        cv2.line(frame, pts[a], pts[b], warna_aksen, 2, cv2.LINE_AA)

    # Titik landmark
    for i, pt in enumerate(pts):
        r = 7 if i == 0 else 5
        cv2.circle(frame, pt, r+2, (0,0,0), -1)          # shadow
        cv2.circle(frame, pt, r,   warna_aksen, -1)       # fill
        cv2.circle(frame, pt, r,   (255,255,255), 1)      # border putih

def gambar_badge_tangan(frame, landmarks, jumlah, w, h):
    """Badge angka bulat di atas pergelangan."""
    warna = WARNA.get(jumlah, (255,255,255))
    wrist = landmarks[0]
    cx = int(wrist.x * w)
    cy = int(wrist.y * h) - 65
    if cy > 30:
        # Shadow
        cv2.circle(frame, (cx+3, cy+3), 32, (0,0,0), -1)
        # Fill
        cv2.circle(frame, (cx, cy), 32, warna, -1)
        # Ring putih
        cv2.circle(frame, (cx, cy), 32, (255,255,255), 2)
        # Angka
        teks = str(jumlah)
        offset_x = 11 if jumlah >= 10 else 10
        cv2.putText(frame, teks, (cx-offset_x, cy+11),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, (20,20,20), 2, cv2.LINE_AA)

# ══════════════════════════════════════════════
#  PANEL UI UTAMA
# ══════════════════════════════════════════════
def gambar_ui(frame, total_jari, info_tangan, fps, is_fullscreen):
    h, w = frame.shape[:2]
    warna = WARNA.get(total_jari, (255,255,255))

    # Skala panel relatif terhadap tinggi layar
    panel_w = max(220, int(w * 0.18))
    pad     = int(panel_w * 0.09)

    # ── Panel kiri ──
    gambar_rounded_rect(frame, (0,0), (panel_w, h), (12,12,12), 0.78, radius=0)

    # Aksen warna kiri (tebal 6px)
    cv2.rectangle(frame, (0,0), (6,h), warna, -1)

    # Glow tipis di tepi panel
    for i in range(3):
        alpha_line = 0.3 - i*0.08
        ov = frame.copy()
        cv2.line(ov, (panel_w, 0), (panel_w, h), warna, 1)
        cv2.addWeighted(ov, alpha_line, frame, 1-alpha_line, 0, frame)

    # ── Label judul ──
    judul_y = int(h * 0.06)
    cv2.putText(frame, "JARI TERDETEKSI",
                (pad, judul_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42*(panel_w/220),
                (100,100,100), 1, cv2.LINE_AA)

    # ── Angka besar ──
    angka_scale = 5.5 * (panel_w / 220) * (h / 720)
    angka_y     = int(h * 0.26)
    gambar_teks_shadow(frame, str(total_jari),
                       (pad, angka_y),
                       cv2.FONT_HERSHEY_DUPLEX, angka_scale,
                       warna, max(1, int(angka_scale*2)))

    # ── Label nama angka ──
    label_y = int(h * 0.33)
    label   = LABEL.get(total_jari, str(total_jari))
    cv2.putText(frame, label,
                (pad, label_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7*(panel_w/220),
                warna, 2, cv2.LINE_AA)

    # ── Garis pemisah ──
    sep_y = int(h * 0.37)
    cv2.line(frame, (pad, sep_y), (panel_w-pad, sep_y), (50,50,50), 1)

    # ── Info tangan ──
    info_y = int(h * 0.43)
    cv2.putText(frame, "TANGAN",
                (pad, info_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38*(panel_w/220),
                (80,80,80), 1, cv2.LINE_AA)
    cv2.putText(frame, info_tangan,
                (pad, info_y + int(h*0.045)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.56*(panel_w/220),
                (200,200,200), 1, cv2.LINE_AA)

    # ── FPS ──
    fps_y = int(h * 0.55)
    cv2.putText(frame, "FPS",
                (pad, fps_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38*(panel_w/220),
                (80,80,80), 1, cv2.LINE_AA)

    # Bar FPS
    fps_clamped = min(fps, 60)
    bar_x1 = pad
    bar_x2 = panel_w - pad
    bar_y  = fps_y + int(h*0.025)
    bar_h  = int(h * 0.012)
    cv2.rectangle(frame, (bar_x1, bar_y), (bar_x2, bar_y+bar_h), (30,30,30), -1)
    bar_fill = int(bar_x1 + (bar_x2-bar_x1) * fps_clamped/60)
    bar_color = (0,220,80) if fps>=25 else (0,180,255) if fps>=15 else (0,80,255)
    cv2.rectangle(frame, (bar_x1, bar_y), (bar_fill, bar_y+bar_h), bar_color, -1)
    cv2.putText(frame, f"{fps:.0f}",
                (bar_x1, bar_y + bar_h + int(h*0.025)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48*(panel_w/220),
                (160,160,160), 1, cv2.LINE_AA)

    # ── Kontrol (bagian bawah panel) ──
    ctrl_y = h - int(h*0.10)
    cv2.line(frame, (pad, ctrl_y-10), (panel_w-pad, ctrl_y-10), (40,40,40), 1)
    for i, (key, desc) in enumerate([("F","Fullscreen"),("S","Screenshot"),("Q","Keluar")]):
        y = ctrl_y + i * int(h*0.033)
        # Key badge
        cv2.rectangle(frame, (pad, y-12), (pad+18, y+4), (50,50,50), -1)
        cv2.putText(frame, key, (pad+4, y+2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38*(panel_w/220),
                    (200,200,200), 1, cv2.LINE_AA)
        cv2.putText(frame, desc, (pad+24, y+2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38*(panel_w/220),
                    (90,90,90), 1, cv2.LINE_AA)

    # ── Indikator fullscreen (pojok kanan bawah) ──
    fs_label = "[ FULLSCREEN ]" if is_fullscreen else "[ F = Fullscreen ]"
    fs_size  = cv2.getTextSize(fs_label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
    cv2.putText(frame, fs_label,
                (w - fs_size[0] - 15, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (60,60,60), 1, cv2.LINE_AA)

# ══════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════
def main():
    print("=" * 50)
    print("  AI Deteksi Angka Jari Tangan")
    print("  MediaPipe 0.10.x  |  Python 3.13")
    print("  F=Fullscreen  S=Screenshot  Q=Keluar")
    print("=" * 50)

    if not pastikan_model_ada():
        return

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[ERROR] Kamera {CAMERA_INDEX} tidak bisa dibuka.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    print(f"[OK] Kamera dibuka (index {CAMERA_INDEX})\n")

    options = HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_FILENAME),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    detector = HandLandmarker.create_from_options(options)

    WIN = "AI Deteksi Jari Tangan"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1280, 720)

    is_fullscreen = False
    prev_time     = time.time()
    screenshot_n  = 0

    print("Siap! Tekan F untuk fullscreen.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Gagal membaca frame.")
            break

        if FLIP_HORIZONTAL:
            frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]

        curr_time = time.time()
        fps       = 1.0 / max(curr_time - prev_time, 1e-9)
        prev_time = curr_time

        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb)
        result   = detector.detect_for_video(mp_image, int(time.time()*1000))

        total_jari  = 0
        info_tangan = "Tidak ada"

        if result.hand_landmarks:
            for idx, landmarks in enumerate(result.hand_landmarks):
                label     = result.handedness[idx][0].display_name
                tangan_id = "Kanan" if label == "Right" else "Kiri"
                info_tangan = tangan_id

                jari = hitung_jari(landmarks, label)
                total_jari += jari

                warna_aksen = WARNA.get(jari, (255,255,255))
                gambar_landmark(frame, landmarks, w, h, warna_aksen)
                gambar_badge_tangan(frame, landmarks, jari, w, h)

        gambar_ui(frame, min(total_jari, 10), info_tangan, fps, is_fullscreen)

        cv2.imshow(WIN, frame)

        key = cv2.waitKey(1) & 0xFF

        if key in [ord('q'), 27]:
            print("\n[INFO] Keluar.")
            break

        elif key == ord('f'):
            is_fullscreen = not is_fullscreen
            flag = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, flag)
            print(f"[INFO] Fullscreen: {is_fullscreen}")

        elif key == ord('s'):
            screenshot_n += 1
            nama = f"screenshot_{screenshot_n}.png"
            cv2.imwrite(nama, frame)
            print(f"[INFO] Screenshot: {nama}")

    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print("[INFO] Selesai.\n")


if __name__ == "__main__":
    main()