import cv2
import numpy as np
from ultralytics import YOLO
from sklearn.cluster import KMeans
from collections import Counter, defaultdict

# ----------------------------
# Config
# ----------------------------
VIDEO_PATH = "elclassico.mp4"
MODEL_WEIGHTS = "yolov8n.pt"

SAMPLE_FRAMES     = 180
MIN_CONFIDENCE    = 0.40
STABILITY_FRAMES  = 7

PITCH_LOWER_GREEN = np.array([40, 40, 40], dtype=np.uint8)
PITCH_UPPER_GREEN = np.array([80, 255, 255], dtype=np.uint8)

GK_A_TEMPLATES = ["gk_a1.png", "gk_a2.png"]
GK_B_TEMPLATES = ["gk_b1.png", "gk_b2.png"]
GK_SIM_THRESHOLD = 0.58

# Referee heuristics
REF_V_DARK_SHORTS = 140
REF_STRONG_SCORE  = 0.55
MAX_REFS_SHOWN    = 3

# Colors for drawing
CLR_TEAM_A  = (0, 255, 0)
CLR_TEAM_B  = (255, 0, 0)
CLR_REF     = (0, 255, 255)
CLR_GK_A    = (0, 200, 0)
CLR_GK_B    = (255, 80, 0)
CLR_UNK     = (128, 128, 128)
CLR_BALL    = (0, 0, 255)

LEFT_GOAL_ZONE  = 0.25
RIGHT_GOAL_ZONE = 0.75

# Load YOLO model
model = YOLO(MODEL_WEIGHTS)

# ----------------------------
# Small utilities
# ----------------------------
def open_capture(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video file: {path}")
    return cap

def clamp_box(x1, y1, x2, y2, W, H):
    x1 = max(0, min(x1, W - 1)); x2 = max(0, min(x2, W - 1))
    y1 = max(0, min(y1, H - 1)); y2 = max(0, min(y2, H - 1))
    return x1, y1, x2, y2

def point_on_pitch(mask, x, y):
    return (0 <= y < mask.shape[0]) and (0 <= x < mask.shape[1]) and (mask[y, x] > 0)

# ----------------------------
# Color helpers
# ----------------------------
def extract_dominant_color(frame, x1, y1, x2, y2):
    h, w = max(1, y2 - y1), max(1, x2 - x1)
    H, W = frame.shape[:2]

    # focus on the torso region where jersey color is consistent
    jy1 = y1 + int(h * 0.18); jy2 = y1 + int(h * 0.62)
    jx1 = x1 + int(w * 0.18); jx2 = x2 - int(w * 0.18)

    jy1 = max(0, min(jy1, H)); jy2 = max(0, min(jy2, H))
    jx1 = max(0, min(jx1, W)); jx2 = max(0, min(jx2, W))

    if jy2 <= jy1 or jx2 <= jx1:
        return None

    roi = frame[jy1:jy2, jx1:jx2]
    if roi.size == 0:
        return None

    pix = roi.reshape(-1, 3)
    bright = np.mean(pix, axis=1)

    # ignore very dark/very bright outliers
    mask = (bright > 20) & (bright < 235)
    fpix = pix[mask] if np.sum(mask) >= 5 else pix
    if fpix.size == 0:
        return None

    return np.median(fpix, axis=0).astype(np.uint8)

def crop_jersey_and_shorts(frame, x1, y1, x2, y2):
    h, w = max(1, y2 - y1), max(1, x2 - x1)
    H, W = frame.shape[:2]

    # jersey crop
    jy1 = y1 + int(h * 0.15); jy2 = y1 + int(h * 0.60)
    jx1 = x1 + int(w * 0.15); jx2 = x2 - int(w * 0.15)
    jy1 = max(0, min(jy1, H)); jy2 = max(0, min(jy2, H))
    jx1 = max(0, min(jx1, W)); jx2 = max(0, min(jx2, W))
    jersey = frame[jy1:jy2, jx1:jx2]

    # shorts crop
    sy1 = y1 + int(h * 0.60); sy2 = y2
    sx1 = jx1; sx2 = jx2
    sy1 = max(0, min(sy1, H)); sy2 = max(0, min(sy2, H))
    sx1 = max(0, min(sx1, W)); sx2 = max(0, min(sx2, W))
    shorts = frame[sy1:sy2, sx1:sx2]

    return jersey, shorts

def color_distance(c1, c2):
    c1 = c1.astype(np.float32); c2 = c2.astype(np.float32)
    return float(np.sqrt(np.sum((c1 - c2) ** 2)))

# ----------------------------
# GK template utilities
# ----------------------------
def hsv_hist_16(img_bgr):
    if img_bgr is None or img_bgr.size == 0:
        return None
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 16, 16], [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist

def load_gk_bank(paths):
    bank = []
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            print(f"[WARN] GK template missing: {p}")
            continue
        h = hsv_hist_16(img)
        if h is not None:
            bank.append(h)
    return bank

GK_A_BANK = load_gk_bank(GK_A_TEMPLATES)
GK_B_BANK = load_gk_bank(GK_B_TEMPLATES)

def gk_similarity(hist, bank):
    if hist is None or not bank:
        return 0.0
    return float(max(cv2.compareHist(hist.astype(np.float32), b.astype(np.float32),
                                      cv2.HISTCMP_CORREL) for b in bank))

# ----------------------------
# Referee heuristic
# ----------------------------
def referee_score(jersey_bgr, shorts_bgr):
    """Return 0..1 score that jersey looks ref-like (yellow/lime) and shorts are dark-ish."""
    if jersey_bgr is None or jersey_bgr.size == 0:
        return 0.0

    j_hsv = cv2.cvtColor(jersey_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.mean(j_hsv)[:3]

    # Yellow to lime range with decent saturation/brightness
    hue_is_ref = (16 <= H <= 65) and (S >= 70) and (V >= 85)

    shorts_v = 255
    if shorts_bgr is not None and shorts_bgr.size > 0:
        shorts_v = cv2.mean(cv2.cvtColor(shorts_bgr, cv2.COLOR_BGR2HSV))[2]

    hue_score    = 1.0 if hue_is_ref else 0.0
    shorts_score = 1.0 if shorts_v <= REF_V_DARK_SHORTS else max(0.0, (170 - shorts_v) / 80.0)
    return 0.6 * hue_score + 0.4 * shorts_score

# ----------------------------
# Team color clustering
# ----------------------------
def analyze_team_colors(colors):
    if len(colors) < 12:
        return None, None, None, None

    colors_array = np.array(colors)
    n_clusters = 3 if len(colors) > 40 else 2
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit(colors_array)
    labels = kmeans.labels_
    cents  = kmeans.cluster_centers_

    def looks_ref_color(c):
        c = c.astype(np.uint8)
        H, S, V = cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_BGR2HSV)[0][0]
        return (16 <= H <= 65 and S > 60 and V > 80)

    # cluster sizes large → small
    sizes = sorted(((i, np.sum(labels == i)) for i in range(n_clusters)),
                   key=lambda x: x[1], reverse=True)

    ref_idx = None
    if n_clusters == 3:
        # try smallest cluster as ref; confirm by color
        smallest = sizes[-1][0]
        if looks_ref_color(cents[smallest]):
            ref_idx = smallest
        else:
            for i in range(n_clusters):
                if looks_ref_color(cents[i]):
                    ref_idx = i
                    break

    team_clusters = [i for i, _ in sizes if i != ref_idx]
    if len(team_clusters) >= 2:
        team_a, team_b = team_clusters[0], team_clusters[1]
    elif len(team_clusters) == 1:
        team_a, team_b = team_clusters[0], None
    else:
        team_a, team_b = (0, 1) if n_clusters > 1 else (0, None)

    return team_a, team_b, ref_idx, cents

# ----------------------------
# Main pipeline
# ----------------------------
def learn_team_centroids(video_path):
    print("Collecting jersey color samples…")

    colors = []
    cap = open_capture(video_path)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    frame_step = max(1, total_frames // SAMPLE_FRAMES)

    processed = 0
    frame_idx = 0

    while processed < SAMPLE_FRAMES and frame_idx < total_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            break

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        pitch_mask = cv2.inRange(hsv, PITCH_LOWER_GREEN, PITCH_UPPER_GREEN)

        res = model(frame, verbose=False)[0]
        for *box, conf, cls in res.boxes.data.tolist():
            if conf < MIN_CONFIDENCE or int(cls) != 0:
                continue

            x1, y1, x2, y2 = map(int, box)
            H, W = frame.shape[:2]
            x1, y1, x2, y2 = clamp_box(x1, y1, x2, y2, W, H)
            if x2 <= x1 or y2 <= y1:
                continue

            cx, cy = (x1 + x2) // 2, y2
            if not point_on_pitch(pitch_mask, cx, cy):
                continue

            c = extract_dominant_color(frame, x1, y1, x2, y2)
            if c is not None:
                colors.append(c)

        frame_idx += frame_step
        processed += 1
        if len(colors) >= 320:
            break

    cap.release()

    team_a_idx, team_b_idx, ref_idx, centroids = analyze_team_colors(colors)
    if centroids is None:
        # fallback: 2 clusters if few samples
        kmeans = KMeans(n_clusters=2, random_state=42, n_init=10).fit(np.array(colors))
        centroids = kmeans.cluster_centers_
        team_a_idx, team_b_idx, ref_idx = 0, 1, None

    print("Team colors learned. Running inference…")
    return team_a_idx, team_b_idx, ref_idx, centroids

def run_live(video_path, team_a_idx, team_b_idx, ref_idx, centroids):
    cv2.namedWindow("Teams/Refs/Ball", cv2.WINDOW_NORMAL)
    cap = open_capture(video_path)

    history = defaultdict(list)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        pitch_mask = cv2.inRange(hsv, PITCH_LOWER_GREEN, PITCH_UPPER_GREEN)

        res = model(frame, verbose=False)[0]

        drawn = []
        refs_this_frame = 0

        for *box, conf, cls in res.boxes.data.tolist():
            if conf < MIN_CONFIDENCE:
                continue

            cls = int(cls)
            x1, y1, x2, y2 = map(int, box)
            H, W = frame.shape[:2]
            x1, y1, x2, y2 = clamp_box(x1, y1, x2, y2, W, H)
            if x2 <= x1 or y2 <= y1:
                continue

            # ball
            if cls == 32:
                cv2.rectangle(frame, (x1, y1), (x2, y2), CLR_BALL, 2)
                cv2.putText(frame, "Ball", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, CLR_BALL, 2)
                continue

            # only persons beyond this point
            if cls != 0:
                continue

            cx, cy = (x1 + x2) // 2, y2
            if not point_on_pitch(pitch_mask, cx, cy):
                continue

            jersey_crop, shorts_crop = crop_jersey_and_shorts(frame, x1, y1, x2, y2)
            dom = extract_dominant_color(frame, x1, y1, x2, y2)
            if dom is None:
                continue

            # referee override if strong
            rscore = referee_score(jersey_crop, shorts_crop)
            if rscore >= REF_STRONG_SCORE and refs_this_frame < MAX_REFS_SHOWN:
                drawn.append(("Referee", CLR_REF, x1, y1, x2, y2, conf))
                refs_this_frame += 1
                continue

            # choose nearest centroid (with smoothing)
            dists = [color_distance(dom, c) for c in centroids]
            idx_min = int(np.argmin(dists))
            min_d  = float(dists[idx_min])

            pid = f"{(cx // 50)}_{(cy // 50)}"
            if min_d < 100:
                history[pid].append(idx_min)
                if len(history[pid]) > STABILITY_FRAMES:
                    history[pid] = history[pid][-STABILITY_FRAMES:]
                vote = Counter(history[pid]).most_common(1)[0][0]
            else:
                vote = idx_min

            if vote == team_a_idx:
                drawn.append(("Team A", CLR_TEAM_A, x1, y1, x2, y2, conf))
            elif team_b_idx is not None and vote == team_b_idx:
                drawn.append(("Team B", CLR_TEAM_B, x1, y1, x2, y2, conf))
            else:
                # fallback: prefer the nearer of the two team centroids
                ta = dists[team_a_idx]
                tb = dists[team_b_idx] if team_b_idx is not None else 9999
                if ta <= tb:
                    drawn.append(("Team A", CLR_TEAM_A, x1, y1, x2, y2, conf))
                else:
                    drawn.append(("Team B", CLR_TEAM_B, x1, y1, x2, y2, conf))

        # draw all boxes/labels
        for label, color, x1, y1, x2, y2, conf in drawn:
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            text = f"{label} ({conf:.2f})"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(frame, text, (x1 + 2, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        cv2.imshow("Teams/Refs/Ball", frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
            break

    cap.release()
    cv2.destroyAllWindows()

# ----------------------------
# Run
# ----------------------------
if __name__ == "__main__":
    team_a_idx, team_b_idx, ref_idx, centroids = learn_team_centroids(VIDEO_PATH)
    run_live(VIDEO_PATH, team_a_idx, team_b_idx, ref_idx, centroids)
