r"""
Face-recognition attendance system (InsightFace: SCRFD detector + ArcFace embeddings).

Usage:
    python attendance.py capture Ahmed     # take photos from webcam (SPACE = save, Q = quit)
    python attendance.py enroll            # build embeddings from faces/<name>/*.jpg
    python attendance.py enroll --faces "C:\path\to\folder"   # use any folder with one subfolder per person
    python attendance.py run               # live webcam attendance (Q = quit)
    python attendance.py report            # who is present / absent today
"""
import argparse
import csv
import importlib.util
import pickle
import subprocess
import sys
from datetime import datetime
from pathlib import Path

if __name__ == "__main__" and len(sys.argv) == 1:
    if importlib.util.find_spec("streamlit") is None:
        sys.exit("Streamlit is not installed. Install the project dependencies from requirements.txt.")
    app_path = Path(__file__).resolve().with_name("app.py")
    raise SystemExit(subprocess.call([
        sys.executable, "-m", "streamlit", "run", str(app_path),
    ]))

FACES_DIR = Path("faces")
DB_FILE = Path("embeddings.pkl")
CSV_FILE = Path("attendance.csv")

THRESHOLD = 0.45       # cosine similarity; raise to be stricter, lower to be looser
CONFIRM_FRAMES = 5     # consecutive recognized frames needed before marking attendance
DETECT_EVERY = 2       # run the detector every N frames (speed)
CAMERA_INDEX = 0


def load_app():
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(
        name="buffalo_l",
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    app.prepare(ctx_id=0, det_size=(640, 640))
    return app


def largest_face(faces):
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


# ---------------------------------------------------------------- capture
def capture(name):
    import cv2

    out_dir = FACES_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(CAMERA_INDEX)
    n = len(list(out_dir.glob("*.jpg")))
    print("SPACE = save photo | Q = quit. Take 5+ photos with different angles/lighting.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        view = frame.copy()
        cv2.putText(view, f"{name}: {n} saved", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("capture", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            n += 1
            cv2.imwrite(str(out_dir / f"{n}.jpg"), frame)
        elif key == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------- enroll
def enroll():
    import cv2
    import numpy as np

    if not FACES_DIR.is_dir():
        sys.exit(f"Folder not found: {FACES_DIR.resolve()}")
    people = sorted(p for p in FACES_DIR.iterdir() if p.is_dir())
    if not people:
        sys.exit(f"No subfolders (one per person) inside {FACES_DIR.resolve()}")
    print(f"Found {len(people)} people: {[p.name for p in people]}")
    app = load_app()
    db = {}
    for person_dir in people:
        embs = []
        for img_path in sorted(person_dir.glob("*")):
            if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                continue
            img = cv2.imread(str(img_path))
            faces = app.get(img) if img is not None else []
            if not faces:
                print(f"  [skip] no face in {img_path}")
                continue
            embs.append(largest_face(faces).normed_embedding)
        if not embs:
            print(f"[warn] no usable photos for {person_dir.name}")
            continue
        mean = np.mean(embs, axis=0)
        db[person_dir.name] = mean / np.linalg.norm(mean)
        print(f"[ok] {person_dir.name}: {len(embs)} photos")
    with open(DB_FILE, "wb") as f:
        pickle.dump(db, f)
    print(f"Saved {len(db)} people to {DB_FILE}")


# ---------------------------------------------------------------- attendance log
def today_marked():
    today = datetime.now().strftime("%Y-%m-%d")
    if not CSV_FILE.exists():
        return set()
    with open(CSV_FILE, newline="", encoding="utf-8") as f:
        return {r["name"] for r in csv.DictReader(f) if r["date"] == today}


def mark(name):
    new_file = not CSV_FILE.exists()
    now = datetime.now()
    with open(CSV_FILE, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["name", "date", "time"])
        w.writerow([name, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")])


# ---------------------------------------------------------------- run
def run():
    import cv2
    import numpy as np

    if not DB_FILE.exists():
        sys.exit("No embeddings found. Run: python attendance.py enroll")
    with open(DB_FILE, "rb") as f:
        db = pickle.load(f)
    names = list(db.keys())
    matrix = np.stack([db[n] for n in names])  # (people, 512)

    app = load_app()
    cap = cv2.VideoCapture(CAMERA_INDEX)
    marked = today_marked()
    streak = {n: 0 for n in names}
    last = []          # [(bbox, label, color)]
    toast, toast_until = "", 0.0
    frame_i = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_i % DETECT_EVERY == 0:
            last, seen = [], set()
            for face in app.get(frame):
                sims = matrix @ face.normed_embedding
                best = int(np.argmax(sims))
                score = float(sims[best])
                if score >= THRESHOLD:
                    name = names[best]
                    seen.add(name)
                    streak[name] += 1
                    if streak[name] >= CONFIRM_FRAMES and name not in marked:
                        mark(name)
                        marked.add(name)
                        toast = f"{name} marked present"
                        toast_until = cv2.getTickCount() / cv2.getTickFrequency() + 3
                    status = " (present)" if name in marked else ""
                    last.append((face.bbox.astype(int), f"{name} {score:.2f}{status}", (0, 180, 0)))
                else:
                    last.append((face.bbox.astype(int), f"Unknown {score:.2f}", (0, 0, 220)))
            for n in names:
                if n not in seen:
                    streak[n] = 0
        frame_i += 1

        for (x1, y1, x2, y2), label, color in last:
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        if toast and cv2.getTickCount() / cv2.getTickFrequency() < toast_until:
            cv2.putText(frame, toast, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow("attendance (Q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------- report
def report():
    if not DB_FILE.exists():
        sys.exit("No embeddings found. Run enroll first.")
    with open(DB_FILE, "rb") as f:
        everyone = set(pickle.load(f).keys())
    present = today_marked()
    print("Present:", sorted(present) or "-")
    print("Absent :", sorted(everyone - present) or "-")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["capture", "enroll", "run", "report"])
    p.add_argument("name", nargs="?")
    p.add_argument("--faces", default="faces",
                   help="folder containing one subfolder per person (default: faces)")
    args = p.parse_args()
    FACES_DIR = Path(args.faces)
    if args.command == "capture":
        if not args.name:
            sys.exit("Usage: python attendance.py capture <name>")
        capture(args.name)
    elif args.command == "enroll":
        enroll()
    elif args.command == "run":
        run()
    else:
        report()
