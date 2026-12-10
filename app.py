import csv
import os
import pickle
import re
import threading
import uuid
from datetime import datetime
from pathlib import Path

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

import attendance as attendance_helpers


FACES_DIR = attendance_helpers.FACES_DIR
PERSON_NAME_PATTERN = re.compile(r"[\w][\w .-]{0,79}\Z", re.UNICODE)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def person_directory(name):
    if not isinstance(name, str) or not PERSON_NAME_PATTERN.fullmatch(name):
        return None
    if name.endswith((".", " ")):
        return None

    root = FACES_DIR.resolve()
    directory = root / name
    if directory.resolve().parent != root:
        return None
    return directory


def photo_count(directory):
    if not directory.is_dir():
        return 0
    return sum(
        path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        for path in directory.iterdir()
    )


def save_photo(directory, image_bytes):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"{timestamp}_{uuid.uuid4().hex}.jpg"
    destination = directory / filename
    with destination.open("xb") as photo_file:
        photo_file.write(image_bytes)
    return filename


@st.cache_resource
def get_face_app():
    return attendance_helpers.load_app()


class EmbeddingRegistry:
    def __init__(self):
        self.lock = threading.RLock()
        self.inference_lock = threading.Lock()
        self.embeddings = {}
        self.db_mtime = None
        self.error = ""
        self.reload()

    def reload(self):
        with self.lock:
            try:
                if attendance_helpers.DB_FILE.exists():
                    with attendance_helpers.DB_FILE.open("rb") as db_file:
                        embeddings = pickle.load(db_file)
                    if not isinstance(embeddings, dict):
                        raise ValueError("embeddings.pkl must contain a name-to-vector mapping")
                    self.embeddings = embeddings
                    self.db_mtime = attendance_helpers.DB_FILE.stat().st_mtime_ns
                else:
                    self.embeddings = {}
                    self.db_mtime = None
                self.error = ""
            except (OSError, EOFError, pickle.UnpicklingError, ValueError, TypeError) as error:
                self.embeddings = {}
                self.db_mtime = None
                self.error = str(error)

    def snapshot(self):
        with self.lock:
            try:
                current_mtime = (
                    attendance_helpers.DB_FILE.stat().st_mtime_ns
                    if attendance_helpers.DB_FILE.exists()
                    else None
                )
                if current_mtime != self.db_mtime:
                    self.reload()
                if self.error:
                    return [], None, self.error
                names = list(self.embeddings)
                if not names:
                    return [], None, ""
                matrix = np.stack([
                    np.asarray(self.embeddings[name], dtype=np.float32)
                    for name in names
                ])
                return names, matrix, ""
            except (OSError, ValueError, TypeError) as error:
                return [], None, str(error)

    def update_person(self, name, embedding):
        with self.lock:
            current_mtime = (
                attendance_helpers.DB_FILE.stat().st_mtime_ns
                if attendance_helpers.DB_FILE.exists()
                else None
            )
            if current_mtime != self.db_mtime:
                self.reload()
            if self.error:
                raise ValueError(f"Could not read the existing embeddings: {self.error}")

            updated = dict(self.embeddings)
            updated[name] = np.asarray(embedding, dtype=np.float32)
            db_path = attendance_helpers.DB_FILE
            db_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = db_path.with_name(f".{db_path.name}.{uuid.uuid4().hex}.tmp")
            try:
                with temporary_path.open("xb") as db_file:
                    pickle.dump(updated, db_file)
                os.replace(temporary_path, db_path)
            finally:
                if temporary_path.exists():
                    temporary_path.unlink()
            self.embeddings = updated
            self.db_mtime = db_path.stat().st_mtime_ns

    def mark_once(self, name):
        with self.lock:
            if name in attendance_helpers.today_marked():
                return False
            attendance_helpers.mark(name)
            return True


@st.cache_resource
def get_embedding_registry():
    return EmbeddingRegistry()


def register_person(name, directory, image_bytes, registry):
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("تعذر قراءة الصورة الملتقطة.")

    face_app = get_face_app()
    with registry.inference_lock:
        captured_faces = face_app.get(image)
    if not captured_faces:
        raise ValueError("لم يتم اكتشاف وجه في الصورة. التقط صورة واضحة للوجه.")

    directory.mkdir(parents=True, exist_ok=True)
    if directory.resolve().parent != FACES_DIR.resolve():
        raise ValueError("مسار مجلد الشخص غير آمن.")

    filename = save_photo(directory, image_bytes)
    saved_path = directory / filename
    try:
        embeddings = []
        for image_path in sorted(directory.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            saved_image = cv2.imread(str(image_path))
            if saved_image is None:
                continue
            with registry.inference_lock:
                faces = face_app.get(saved_image)
            if faces:
                embeddings.append(
                    np.asarray(
                        attendance_helpers.largest_face(faces).normed_embedding,
                        dtype=np.float32,
                    )
                )

        if not embeddings:
            raise ValueError("لم يتم العثور على صور صالحة للتسجيل.")
        mean_embedding = np.mean(embeddings, axis=0)
        norm = np.linalg.norm(mean_embedding)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("تعذر إنشاء بصمة وجه صالحة.")
        registry.update_person(name, mean_embedding / norm)
    except Exception:
        saved_path.unlink(missing_ok=True)
        raise

    return filename


class AttendanceVideoProcessor(VideoProcessorBase):
    def __init__(self, registry):
        self.registry = registry
        self.face_app = get_face_app()
        self.frame_index = 0
        self.annotations = []
        self.streaks = {}
        self.marked = attendance_helpers.today_marked()

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        names, matrix, error = self.registry.snapshot()
        if error:
            cv2.putText(image, "Embeddings unavailable", (12, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            return av.VideoFrame.from_ndarray(image, format="bgr24")

        if names:
            self.streaks = {name: self.streaks.get(name, 0) for name in names}
            if self.frame_index % attendance_helpers.DETECT_EVERY == 0:
                try:
                    with self.registry.inference_lock:
                        faces = self.face_app.get(image)
                    seen = set()
                    pending = []
                    for face in faces:
                        similarities = matrix @ face.normed_embedding
                        best_index = int(np.argmax(similarities))
                        score = float(similarities[best_index])
                        if score >= attendance_helpers.THRESHOLD:
                            name = names[best_index]
                            seen.add(name)
                            pending.append((face.bbox.astype(int), name, score))
                        else:
                            pending.append((face.bbox.astype(int), None, score))

                    for name in names:
                        if name in seen:
                            self.streaks[name] += 1
                            if (self.streaks[name] >= attendance_helpers.CONFIRM_FRAMES
                                    and name not in self.marked):
                                self.registry.mark_once(name)
                                self.marked.add(name)
                        else:
                            self.streaks[name] = 0

                    self.annotations = []
                    for bbox, name, score in pending:
                        if name is None:
                            label, color = f"Unknown {score:.2f}", (0, 0, 220)
                        else:
                            status = " present" if name in self.marked else ""
                            label, color = f"{name} {score:.2f}{status}", (0, 180, 0)
                        self.annotations.append((bbox, label, color))
                except Exception:
                    self.annotations = []
                    cv2.putText(image, "Face recognition error", (12, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        for (x1, y1, x2, y2), label, color in self.annotations:
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            cv2.putText(image, label, (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        self.frame_index += 1
        return av.VideoFrame.from_ndarray(image, format="bgr24")


@st.dialog("إضافة شخص")
def add_person_dialog(registry):
    person_name = st.text_input("اسم الشخص", max_chars=80, key="new_person_name").strip()
    directory = person_directory(person_name) if person_name else None
    if person_name and directory is None:
        st.error("الاسم غير صالح. استخدم أحرفًا أو أرقامًا ومسافات أو . _ - فقط.")

    captured_photo = st.camera_input("التقط صورة للوجه", key="new_person_photo")
    if captured_photo is not None:
        st.image(captured_photo, caption="معاينة الصورة", use_container_width=True)

    if st.button("حفظ الشخص", type="primary", disabled=(not person_name or directory is None or captured_photo is None)):
        try:
            register_person(person_name, directory, captured_photo.getvalue(), registry)
            st.session_state["person_saved"] = person_name
            st.session_state["add_person_dialog_open"] = False
            st.rerun()
        except (OSError, ValueError, RuntimeError) as error:
            st.error(f"تعذر حفظ الشخص: {error}")


def todays_attendance():
    today = datetime.now().strftime("%Y-%m-%d")
    log_path = attendance_helpers.CSV_FILE
    if not log_path.exists():
        return []
    records = {}
    try:
        with log_path.open(newline="", encoding="utf-8") as log_file:
            for row in csv.DictReader(log_file):
                name = (row.get("name") or "").strip()
                if row.get("date") == today and name:
                    records[name] = row.get("time", "")
    except (OSError, csv.Error):
        return None
    return [
        {"الاسم": name, "وقت الحضور": time}
        for name, time in sorted(records.items(), key=lambda item: item[1])
    ]


st.set_page_config(page_title="نظام الحضور", page_icon="📋", layout="wide")
st.title("نظام الحضور")
registry = get_embedding_registry()

live_tab, add_tab, log_tab = st.tabs(["الحضور المباشر", "إضافة شخص", "سجل اليوم"])

with live_tab:
    names, _, db_error = registry.snapshot()
    if db_error:
        st.error(f"تعذر قراءة بيانات الوجوه: {db_error}")
    elif not names:
        st.info("لا توجد وجوه مسجلة بعد. أضف شخصًا لبدء تسجيل الحضور.")
    else:
        st.caption("ابدأ الكاميرا، وسيستمر التعرف حتى تضغط إيقاف.")
        webrtc_streamer(
            key="live-attendance",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=lambda: AttendanceVideoProcessor(registry),
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
            video_html_attrs={
                "autoPlay": True,
                "muted": True,
                "playsInline": True,
                "style": {
                    "width": "100%",
                    "aspectRatio": "19 / 9",
                    "objectFit": "cover",
                }
            },
        )

with add_tab:
    st.subheader("الأشخاص المسجلون")
    registered_names, _, registry_error = registry.snapshot()
    if registry_error:
        st.error(f"تعذر قراءة بيانات الأشخاص: {registry_error}")
    elif not registered_names:
        st.info("لا يوجد أشخاص مسجلون.")
    else:
        people_rows = []
        for name in sorted(registered_names, key=lambda value: str(value).casefold()):
            directory = person_directory(name)
            count = photo_count(directory) if directory is not None else "—"
            people_rows.append({"الاسم": name, "عدد الصور": count})
        st.dataframe(people_rows, hide_index=True, width="stretch")

    st.caption("التقط صورة واضحة للوجه لإضافته إلى بيانات التعرف.")
    if st.button("إضافة شخص", type="primary"):
        st.session_state["add_person_dialog_open"] = True
    saved_person = st.session_state.pop("person_saved", None)
    if saved_person:
        st.success(f"تمت إضافة {saved_person} وتحديث بيانات التعرف.")

with log_tab:
    attendance_rows = todays_attendance()
    if attendance_rows is None:
        st.error("تعذر قراءة سجل الحضور.")
    elif not attendance_rows:
        st.info("لا يوجد حضور مسجل اليوم.")
    else:
        st.dataframe(attendance_rows, hide_index=True, use_container_width=True)

if st.session_state.get("add_person_dialog_open"):
    add_person_dialog(registry)