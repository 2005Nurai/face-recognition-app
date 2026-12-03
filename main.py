import os
import time
import uuid
from typing import Optional

import cv2
import face_recognition
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import database

app = FastAPI(title="Face Recognition System")
database.init_db()

app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/photos", StaticFiles(directory=database.PHOTOS_DIR), name="photos")

# Порог расстояния dlib: меньше = строже, больше = мягче
MATCH_THRESHOLD = 0.45

# Анти-спам для журнала при потоковой проверке
LOG_COOLDOWN = 10
last_logged: dict[str, float] = {}
_cache = {"t": 0.0, "samples": [], "enc": []}


def get_cached_samples():
    if time.time() - _cache["t"] > 5:
        s = database.get_all_samples_for_matching()
        _cache.update(t=time.time(), samples=s, enc=[x["encoding"] for x in s])
    return _cache["samples"], _cache["enc"]


def invalidate_cache():
    _cache["t"] = 0.0


@app.get("/", response_class=HTMLResponse)
async def mobile_page() -> str:
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/admin", response_class=HTMLResponse)
async def admin_page() -> str:
    with open("static/admin.html", "r", encoding="utf-8") as f:
        return f.read()


def bytes_to_rgb(image_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Не удалось прочитать изображение")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def extract_single_face_encoding(rgb: np.ndarray) -> tuple[Optional[np.ndarray], Optional[str]]:
    locations = face_recognition.face_locations(rgb)
    if len(locations) == 0:
        return None, "На одном из фото лицо не найдено."
    if len(locations) > 1:
        return None, "На одном из фото найдено больше одного лица. Оставьте одно."
    encodings = face_recognition.face_encodings(rgb, known_face_locations=locations)
    return encodings[0], None


def calc_confidence(dist: float) -> float:
    return round(max(0.0, min(100.0, (1.0 - dist) * 100.0)), 1)


@app.get("/api/persons")
async def api_list_persons():
    return {"ok": True, "persons": database.list_persons_with_samples()}


@app.post("/api/persons")
async def api_create_person(
    person_id: str = Form(...),
    full_name: str = Form(...),
    files: list[UploadFile] = File(...),
):
    clean_id = person_id.strip()
    clean_name = full_name.strip()

    if not clean_id or not clean_name:
        return JSONResponse({"ok": False, "message": "Укажите уникальный ID и ФИО."}, status_code=400)

    if database.person_exists(clean_id):
        return JSONResponse({"ok": False, "message": f"ID '{clean_id}' уже используется."}, status_code=400)

    valid_files = [f for f in files if f and f.filename]
    if not valid_files:
        return JSONResponse({"ok": False, "message": "Загрузите хотя бы одну фотографию."}, status_code=400)

    prepared_samples: list[tuple[bytes, np.ndarray]] = []
    for upload in valid_files:
        raw = await upload.read()
        try:
            rgb = bytes_to_rgb(raw)
        except ValueError:
            return JSONResponse(
                {"ok": False, "message": f"Файл '{upload.filename}' не является корректным изображением."},
                status_code=400,
            )
        enc, err = extract_single_face_encoding(rgb)
        if err or enc is None:
            return JSONResponse({"ok": False, "message": f"{err} (файл: {upload.filename})"}, status_code=400)
        prepared_samples.append((raw, enc))

    database.create_person(clean_id, clean_name)
    person_folder = os.path.join(database.PHOTOS_DIR, clean_id)
    os.makedirs(person_folder, exist_ok=True)

    for raw, enc in prepared_samples:
        filename = f"{uuid.uuid4().hex[:10]}.jpg"
        rel_path = os.path.join(database.PHOTOS_DIR, clean_id, filename).replace("\\", "/")
        with open(rel_path, "wb") as out:
            out.write(raw)
        database.add_face_sample(clean_id, rel_path, enc)

    invalidate_cache()
    return {"ok": True, "message": f"Добавлен: {clean_name} (ID: {clean_id}, фото: {len(prepared_samples)})"}


@app.post("/api/persons/{person_id}/samples")
async def api_add_samples(person_id: str, files: list[UploadFile] = File(...)):
    if not database.person_exists(person_id):
        raise HTTPException(status_code=404, detail="Человек не найден")

    valid_files = [f for f in files if f and f.filename]
    if not valid_files:
        return JSONResponse({"ok": False, "message": "Выберите фото для добавления."}, status_code=400)

    prepared_samples: list[tuple[bytes, np.ndarray]] = []
    for upload in valid_files:
        raw = await upload.read()
        try:
            rgb = bytes_to_rgb(raw)
        except ValueError:
            return JSONResponse({"ok": False, "message": f"Некорректный файл: {upload.filename}"}, status_code=400)
        enc, err = extract_single_face_encoding(rgb)
        if err or enc is None:
            return JSONResponse({"ok": False, "message": f"{err} (файл: {upload.filename})"}, status_code=400)
        prepared_samples.append((raw, enc))

    person_folder = os.path.join(database.PHOTOS_DIR, person_id)
    os.makedirs(person_folder, exist_ok=True)

    for raw, enc in prepared_samples:
        filename = f"{uuid.uuid4().hex[:10]}.jpg"
        rel_path = os.path.join(database.PHOTOS_DIR, person_id, filename).replace("\\", "/")
        with open(rel_path, "wb") as out:
            out.write(raw)
        database.add_face_sample(person_id, rel_path, enc)

    invalidate_cache()
    return {"ok": True, "message": f"Добавлено фото: {len(prepared_samples)}"}


@app.put("/api/persons/{old_id}")
async def api_update_person(old_id: str, new_id: str = Form(...), full_name: str = Form(...)):
    if not database.person_exists(old_id):
        raise HTTPException(status_code=404, detail="Запись не найдена")

    clean_new_id = new_id.strip()
    clean_name = full_name.strip()
    if not clean_new_id or not clean_name:
        return JSONResponse({"ok": False, "message": "ID и ФИО не могут быть пустыми."}, status_code=400)

    if clean_new_id != old_id and database.person_exists(clean_new_id):
        return JSONResponse({"ok": False, "message": f"ID '{clean_new_id}' уже занят."}, status_code=400)

    database.update_person(old_id, clean_new_id, clean_name)
    invalidate_cache()
    return {"ok": True, "message": "Данные обновлены."}


@app.delete("/api/persons/{person_id}")
async def api_delete_person(person_id: str):
    if not database.person_exists(person_id):
        raise HTTPException(status_code=404, detail="Запись не найдена")
    database.delete_person(person_id)
    invalidate_cache()
    return {"ok": True, "message": "Человек удалён из базы."}


@app.delete("/api/samples/{sample_id}")
async def api_delete_sample(sample_id: int):
    database.delete_face_sample(sample_id)
    invalidate_cache()
    return {"ok": True, "message": "Фотография удалена."}


@app.post("/api/recognize")
async def api_recognize(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        rgb = bytes_to_rgb(raw)
    except ValueError:
        return {"ok": False, "message": "Не удалось прочитать кадр.", "faces": []}

    locations = face_recognition.face_locations(rgb)
    encodings = face_recognition.face_encodings(rgb, known_face_locations=locations)

    if not encodings:
        database.add_recognition_log(None, "Лицо не найдено", 0.0, None)
        return {"ok": True, "faces": [], "summary": "Лицо не найдено"}

    samples, known_encodings = get_cached_samples()
    if not samples:
        database.add_recognition_log(None, "Неизвестный", 0.0, None)
        return {
            "ok": True,
            "faces": [
                {"found": False, "person_id": None, "full_name": "Неизвестный", "confidence": 0.0, "distance": None}
                for _ in encodings
            ],
            "summary": "Неизвестный (база пуста)",
        }

    results = []
    for enc in encodings:
        distances = face_recognition.face_distance(known_encodings, enc)
        best_idx = int(np.argmin(distances))
        best_dist = float(distances[best_idx])
        best_sample = samples[best_idx]

        if best_dist <= MATCH_THRESHOLD:
            confidence = calc_confidence(best_dist)
            item = {
                "found": True,
                "person_id": best_sample["person_id"],
                "full_name": best_sample["full_name"],
                "confidence": confidence,
                "distance": round(best_dist, 3),
            }
            database.add_recognition_log(
                best_sample["person_id"],
                best_sample["full_name"],
                confidence,
                round(best_dist, 3),
            )
        else:
            item = {
                "found": False,
                "person_id": None,
                "full_name": "Неизвестный",
                "confidence": 0.0,
                "distance": round(best_dist, 3),
            }
            database.add_recognition_log(None, "Неизвестный", 0.0, round(best_dist, 3))

        results.append(item)

    return {"ok": True, "faces": results}


@app.post("/api/stream")
async def api_stream(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        rgb = bytes_to_rgb(raw)
    except ValueError:
        return {"ok": False, "faces": []}

    h, w = rgb.shape[:2]
    locations = face_recognition.face_locations(rgb)
    encodings = face_recognition.face_encodings(rgb, known_face_locations=locations)
    samples, known = get_cached_samples()

    faces = []
    for (top, right, bottom, left), enc in zip(locations, encodings):
        name, pid, conf, dist = "Неизвестный", None, 0.0, None
        if known:
            d = face_recognition.face_distance(known, enc)
            i = int(np.argmin(d))
            dist = float(d[i])
            if dist <= MATCH_THRESHOLD:
                name = samples[i]["full_name"]
                pid = samples[i]["person_id"]
                conf = calc_confidence(dist)

        key = pid or "unknown"
        now = time.time()
        if now - last_logged.get(key, 0) > LOG_COOLDOWN:
            last_logged[key] = now
            database.add_recognition_log(pid, name, conf, round(dist, 3) if dist is not None else None)

        faces.append({
            "found": pid is not None,
            "person_id": pid,
            "full_name": name,
            "confidence": conf,
            "box": {
                "x": max(0.0, min(1.0, left / w)),
                "y": max(0.0, min(1.0, top / h)),
                "w": max(0.0, min(1.0, (right - left) / w)),
                "h": max(0.0, min(1.0, (bottom - top) / h)),
            },
        })

    return {"ok": True, "faces": faces}


@app.get("/api/logs")
async def api_get_logs(limit: int = 100):
    return {"ok": True, "logs": database.get_recognition_logs(limit=limit)}