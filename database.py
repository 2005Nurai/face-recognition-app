import json
import os
import sqlite3
from datetime import datetime
from typing import Optional
import numpy as np

DB_PATH = "faces.db"
PHOTOS_DIR = "photos"


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    os.makedirs(PHOTOS_DIR, exist_ok=True)
    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS persons (
            id TEXT PRIMARY KEY,
            full_name TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS face_samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id TEXT NOT NULL,
            photo_path TEXT NOT NULL,
            encoding TEXT NOT NULL,
            FOREIGN KEY (person_id) REFERENCES persons (id) ON DELETE CASCADE
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS recognition_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            recognized_at TEXT NOT NULL,
            person_id TEXT,
            matched_name TEXT NOT NULL,
            confidence REAL NOT NULL,
            distance REAL
        )
        """
    )

    conn.commit()
    conn.close()


def person_exists(person_id: str) -> bool:
    conn = get_conn()
    row = conn.execute("SELECT 1 FROM persons WHERE id = ?", (person_id,)).fetchone()
    conn.close()
    return row is not None


def create_person(person_id: str, full_name: str) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_conn()
    conn.execute(
        "INSERT INTO persons (id, full_name, created_at) VALUES (?, ?, ?)",
        (person_id, full_name, now),
    )
    conn.commit()
    conn.close()


def update_person(old_id: str, new_id: str, full_name: str) -> None:
    conn = get_conn()
    cur = conn.cursor()

    if old_id != new_id:
        old_row = cur.execute("SELECT created_at FROM persons WHERE id = ?", (old_id,)).fetchone()
        created_at = old_row["created_at"] if old_row else datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        cur.execute(
            "INSERT INTO persons (id, full_name, created_at) VALUES (?, ?, ?)",
            (new_id, full_name, created_at),
        )

        samples = cur.execute(
            "SELECT id, photo_path FROM face_samples WHERE person_id = ?", (old_id,)
        ).fetchall()

        old_dir = os.path.join(PHOTOS_DIR, old_id)
        new_dir = os.path.join(PHOTOS_DIR, new_id)
        if os.path.isdir(old_dir):
            os.makedirs(os.path.dirname(new_dir), exist_ok=True)
            if not os.path.exists(new_dir):
                os.rename(old_dir, new_dir)

        for s in samples:
            filename = os.path.basename(s["photo_path"])
            updated_path = os.path.join(PHOTOS_DIR, new_id, filename).replace("\\", "/")
            cur.execute(
                "UPDATE face_samples SET person_id = ?, photo_path = ? WHERE id = ?",
                (new_id, updated_path, s["id"]),
            )

        cur.execute("DELETE FROM persons WHERE id = ?", (old_id,))
    else:
        cur.execute(
            "UPDATE persons SET full_name = ? WHERE id = ?",
            (full_name, old_id),
        )

    conn.commit()
    conn.close()


def delete_person(person_id: str) -> None:
    conn = get_conn()
    samples = conn.execute(
        "SELECT photo_path FROM face_samples WHERE person_id = ?", (person_id,)
    ).fetchall()
    conn.execute("DELETE FROM persons WHERE id = ?", (person_id,))
    conn.commit()
    conn.close()

    for s in samples:
        full_path = s["photo_path"]
        if full_path and os.path.isfile(full_path):
            try:
                os.remove(full_path)
            except OSError:
                pass

    person_dir = os.path.join(PHOTOS_DIR, person_id)
    if os.path.isdir(person_dir) and not os.listdir(person_dir):
        try:
            os.rmdir(person_dir)
        except OSError:
            pass


def add_face_sample(person_id: str, photo_path: str, encoding: np.ndarray) -> None:
    conn = get_conn()
    encoded_json = json.dumps(encoding.tolist())
    conn.execute(
        "INSERT INTO face_samples (person_id, photo_path, encoding) VALUES (?, ?, ?)",
        (person_id, photo_path.replace("\\", "/"), encoded_json),
    )
    conn.commit()
    conn.close()


def delete_face_sample(sample_id: int) -> None:
    conn = get_conn()
    row = conn.execute(
        "SELECT photo_path FROM face_samples WHERE id = ?", (sample_id,)
    ).fetchone()
    conn.execute("DELETE FROM face_samples WHERE id = ?", (sample_id,))
    conn.commit()
    conn.close()

    if row and row["photo_path"] and os.path.isfile(row["photo_path"]):
        try:
            os.remove(row["photo_path"])
        except OSError:
            pass


def list_persons_with_samples() -> list[dict]:
    conn = get_conn()
    persons = conn.execute(
        "SELECT id, full_name, created_at FROM persons ORDER BY created_at DESC, id ASC"
    ).fetchall()
    samples = conn.execute(
        "SELECT id, person_id, photo_path FROM face_samples ORDER BY id ASC"
    ).fetchall()
    conn.close()

    samples_by_person: dict[str, list[dict]] = {}
    for s in samples:
        samples_by_person.setdefault(s["person_id"], []).append(
            {"id": s["id"], "photo_path": s["photo_path"]}
        )

    result = []
    for p in persons:
        p_samples = samples_by_person.get(p["id"], [])
        result.append(
            {
                "id": p["id"],
                "full_name": p["full_name"],
                "created_at": p["created_at"],
                "samples_count": len(p_samples),
                "samples": p_samples,
            }
        )
    return result


def get_all_samples_for_matching() -> list[dict]:
    conn = get_conn()
    rows = conn.execute(
        """
        SELECT fs.person_id, p.full_name, fs.encoding
        FROM face_samples fs
        JOIN persons p ON p.id = fs.person_id
        """
    ).fetchall()
    conn.close()

    result = []
    for r in rows:
        result.append(
            {
                "person_id": r["person_id"],
                "full_name": r["full_name"],
                "encoding": np.array(json.loads(r["encoding"]), dtype=np.float64),
            }
        )
    return result


def add_recognition_log(
    person_id: Optional[str],
    matched_name: str,
    confidence: float,
    distance: Optional[float],
) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_conn()
    conn.execute(
        """
        INSERT INTO recognition_logs (recognized_at, person_id, matched_name, confidence, distance)
        VALUES (?, ?, ?, ?, ?)
        """,
        (now, person_id, matched_name, confidence, distance),
    )
    conn.commit()
    conn.close()


def get_recognition_logs(limit: int = 100) -> list[dict]:
    conn = get_conn()
    rows = conn.execute(
        """
        SELECT id, recognized_at, person_id, matched_name, confidence, distance
        FROM recognition_logs
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]
