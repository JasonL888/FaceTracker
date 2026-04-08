import sqlite3
import os
import time
from datetime import datetime
import shutil
import numpy as np

DB_PATH = "./DB/face_data.db"
IMAGE_STORAGE = "./DB/detected_faces"
EMBEDDING_DTYPE = np.float64
EMBEDDING_SIZE = 128


def get_db_connection():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    return conn


def init_db():
    os.makedirs(IMAGE_STORAGE, exist_ok=True)

    conn = get_db_connection()
    cursor = conn.cursor()
    # Stores unique face identities and their embeddings
    cursor.execute(
        """CREATE TABLE IF NOT EXISTS unique_faces 
                      (id INTEGER PRIMARY KEY, canonical_id INTEGER DEFAULT 0, name TEXT NOT NULL DEFAULT '', embedding BLOB)"""
    )
    # Stores paths to sample images (up to 5 per face)
    cursor.execute(
        """CREATE TABLE IF NOT EXISTS face_samples 
                      (face_id INTEGER, image_path TEXT)"""
    )
    # Stores video filenames associated with a face
    cursor.execute(
        """CREATE TABLE IF NOT EXISTS video_sources 
                      (face_id INTEGER, video_name TEXT, UNIQUE(face_id, video_name))"""
    )
    conn.commit()
    conn.close()


def get_face_by_id(face_id):
    conn = get_db_connection()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("SELECT id, canonical_id FROM unique_faces WHERE id = ?", (face_id,))
    face = cursor.fetchone()

    if face:
        # Fetch Images
        cursor.execute(
            "SELECT image_path FROM face_samples WHERE face_id = ?", (face_id,)
        )
        images = [row["image_path"] for row in cursor.fetchall()]

        # Fetch Video Sources
        cursor.execute(
            "SELECT video_name FROM video_sources WHERE face_id = ?", (face_id,)
        )
        sources = [row["video_name"] for row in cursor.fetchall()]

        conn.close()
        return {
            "id": face["id"],
            "canonical_id": face["canonical_id"],
            "images": images,
            "sources": sources,
        }
    conn.close()
    return None


def get_existing_faces():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, embedding FROM unique_faces")
    rows = cursor.fetchall()
    conn.close()

    known_ids = []
    known_encodings = []

    for row in rows:
        face_id, blob = row[0], row[1]
        if not blob:
            continue
        try:
            enc = np.frombuffer(blob, dtype=EMBEDDING_DTYPE)
        except Exception:
            # fallback: try reading as float32 then cast
            enc = np.frombuffer(blob, dtype=np.float32).astype(EMBEDDING_DTYPE)

        # validate expected embedding size (common face_recognition size = 128)
        if enc.size != EMBEDDING_SIZE:
            # skip malformed embeddings
            continue

        known_ids.append(face_id)
        known_encodings.append(enc)

    return known_ids, known_encodings


def insert_new_face(embedding):
    conn = get_db_connection()
    cursor = conn.cursor()
    arr = np.asarray(embedding, dtype=EMBEDDING_DTYPE)
    if arr.size != EMBEDDING_SIZE:
        raise ValueError(f"Embedding must have size {EMBEDDING_SIZE}, got {arr.size}")
    cursor.execute("INSERT INTO unique_faces (embedding) VALUES (?)", (arr.tobytes(),))
    face_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return face_id


def insert_new_video_source(face_id, video_name):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT OR IGNORE INTO video_sources (face_id, video_name) VALUES (?, ?)",
        (face_id, video_name),
    )
    conn.commit()
    conn.close()


def get_video_sources(face_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT video_name FROM video_sources WHERE face_id = ?", (face_id,))
    videos = [row[0] for row in cursor.fetchall()]
    conn.close()
    return videos


def get_face_samples_count(face_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM face_samples WHERE face_id = ?", (face_id,))
    count = cursor.fetchone()[0]
    conn.close()
    return count


def insert_face_sample(face_id, image_path):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO face_samples (face_id, image_path) VALUES (?, ?)",
        (face_id, image_path),
    )
    conn.commit()
    conn.close()


def get_all_faces_with_details():
    """Fetches all faces, their sample images, and video sources."""
    conn = get_db_connection()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("SELECT id, canonical_id FROM unique_faces")
    faces = cursor.fetchall()

    face_list = []
    for face in faces:
        f_id = face["id"]

        # Get sample images
        cursor.execute("SELECT image_path FROM face_samples WHERE face_id = ?", (f_id,))
        images = [row["image_path"] for row in cursor.fetchall()]

        # Get video sources
        cursor.execute(
            "SELECT video_name FROM video_sources WHERE face_id = ?", (f_id,)
        )
        videos = [row["video_name"] for row in cursor.fetchall()]

        face_list.append(
            {
                "id": f_id,
                "canonical_id": face["canonical_id"],
                "images": images,
                "videos": videos,
            }
        )

    conn.close()
    return face_list


def delete_face_complete(face_id):
    """Deletes files from disk and removes all references from the DB."""
    conn = get_db_connection()
    cursor = conn.cursor()

    # 1. Fetch image paths to delete files
    cursor.execute("SELECT image_path FROM face_samples WHERE face_id = ?", (face_id,))
    images = cursor.fetchall()

    for img_row in images:
        file_path = img_row[0]
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
        except Exception as e:
            print(f"Error deleting file {file_path}: {e}")

    # 2. Cleanup DB records
    cursor.execute("DELETE FROM unique_faces WHERE id = ?", (face_id,))
    cursor.execute("DELETE FROM face_samples WHERE face_id = ?", (face_id,))
    cursor.execute("DELETE FROM video_sources WHERE face_id = ?", (face_id,))

    conn.commit()
    conn.close()


def update_canonical_ids(face_ids, canonical_id):
    """Updates the canonical_id for a list of face IDs."""
    conn = get_db_connection()
    cursor = conn.cursor()

    placeholders = ", ".join(["?"] * len(face_ids))
    query = f"UPDATE unique_faces SET canonical_id = ? WHERE id IN ({placeholders})"

    cursor.execute(query, [canonical_id] + face_ids)
    conn.commit()
    conn.close()


def delete_video_source(face_id, video_name):
    """Deletes a video source for a specific face."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "DELETE FROM video_sources WHERE face_id = ? AND video_name = ?",
        (face_id, video_name),
    )
    conn.commit()
    conn.close()


def update_video_source(face_id, old_video_name, new_video_name):
    """Updates a video source name for a specific face."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE video_sources SET video_name = ? WHERE face_id = ? AND video_name = ?",
        (new_video_name, face_id, old_video_name),
    )
    conn.commit()
    conn.close()


def delete_face_sample(face_id, image_path):
    """Deletes a sample image file from disk and removes its DB record."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "DELETE FROM face_samples WHERE face_id = ? AND image_path = ?",
        (face_id, image_path),
    )
    conn.commit()
    conn.close()
    # Resolve file by basename within IMAGE_STORAGE to handle varying stored path formats
    filename = os.path.basename(image_path)
    full_path = os.path.join(IMAGE_STORAGE, filename)
    try:
        if os.path.exists(full_path):
            os.remove(full_path)
        elif os.path.exists(image_path):
            os.remove(image_path)
        else:
            print(f"Sample image not found for deletion: {full_path}")
    except Exception as e:
        print(f"Error deleting sample image {full_path}: {e}")


def delete_video_source(face_id, video_name):
    """Deletes a video source for a specific face."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "DELETE FROM video_sources WHERE face_id = ? AND video_name = ?",
        (face_id, video_name),
    )
    conn.commit()
    conn.close()


def update_video_source(face_id, old_video_name, new_video_name):
    """Updates a video source name for a specific face."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE video_sources SET video_name = ? WHERE face_id = ? AND video_name = ?",
        (new_video_name, face_id, old_video_name),
    )
    conn.commit()
    conn.close()


def cleanup_temp_files():
    """Removes old temp files that weren't properly discarded."""
    now = time.time()
    for f in os.listdir(IMAGE_STORAGE):
        if f.startswith("temp_"):
            file_path = os.path.join(IMAGE_STORAGE, f)
            # If file is older than 1 hour
            if os.stat(file_path).st_mtime < now - 3600:
                os.remove(file_path)
