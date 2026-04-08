from flask import (
    Flask,
    render_template,
    send_from_directory,
    redirect,
    url_for,
    request,
)
import os
import uuid

import face_recognition
import numpy as np

import db_util  # Import your utility module
from face_util import TOLERANCE

app = Flask(__name__)

# Ensure the database exists before the first request when using `flask run`
db_util.init_db()
db_util.cleanup_temp_files()


@app.route("/")
def index():
    # Using the new utility function
    faces = db_util.get_all_faces_with_details()
    return render_template("index.html", faces=faces)


@app.route("/detected_faces/<path:filename>")
def custom_static(filename):
    return send_from_directory(db_util.IMAGE_STORAGE, filename)


@app.route("/delete/<int:face_id>")
def delete_face(face_id):
    # Logic moved to db_util
    db_util.delete_face_complete(face_id)
    return redirect(url_for("index"))


@app.route("/link_faces", methods=["POST"])
def link_faces():
    selected_ids = request.form.getlist("face_ids")

    if len(selected_ids) >= 2:
        int_ids = [int(f_id) for f_id in selected_ids]
        canonical_id = min(int_ids)
        # Logic moved to db_util
        db_util.update_canonical_ids(int_ids, canonical_id)

    return redirect(url_for("index"))


@app.route("/upload_search", methods=["POST"])
def upload_search():
    if "file" not in request.files:
        return redirect(request.url)

    file = request.files["file"]
    if file.filename == "":
        return redirect(request.url)

    # Save temporary file for processing
    temp_filename = f"temp_{uuid.uuid4().hex}.jpg"
    temp_path = os.path.join(db_util.IMAGE_STORAGE, temp_filename)
    file.save(temp_path)

    # 1. Load and Encode Uploaded Image
    image = face_recognition.load_image_file(temp_path)
    encodings = face_recognition.face_encodings(image)

    if not encodings:
        os.remove(temp_path)
        return "No faces detected in the uploaded image.", 400

    upload_encoding = encodings[0]  # Take first face found

    # 2. Compare with DB
    known_ids, known_encodings = db_util.get_existing_faces()
    results = []

    if known_encodings:
        distances = face_recognition.face_distance(known_encodings, upload_encoding)
        # Get indices of matches within tolerance, sorted by distance
        match_indices = np.where(distances <= TOLERANCE)[0]
        sorted_indices = match_indices[np.argsort(distances[match_indices])][:3]

        for idx in sorted_indices:
            f_id = known_ids[idx]
            dist = distances[idx]
            details = db_util.get_face_by_id(f_id)
            details["distance"] = round(float(dist), 4)
            results.append(details)

    # If no matches, we'll need the encoding to add it later
    # For simplicity in this demo, we pass the temp path to the template
    return render_template(
        "upload_result.html",
        results=results,
        temp_img=temp_filename,
        encoding=upload_encoding.tolist(),
    )


@app.route("/confirm_upload", methods=["POST"])
def confirm_upload():
    action = request.form.get("action")
    temp_img_path = os.path.join(db_util.IMAGE_STORAGE, request.form.get("temp_img"))

    if action == "add_new":
        encoding = np.array(eval(request.form.get("encoding")))
        video_name = request.form.get("video_name_new")  # Get new source

        # 1. Create the new face record
        face_id = db_util.insert_new_face(encoding)

        # 2. Move temp image to permanent storage
        new_path = f"{db_util.IMAGE_STORAGE}/face_{face_id}_{uuid.uuid4().hex[:8]}.jpg"
        os.rename(temp_img_path, new_path)
        db_util.insert_face_sample(face_id, new_path)

        # 3. Log the video source if provided
        if video_name:
            db_util.insert_new_video_source(face_id, video_name)

    elif action == "update_existing":
        face_id = request.form.get("selected_face_id")
        video_name = request.form.get("video_name_update")  # Get update source

        if not face_id:
            # Handle case where user didn't select a radio button
            return "Please select an identity to update.", 400

        if os.path.exists(temp_img_path):
            # Generate a permanent filename
            new_filename = f"face_{face_id}_{uuid.uuid4().hex[:8]}.jpg"
            new_path = os.path.join(db_util.IMAGE_STORAGE, new_filename)

            # Move file and update DB
            os.rename(temp_img_path, new_path)
            db_util.insert_face_sample(int(face_id), new_path)

        if video_name:
            db_util.insert_new_video_source(int(face_id), video_name)

    return redirect(url_for("index"))


@app.route("/manage_video_sources", methods=["POST"])
def manage_video_sources():
    """Add, update, or delete video sources for a face."""
    action = request.form.get("action")
    face_id = request.form.get("face_id")

    if not face_id:
        return redirect(url_for("index"))

    if action == "add":
        video_name = request.form.get("video_name_add")
        if video_name:
            db_util.insert_new_video_source(int(face_id), video_name)
    elif action == "update":
        old_video_name = request.form.get("video_name_old")
        new_video_name = request.form.get("video_name_new")
        if old_video_name and new_video_name:
            db_util.update_video_source(int(face_id), old_video_name, new_video_name)
    elif action == "delete":
        video_name = request.form.get("video_name_delete")
        if video_name:
            db_util.delete_video_source(int(face_id), video_name)

    return redirect(url_for("index"))


@app.route("/delete_sample_image", methods=["POST"])
def delete_sample_image():
    face_id = request.form.get("face_id")
    image_path = request.form.get("image_path")
    if face_id and image_path:
        db_util.delete_face_sample(int(face_id), image_path)
    return redirect(url_for("index"))


@app.route("/discard_upload/<path:temp_img>")
def discard_upload(temp_img):
    """Deletes the temporary upload file and returns to index."""
    if temp_img:
        # Construct path using the same logic as your other routes
        temp_path = os.path.join(db_util.IMAGE_STORAGE, temp_img)
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
                print(f"Temporary file {temp_img} discarded.")
        except Exception as e:
            print(f"Error discarding temporary file: {e}")

    return redirect(url_for("index"))


if __name__ == "__main__":
    # Ensure DB is initialized before starting
    db_util.init_db()
    db_util.cleanup_temp_files()
    app.run(debug=True, port=5000)
