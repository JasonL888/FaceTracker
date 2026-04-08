import cv2
import face_recognition
import numpy as np
import os
from datetime import datetime

from db_util import IMAGE_STORAGE, get_existing_faces, insert_new_face, insert_new_video_source, get_video_sources, get_face_samples_count, insert_face_sample

NUM_VIDEO_FRAMES_UPDATE = 1500  # Number of frames to process from each video (approx 1 min at 25 fps)
NUM_VIDEO_FRAMES_SEARCH = 300   # Number of frames to process from each video (approx 12 secs at 25 fps)
SKIP_FRAMES = 25        # Process every Nth frame to speed up processing
TOLERANCE = 0.4         # Face recognition tolerance (lowered from 0.6 to reduce false positives)
#MIN_FACE_DISTANCE = 0.15  # Reject matches closer than this; indicates a likely duplicate/corrupt embedding

def process_and_store_video(video_path):
    video_name = os.path.basename(video_path)
    cap = cv2.VideoCapture(video_path)
    
    # Load existing faces from DB
    known_ids, known_encodings = get_existing_faces()

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        # process only up to NUM_VIDEO_FRAMES
        if frame_count >= NUM_VIDEO_FRAMES_UPDATE:
            break
        
        # Process every n-th frame to save CPU
        if frame_count % SKIP_FRAMES == 0:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_frame)
            face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

            for encoding, location in zip(face_encodings, face_locations):
                match_id = None
                if known_encodings:
                    # Calculate distances to all known faces
                    distances = face_recognition.face_distance(known_encodings, encoding)
                    best_match_index = np.argmin(distances)
                    
                    # Check if the closest match is within our tolerance
                    if distances[best_match_index] <= TOLERANCE:
                        match_id = known_ids[best_match_index]
                        match_distance = distances[best_match_index]
                        print(f"Closest match found: Face ID {match_id} (distance: {match_distance:.6f})")

                if match_id is None:
                    # New Face Detected
                    match_id = insert_new_face(encoding)
                    print(f"New face detected with ID: {match_id}")
                    known_ids.append(match_id)
                    known_encodings.append(encoding)

                # Update Video Source
                insert_new_video_source(match_id, video_name)
                print(f"Associated face ID {match_id} with video {video_name}")

                # Save Sample Image (if less than 5)
                if get_face_samples_count(match_id) < 5:
                    top, right, bottom, left = location
                    face_img = frame[top:bottom, left:right]
                    img_path = f"{IMAGE_STORAGE}/face_{match_id}_{datetime.now().strftime('%f')}.jpg"
                    cv2.imwrite(img_path, face_img)
                    insert_face_sample(match_id, img_path)
                    print(f"Saved sample image for face ID {match_id} at {img_path}")
        
        frame_count += 1
    cap.release()

def search_faces_in_video(video_path):
    video_name = os.path.basename(video_path)
    known_ids, known_encodings = get_existing_faces()
    
    cap = cv2.VideoCapture(video_path)
    found_matches = set()

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        # process only up to NUM_VIDEO_FRAMES
        if frame_count >= NUM_VIDEO_FRAMES_SEARCH:
            break
        
        # Process every n-th frame to save CPU
        if frame_count % SKIP_FRAMES == 0:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_encodings = face_recognition.face_encodings(rgb_frame)

            for encoding in face_encodings:
                if known_encodings:
                    distances = face_recognition.face_distance(known_encodings, encoding)
                    best_match_index = np.argmin(distances)
                    
                    if distances[best_match_index] <= TOLERANCE:
                        found_matches.add(known_ids[best_match_index])
        
        frame_count += 1

    print(f"Detected {len(found_matches)} recognized faces from DB:")
    for f_id in found_matches:
        videos = get_video_sources(f_id)
        print(f" - Face ID {f_id}: Previously seen in {videos}")
    
    cap.release()

def process_and_store_image(image_path, video_path):
    image_file_name = os.path.basename(image_path)
    video_file_name = os.path.basename(video_path)
    
    # 1. Load existing data for comparison
    known_ids, known_encodings = get_existing_faces()

    # 2. Load and analyze the image
    image = face_recognition.load_image_file(image_path)
    # Convert for OpenCV (needed if you want to crop/save samples)
    cv_image = cv2.imread(image_path)
    
    face_locations = face_recognition.face_locations(image)
    face_encodings = face_recognition.face_encodings(image, face_locations)

    print(f"Found {len(face_encodings)} face(s) and {len(face_locations)} face locations in {image_file_name}")

    for encoding, location in zip(face_encodings, face_locations):
        match_id = None
        
        # Check if face exists in DB
        if known_encodings:
            distances = face_recognition.face_distance(known_encodings, encoding)
            best_match_index = np.argmin(distances)
            
            if distances[best_match_index] <= TOLERANCE:
                match_id = known_ids[best_match_index]
                match_distance = distances[best_match_index]
                print(f"Closest match found: Face ID #{match_id} (distance: {match_distance:.6f})")
            else:
                print(f"No match within tolerance, closest {best_match_index} distance: {distances[best_match_index]}")

        if match_id is None:
            # 3. Handle New Identity
            match_id = insert_new_face(encoding)
            # Update local lists so we can detect multiple NEW faces in the same image
            known_ids.append(match_id)
            known_encodings.append(encoding)
            print(f"Created new Face ID: #{match_id}")

        # 4. Associate this image file name with the face
        insert_new_video_source(match_id, video_file_name)
        print(f"Associated Face ID #{match_id} with video source: {video_file_name}")

        # 5. Save Sample Crop (if space available in the 5-image limit)
        if get_face_samples_count(match_id) < 5:
            top, right, bottom, left = location
            
            # --- START OF UPDATE: Add Padding ---
            img_height, img_width = cv_image.shape[:2]
            
            # Define padding (e.g., 25% of the face height/width)
            v_pad = int((bottom - top) * 0.25)
            h_pad = int((right - left) * 0.25)

            # Apply padding while clamping to image boundaries
            new_top = max(0, top - v_pad)
            new_bottom = min(img_height, bottom + v_pad)
            new_left = max(0, left - h_pad)
            new_right = min(img_width, right + h_pad)
            
            # Crop using the new expanded coordinates
            face_img = cv_image[new_top:new_bottom, new_left:new_right]
            # --- END OF UPDATE ---
            
            timestamp = datetime.now().strftime('%f')
            save_path = f"{IMAGE_STORAGE}/face_{match_id}_{timestamp}.jpg"
            cv2.imwrite(save_path, face_img)
            
            insert_face_sample(match_id, save_path)
            print(f"Saved padded sample image for Face ID #{match_id} at {save_path}")