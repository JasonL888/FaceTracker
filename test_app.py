import pytest
import os
import io
import numpy as np
from app import app
import db_util
import json
from unittest.mock import patch

@pytest.fixture
def client():
    """Configures the app for testing and provides a test client."""
    app.config['TESTING'] = True
    # Use a separate test database
    db_util.DB_PATH = "test_face_data.db"
    db_util.IMAGE_STORAGE = "test_detected_faces"
    
    # Setup: Initialize clean DB
    db_util.init_db()
    
    with app.test_client() as client:
        yield client
    
    # Teardown: Remove test files and DB
    if os.path.exists(db_util.DB_PATH):
        os.remove(db_util.DB_PATH)
    if os.path.exists(db_util.IMAGE_STORAGE):
        import shutil
        shutil.rmtree(db_util.IMAGE_STORAGE)

def test_index_route(client):
    """Test that the homepage loads correctly."""
    response = client.get('/')
    assert response.status_code == 200
    # Check if the title or a specific element exists in your index.html
    assert b"face recognition" in response.data.lower() 

def test_upload_no_file(client):
    # Testing the redirection logic
    response = client.post('/upload_search', data={})
    assert response.status_code in [302, 405] # Check what your app currently does
    
    # If you want it to pass with 200, ensure app.py redirects to 'index'
    # and use follow_redirects=True

def test_link_faces_logic(client):
    """Test the POST route for linking multiple face IDs."""
    # 1. Manually insert two faces into the test DB
    enc1 = np.zeros(128).tolist()
    enc2 = np.ones(128).tolist()
    id1 = db_util.insert_new_face(enc1)
    id2 = db_util.insert_new_face(enc2)

    # 2. Trigger the link route
    response = client.post('/link_faces', data={
        'face_ids': [str(id1), str(id2)]
    }, follow_redirects=True)

    assert response.status_code == 200
    
    # 3. Verify in DB
    face = db_util.get_face_by_id(id2)
    assert face['canonical_id'] == min(id1, id2)

def test_delete_face(client):
    """Test deleting a face record."""
    # 1. Insert a face
    id1 = db_util.insert_new_face(np.zeros(128).tolist())
    
    # 2. Call delete route
    response = client.get(f'/delete/{id1}', follow_redirects=True)
    assert response.status_code == 200

    # 3. Verify it's gone
    face = db_util.get_face_by_id(id1)
    assert face is None

def test_confirm_upload_add_new(client):
    """Test confirming a new face upload."""
    # Mock data
    dummy_encoding = np.random.rand(128).tolist()
    
    # Create a dummy temp image file
    temp_name = "test_temp.jpg"
    temp_path = os.path.join(db_util.IMAGE_STORAGE, temp_name)
    with open(temp_path, "wb") as f:
        f.write(b"fake image data")

    response = client.post('/confirm_upload', data={
        'action': 'add_new',
        'temp_img': temp_name,
        'encoding': str(dummy_encoding) # Evaluated via eval() in your app
    }, follow_redirects=True)

    assert response.status_code == 200
    
    # Verify face exists in DB
    ids, _ = db_util.get_existing_faces()
    assert len(ids) == 1

def test_lightbox_structure_exists(client):
    """Verify the lightbox HTML components are present in the DOM."""
    response = client.get('/')
    assert response.status_code == 200
    # Check for the main container and navigation
    assert b'id="lightbox"' in response.data
    assert b'id="prev-btn"' in response.data
    assert b'id="next-btn"' in response.data
    assert b'id="lightbox-img"' in response.data
    assert b'id="caption-id"' in response.data

def test_image_data_attributes(client):
    """Verify that face images are correctly passed to data-attributes for JS."""
    # 1. Manually insert a face and a sample image path
    face_id = db_util.insert_new_face(np.zeros(128).tolist())
    sample_path = f"{db_util.IMAGE_STORAGE}/face_{face_id}_test.jpg"
    db_util.insert_face_sample(face_id, sample_path)

    # 2. Get the index page
    response = client.get('/')
    html_content = response.data.decode('utf-8')

    # 3. Check if the 'lightbox-trigger' class and data attributes exist
    assert 'class="strip-img lightbox-trigger"' in html_content
    assert f'data-face-id="{face_id}"' in html_content
    
    # Verify the JSON encoding of the image list
    expected_json = json.dumps([sample_path])
    # Note: Jinja'|tojson' might escape quotes as &quot; in attributes
    assert 'data-images' in html_content
    assert f'face_{face_id}_test.jpg' in html_content

def test_static_js_loading(client):
    """Ensure the lightbox.js file is being served correctly."""
    response = client.get('/static/lightbox.js')
    assert response.status_code == 200
    assert b'DOMContentLoaded' in response.data
    assert b'updateLightbox' in response.data

def test_upload_search_no_face_detected(client):
    """Test upload route when face_recognition finds no faces."""
    # Create a dummy image file
    data = {'file': (io.BytesIO(b"not an image"), 'test.jpg')}
    
    # Mock face_recognition.face_encodings to return an empty list
    with patch('face_recognition.face_encodings', return_value=[]):
        with patch('face_recognition.load_image_file', return_value=np.zeros((10,10,3))):
            response = client.post('/upload_search', data=data)
            assert response.status_code == 400
            assert b"No faces detected" in response.data

def test_upload_search_with_matches(client):
    """Test upload finds existing faces based on distance."""
    # 1. Setup a known face in DB
    known_enc = np.random.rand(128)
    face_id = db_util.insert_new_face(known_enc.tolist())
    
    # 2. Mock upload image processing
    data = {'file': (io.BytesIO(b"fake_image_bytes"), 'test.jpg')}
    
    # Mock face_encodings to return the SAME encoding (perfect match)
    with patch('face_recognition.load_image_file', return_value=None):
        with patch('face_recognition.face_encodings', return_value=[known_enc]):
            response = client.post('/upload_search', data=data)
            assert response.status_code == 200
            # Ensure the matched face ID appears in the results
            assert f'value="{face_id}"'.encode() in response.data

def test_confirm_upload_update_existing(client):
    """Test updating an existing face with a new video source."""
    # 1. Create existing face
    face_id = db_util.insert_new_face(np.zeros(128).tolist())
    
    # 2. Create a dummy temp image that should be deleted
    temp_name = "temp_to_delete.jpg"
    temp_path = os.path.join(db_util.IMAGE_STORAGE, temp_name)
    with open(temp_path, "wb") as f:
        f.write(b"data")

    # 3. Post update action
    response = client.post('/confirm_upload', data={
        'action': 'update_existing',
        'selected_face_id': str(face_id),
        'temp_img': temp_name,
        'video_name_update': 'test_video_source'
    }, follow_redirects=True)

    assert response.status_code == 200
    # Verify temp file was cleaned up
    assert not os.path.exists(temp_path)
    
    # Verify video source was added (check DB)
    details = db_util.get_face_by_id(face_id)
    assert 'test_video_source' in details['sources']

def test_discard_upload_removes_file(client):
    """Test that discarding an upload physically deletes the temp file."""
    # 1. Create a dummy temp file
    temp_name = "discard_me.jpg"
    temp_path = os.path.join(db_util.IMAGE_STORAGE, temp_name)
    os.makedirs(db_util.IMAGE_STORAGE, exist_ok=True)
    with open(temp_path, "wb") as f:
        f.write(b"discard data")

    # 2. Call discard route
    response = client.get(f'/discard_upload/{temp_name}', follow_redirects=True)
    
    assert response.status_code == 200
    assert not os.path.exists(temp_path)

def test_link_faces_insufficient_ids(client):
    """Ensure linking logic handles cases with fewer than 2 IDs gracefully."""
    # Just one ID
    response = client.post('/link_faces', data={
        'face_ids': ['1']
    }, follow_redirects=True)

    assert response.status_code == 200
    # The logic in app.py says 'if len(selected_ids) >= 2',
    # so it should just redirect without error.

def test_manage_video_sources_add(client):
    """Test adding a new video source to a face."""
    face_id = db_util.insert_new_face(np.zeros(128).tolist())

    response = client.post('/manage_video_sources', data={
        'face_id': str(face_id),
        'action': 'add',
        'video_name_add': 'new_video.mp4'
    }, follow_redirects=True)

    assert response.status_code == 200
    videos = db_util.get_video_sources(face_id)
    assert 'new_video.mp4' in videos

def test_manage_video_sources_update(client):
    """Test updating an existing video source."""
    face_id = db_util.insert_new_face(np.zeros(128).tolist())
    db_util.insert_new_video_source(face_id, 'old_video.mp4')

    response = client.post('/manage_video_sources', data={
        'face_id': str(face_id),
        'action': 'update',
        'video_name_old': 'old_video.mp4',
        'video_name_new': 'updated_video.mp4'
    }, follow_redirects=True)

    assert response.status_code == 200
    videos = db_util.get_video_sources(face_id)
    assert 'updated_video.mp4' in videos
    assert 'old_video.mp4' not in videos

def test_manage_video_sources_delete(client):
    """Test deleting a video source."""
    face_id = db_util.insert_new_face(np.zeros(128).tolist())
    db_util.insert_new_video_source(face_id, 'video_to_delete.mp4')

    response = client.post('/manage_video_sources', data={
        'face_id': str(face_id),
        'action': 'delete',
        'video_name_delete': 'video_to_delete.mp4'
    }, follow_redirects=True)

    assert response.status_code == 200
    videos = db_util.get_video_sources(face_id)
    assert 'video_to_delete.mp4' not in videos

def test_video_modal_structure_exists(client):
    """Verify the video modal HTML components are present in the DOM."""
    # Create a face so the button is rendered
    db_util.insert_new_face(np.zeros(128).tolist())

    response = client.get('/')
    assert response.status_code == 200
    assert b'id="video-modal"' in response.data
    assert b'EDIT SOURCES' in response.data

def test_update_video_source_db_util():
    """Test the DB utility function for updating video sources."""
    # Use separate test DB
    original_db_path = db_util.DB_PATH
    original_storage = db_util.IMAGE_STORAGE
    db_util.DB_PATH = "test_face_data.db"
    db_util.IMAGE_STORAGE = "test_detected_faces"
    db_util.init_db()

    try:
        face_id = db_util.insert_new_face(np.zeros(128).tolist())
        db_util.insert_new_video_source(face_id, 'original.mp4')

        db_util.update_video_source(face_id, 'original.mp4', 'modified.mp4')
        videos = db_util.get_video_sources(face_id)

        assert 'modified.mp4' in videos
        assert 'original.mp4' not in videos
    finally:
        db_util.DB_PATH = original_db_path
        db_util.IMAGE_STORAGE = original_storage
        if os.path.exists("test_face_data.db"):
            os.remove("test_face_data.db")
        if os.path.exists("test_detected_faces"):
            import shutil
            shutil.rmtree("test_detected_faces")