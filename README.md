# Video Tracking Web Application
- Goal is to track videos based on faces 

## Usage
### DB Pre-requisites
- Verify following exists:
    - `.env` with PASSWORD
- run `restore.sh`

### View GUI
- Execute `./run_gui.sh`


#### GUI Features
- Link related faces
    - select same faces and click `Link Faces`

- Delete faces
    - click on `Archive` button

- Upload image for face recogition
    - select file
    - click on `Run Analysis`

### Shutdown GUI and clean-up
- `Ctrl-C` to stop the GUI
- Backup with `backup.sh`
- Cleanup with `cleanup.sh`

### Miscellaneous 
#### Process faces in images and import to DB (via notebook)
##### Pre-requisites
- Refer to [DB pre-requisites](#db-pre-requisites)
- Verify following exists
    - folder `Images` 
        - with one of more sub-folder `<video file basename>`
            - one or more png image files

##### Notebook usage
- use notebook `process_image_files.ipynb


#### Scripts
- `backup.sh`
    - backs up the DB and the Images folder
- `clean_db.sh`
    - removes the DB and the Images folder
- `restore.sh`
    - restores the DB from zip file after cleanup
- `decrypt_script`
    - used by the deprecated notebook to decrypt the videos using .env file


## Testing
### Testing Pre-Req
- set to virtual env, install pytest pre-req
```bash
pyenv activate deeplearn
pip install pytest pytest-flask pytest-cov
```

### Execute Tests
- run tests
```bash
./run_tests.sh
```

### PyTest notes
- uses `pytest.ini` 
- options to test with coverage statistics
```bash
pytest --cov=app -cov=db_util --cov=face_util test_app.py
```
- options to test with visual HTML report
    - use browser to view `htmlcov/index.html`
```bash
pytest --cov=app -cov=db_util --cov=face_util --cov-report=html test_app.py
```

## Architecture and Design
### Virtual Environment
- activate with `pyenv activate deeplearn`

### Code
- uses Flask with 
    - `app.py`
    - HTML templates in `templates/`
    - css in `static/`
- uses sqlite DB
    - via `db_util.py`
- face recognition wrappers
    - via `face_util.py`

### Face Recognition
- stores unique faces as embedding
- use distances with tolerance of < 0.4 for matching

## Deprecated
- notebook `Deprecated/process_encrypted_files.ipynb`
    - still working but not effective
        - scans video frames of first min or so to recognize faces
- notebook `Deprecated/face_recognition.ipynb`
    - original notebook to recognize faces from video frames

## To-Do
- On GUI, upload image, upon confirming match, should add as sample image
- On GUI, view sample image, able to disassociate to face_id and re-associate to another face_id

## References
- [face_recognition github](https://github.com/ageitgey/face_recognition)
- [face_recognition API doc](https://face-recognition.readthedocs.io/en/latest/face_recognition.html)
