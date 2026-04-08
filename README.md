# Face Tracking Web Application
- Goal is to track faces 

## Usage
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

### Miscellaneous 

#### Scripts
- `run_gui.sh`
    - starts up the app


## Testing
### Testing Pre-Req
- set to virtual env, install pytest pre-req
```bash
source .venv/bin/activate
uv add pytest pytest-flask pytest-cov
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
- activate with `source .venv/bin/activate`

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

## To-Do
- TBD

## References
- [face_recognition github](https://github.com/ageitgey/face_recognition)
- [face_recognition API doc](https://face-recognition.readthedocs.io/en/latest/face_recognition.html)
