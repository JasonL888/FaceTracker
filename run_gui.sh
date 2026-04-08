#!/bin/bash

export FLASK_APP=app.py
export FLASK_ENV=development
uv run flask run --host=127.0.0.1 --port=5000
