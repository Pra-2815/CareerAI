#!/usr/bin/env bash
cd "$(dirname "$0")"
python3 -m pip install -r requirements.txt
python3 selftest.py
python3 -m streamlit run app.py
