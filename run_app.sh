#!/usr/bin/env bash
# Launch Forensic Sketch Studio on macOS / Linux
cd "$(dirname "$0")" && python -m streamlit run app.py "$@"
