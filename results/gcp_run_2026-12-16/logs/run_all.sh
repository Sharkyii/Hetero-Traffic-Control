#!/bin/bash
export SDL_VIDEODRIVER=dummy
cd ~/htc
echo "START $(date -u)"
echo "== CALIBRATION $(date -u)"
~/venv/bin/python main.py --calibrate --segments ~/Traffic-Modelling-/new_sim/segments_new_versions --trials 50
echo "== CALIBRATION EXIT $? $(date -u)"
echo "== BENCHMARK $(date -u)"
~/venv/bin/python main.py --benchmark --workers 16
echo "== BENCHMARK EXIT $? $(date -u)"
echo "== FIGURES $(date -u)"
~/venv/bin/python main.py --figures
echo "== FIGURES EXIT $? $(date -u)"
echo "ALL DONE $(date -u)"
