#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
python -m unittest discover -s tests -v
python predict.py --test-index 0
python predict.py --image data/examples/mnist_test_0.png
python predict.py --image data/examples/mnist_test_0_white_bg.png --invert
