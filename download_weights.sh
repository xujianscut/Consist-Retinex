#!/usr/bin/env bash
# Download and extract Consist-Retinex pretrained weights into ./weights
set -e
URL="https://github.com/xujianscut/Consist-Retinex/releases/download/v1.0/cr_weights.tar.gz"
mkdir -p weights
echo "Downloading pretrained weights..."
curl -L "$URL" -o weights/cr_weights.tar.gz
tar xzf weights/cr_weights.tar.gz -C weights
rm -f weights/cr_weights.tar.gz
echo "Done. Weights extracted to ./weights"
find weights -name '*.pth' | sort
