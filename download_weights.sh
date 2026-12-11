#!/usr/bin/env bash
# Download and extract Consist-Retinex pretrained weights into ./weights
set -e
URL="https://github.com/xujianscut/Consist-Retinex/releases/download/v1.0/cr_weights.tar.gz"
mkdir -p weights
echo "Downloading pretrained weights..."
curl -L "$URL" -o weights/cr_weights.tar.gz
tar xzf weights/cr_weights.tar.gz -C weights
rm -f weights/cr_weights.tar.gz
# the v1.0 archive uses the old TDN file names
for f in weights/tdn/*_Diff_TDN.pth; do
  if [ -e "$f" ]; then mv "$f" "${f%_Diff_TDN.pth}_TDN.pth"; fi
done
echo "Done. Weights extracted to ./weights"
find weights -name '*.pth' | sort
