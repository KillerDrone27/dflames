#!/usr/bin/env bash
# Download the open-license (SIL OFL) Google Fonts used by render_video.py
set -euo pipefail
cd "$(dirname "$0")" && mkdir -p fonts && cd fonts
B=https://raw.githubusercontent.com/google/fonts/main/ofl
curl -sSL -o GreatVibes-Regular.ttf      "$B/greatvibes/GreatVibes-Regular.ttf"
curl -sSL -o PlayfairDisplay.ttf         "$B/playfairdisplay/PlayfairDisplay%5Bwght%5D.ttf"
curl -sSL -o PlayfairDisplay-Italic.ttf  "$B/playfairdisplay/PlayfairDisplay-Italic%5Bwght%5D.ttf"
curl -sSL -o Montserrat.ttf              "$B/montserrat/Montserrat%5Bwght%5D.ttf"
