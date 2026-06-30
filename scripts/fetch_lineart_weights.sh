#!/usr/bin/env bash
# Download pretrained weights for the neural line-art backends.
#
#   source .venv/bin/activate
#   ./scripts/fetch_lineart_weights.sh            # all backends
#   ./scripts/fetch_lineart_weights.sh anilines   # just AniLines (basic + detail)
#   ./scripts/fetch_lineart_weights.sh anime2sketch
#
# Weights live on Google Drive; we fetch them with gdown. The repos themselves
# (cloned under weights/) are git-ignored, as are the .pth files.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WHICH="${1:-all}"

python -c "import gdown" 2>/dev/null || { echo "installing gdown..."; \
    (uv pip install gdown --python "$ROOT/.venv/bin/python" || python -m pip install gdown); }

# Google Drive file ids (from each project's README)
A2S_NETG_FOLDER="1Srf-WYUixK0wiUddc9y3pNKHHno5PN6R"   # folder containing netG.pth
ANILINES_BASIC="14Bp8mbQAbiR1rQrEsFp-uNdOou8hoCFr"
ANILINES_DETAIL="12U1Mwlonoipk2Yvr12mNaFB30foy420o"

fetch_anilines() {
    local d="$ROOT/weights/AniLines/weights"; mkdir -p "$d"
    [ -s "$d/basic.pth" ]  || gdown "$ANILINES_BASIC"  -O "$d/basic.pth"
    [ -s "$d/detail.pth" ] || gdown "$ANILINES_DETAIL" -O "$d/detail.pth"
}

fetch_anime2sketch() {
    local d="$ROOT/weights/Anime2Sketch/weights"; mkdir -p "$d"
    if [ ! -s "$d/netG.pth" ]; then
        # netG.pth lives in a Drive folder; download it then move into place
        local tmp; tmp="$(mktemp -d)"
        gdown --folder "$A2S_NETG_FOLDER" -O "$tmp" || true
        local found; found="$(find "$tmp" -name 'netG.pth' | head -1 || true)"
        [ -n "$found" ] && mv "$found" "$d/netG.pth"
        rm -rf "$tmp"
    fi
    [ -s "$d/netG.pth" ] || echo "WARN: netG.pth not fetched (Drive folder download may need a browser)."
}

case "$WHICH" in
    anilines)     fetch_anilines ;;
    anime2sketch) fetch_anime2sketch ;;
    all)          fetch_anilines; fetch_anime2sketch ;;
    *) echo "usage: $0 [all|anilines|anime2sketch]"; exit 1 ;;
esac
echo "done."
