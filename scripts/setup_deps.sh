#!/bin/sh
# SPDX-License-Identifier: LGPL-2.1-or-later
# setup_deps.sh - fetch the sources this project builds against
#
#   third_party/jellyfin-ffmpeg   jellyfin-ffmpeg $JFF_TAG with all of
#                                 Jellyfin's debian/patches applied and
#                                 committed locally as the baseline
#   third_party/nv-codec-headers  the nv-codec-headers commit Jellyfin uses
#   third_party/prefix            installed ffnvcodec.pc for configure
set -e
JFF_TAG=${JFF_TAG:-v8.1.3-2}
here=$(cd "$(dirname "$0")/.." && pwd)
tp="$here/third_party"
mkdir -p "$tp"

if [ ! -d "$tp/jellyfin-ffmpeg" ]; then
    git clone -q --depth 1 --branch "$JFF_TAG" https://github.com/jellyfin/jellyfin-ffmpeg.git "$tp/jellyfin-ffmpeg"
    (
        cd "$tp/jellyfin-ffmpeg"
        while read -r p; do
            case "$p" in ''|\#*) continue ;; esac
            patch -p1 -s --no-backup-if-mismatch < "debian/patches/$p"
        done < debian/patches/series
        git add -A > /dev/null
        git -c user.name=setup -c user.email=setup@localhost commit -q -m "jellyfin patches applied"
    )
    echo "jellyfin-ffmpeg $JFF_TAG ready (patches applied)"
fi

if [ ! -d "$tp/nv-codec-headers" ]; then
    commit=$(sed -n 's/^SCRIPT_COMMIT="\(.*\)"/\1/p' "$tp/jellyfin-ffmpeg/builder/scripts.d/50-ffnvcodec.sh")
    git clone -q https://github.com/FFmpeg/nv-codec-headers.git "$tp/nv-codec-headers"
    (cd "$tp/nv-codec-headers" && git checkout -q "$commit")
    echo "nv-codec-headers $commit ready"
fi
make -s -C "$tp/nv-codec-headers" PREFIX="$tp/prefix" install > /dev/null
echo "dependencies in $tp"
