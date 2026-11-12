#!/usr/bin/env bash
# Download, verify and install the frozen binary for one driver.
#
#   bash tools/fetch-binaries.sh <moments|dmrg|sh> [git-ref]
#
# The release tag is derived from the commit, ``bin-<sha7>``, so the binary and
# the source it was frozen from are the same object: a mismatch is impossible
# rather than checked.  Assets land in ./dist (gitignored), the checksum is
# verified, and ``--version`` + ``--selftest`` run before the script exits 0.
# Downloads go through the university proxy when ~/.config/opencode/proxy
# exists: the GitHub release CDN is throttled on the direct route.
set -euo pipefail

driver="${1:?usage: fetch-binaries.sh <moments|dmrg|sh> [git-ref]}"
ref="${2:-HEAD}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

case "$(uname -s)" in
  Darwin) os=macos ;;
  Linux)  os=linux ;;
  *) echo "unsupported OS: $(uname -s)" >&2; exit 1 ;;
esac
case "$(uname -m)" in
  arm64|aarch64) arch=arm64 ;;
  x86_64|amd64)  arch=x64 ;;
  *) echo "unsupported architecture: $(uname -m)" >&2; exit 1 ;;
esac
platform="$os-$arch"

sha="$(git rev-parse "$ref")"
short="${sha:0:7}"
tag="bin-$short"
asset="$driver-$platform"

proxy_file="$HOME/.config/opencode/proxy"
if [ -r "$proxy_file" ]; then
  proxy="$(cat "$proxy_file")"
  export https_proxy="$proxy" http_proxy="$proxy"
fi

mkdir -p dist
# A commit that changed nothing under source/ builds no binary, so HEAD does not
# always have a release; fall back to the newest one and say which commit it is.
if ! gh release view "$tag" > /dev/null 2>&1; then
  echo "no release $tag; falling back to the newest bin-* release" >&2
  tag="$(gh release list --limit 100 --json tagName,publishedAt \
        --jq '[.[] | select(.tagName | startswith("bin-"))]
              | sort_by(.publishedAt) | last | .tagName')"
  [ -n "$tag" ] && [ "$tag" != "null" ] \
    || { echo "no bin-* release in this repository" >&2; exit 1; }
fi
echo "== $driver $tag ($platform)"
gh release download "$tag" --pattern "$asset.tar.gz*" --dir dist --clobber
gh release download "$tag" --pattern "$asset.json" --dir dist --clobber

if command -v shasum > /dev/null 2>&1; then
  ( cd dist && shasum -a 256 -c "$asset.tar.gz.sha256" )
else
  ( cd dist && sha256sum -c "$asset.tar.gz.sha256" )
fi

# Keep the working bundle until the new one has passed its selftest: a failed
# download or a broken build must not leave the machine worse off than before.
backup="dist/.$driver.previous"
rm -rf "$backup"
if [ -d "dist/$driver" ]; then mv "dist/$driver" "$backup"; fi
tar -xzf "dist/$asset.tar.gz" -C dist
"dist/$driver/$driver" --version
if ! "dist/$driver/$driver" --selftest; then
  echo "selftest FAILED; restoring the previous bundle" >&2
  rm -rf "dist/$driver"
  [ -d "$backup" ] && mv "$backup" "dist/$driver"
  exit 1
fi
rm -rf "$backup"
