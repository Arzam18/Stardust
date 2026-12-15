#!/bin/sh
# Points the Homebrew formula at a release tag: packaging/homebrew/update.sh v1.1.0
# Then copy stardust.rb to Formula/stardust.rb in the tap repository and push it.
set -eu
tag=${1:?usage: update.sh <tag>}
repo=${REPO:-farilyaz/Stardust}
here=$(dirname "$0")
url="https://github.com/$repo/archive/refs/tags/$tag.tar.gz"
sum=$(curl -fsSL "$url" | shasum -a 256 | awk '{ print $1 }')
sed -i.bak -e "s|^  url \".*\"|  url \"$url\"|" -e "s|^  sha256 \".*\"|  sha256 \"$sum\"|" "$here/stardust.rb"
rm -f "$here/stardust.rb.bak"
grep -E '^  (url|sha256) ' "$here/stardust.rb"
