#!/bin/sh
# Installs the Stardust chess engines from their GitHub releases: stardust
# (hand-written pruning) and starwanderer (with the learned move pruner, experimental).
#
#   curl -fsSL https://raw.githubusercontent.com/farilyaz/Stardust/main/install.sh | sh
#
# Settings, as environment variables (for `curl ... | sh`, put them before `sh`):
#   STARDUST_ENGINES       which engines to install (default: "stardust starwanderer")
#   STARDUST_VERSION       a release tag such as v1.0.0 (default: the latest release)
#   STARDUST_INSTALL_DIR   where the binary goes (default: ~/.local/bin)
#   STARDUST_TARGET        a build name such as linux-x86-64 (default: detected)
#   STARDUST_DRY_RUN=1     print what would be downloaded and installed, change nothing
#   STARDUST_DOWNLOAD_URL  a mirror holding the release files (needs STARDUST_VERSION)
#
# On Windows, download the .zip for your CPU from the releases page instead.
set -eu

NAME=stardust             # the main engine's name; release files are named after it
ENGINES=${STARDUST_ENGINES:-stardust starwanderer}
REPO=farilyaz/Stardust    # the GitHub repository that publishes releases
VERSION=${STARDUST_VERSION:-latest}
DIR=${STARDUST_INSTALL_DIR:-$HOME/.local/bin}
TARGET=${STARDUST_TARGET:-}
DRY=${STARDUST_DRY_RUN:-0}

say() { printf '%s\n' "$*" >&2; }
die() { say "error: $*"; exit 1; }

if command -v curl >/dev/null 2>&1; then
  get() { curl -fsSL --retry 3 -o "$2" "$1"; }
  exists() { curl -fsIL -o /dev/null "$1"; }
  latest() { curl -fsSIL -o /dev/null -w '%{url_effective}' "https://github.com/$REPO/releases/latest"; }
elif command -v wget >/dev/null 2>&1; then
  get() { wget -q -O "$2" "$1"; }
  exists() { wget -q --spider "$1"; }
  latest() { wget -q -S --spider "https://github.com/$REPO/releases/latest" 2>&1 | sed -n 's/^ *[Ll]ocation: *//p' | tail -1 | tr -d '\r'; }
else
  die "need curl or wget"
fi

# Pick the build for this machine.
if [ -z "$TARGET" ]; then
  os=$(uname -s)
  arch=$(uname -m)
  case "$os" in
    Darwin)
      # A shell running under Rosetta reports x86_64 on Apple silicon.
      if [ "$arch" = arm64 ] || [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ]; then
        TARGET=macos-arm64
      else
        TARGET=macos-x86-64
      fi ;;
    Linux)
      case "$arch" in
        x86_64 | amd64)
          if grep -qw avx2 /proc/cpuinfo 2>/dev/null; then TARGET=linux-x86-64-avx2; else TARGET=linux-x86-64; fi ;;
        aarch64 | arm64) TARGET=linux-arm64 ;;
        *) die "no prebuilt binary for Linux on $arch; build from source with: cargo install --git https://github.com/$REPO" ;;
      esac ;;
    MINGW* | MSYS* | CYGWIN*)
      die "on Windows, download the .zip from https://github.com/$REPO/releases/latest" ;;
    *) die "no prebuilt binary for $os; build from source with: cargo install --git https://github.com/$REPO" ;;
  esac
fi

if [ "$VERSION" = latest ]; then
  url=$(latest) || die "could not reach github.com"
  VERSION=${url##*/}
  case "$VERSION" in v*) ;; *) die "could not find the latest release of $REPO" ;; esac
fi

base=${STARDUST_DOWNLOAD_URL:-https://github.com/$REPO/releases/download/$VERSION}
asset="$NAME-$VERSION-$TARGET"
say "Installing $ENGINES $VERSION ($TARGET) into $DIR"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT INT TERM

# Releases from the one that added archives on ship $asset.tar.gz; older ones only the bare binary.
if exists "$base/$asset.tar.gz"; then
  file="$asset.tar.gz"
elif exists "$base/$asset"; then
  file="$asset"
else
  die "release $VERSION has no build named $asset (see https://github.com/$REPO/releases)"
fi

if [ "$DRY" = 1 ]; then
  say "dry run: would download $base/$file"
  for e in $ENGINES; do say "dry run: would install $DIR/$e"; done
  exit 0
fi

get "$base/$file" "$tmp/$file" || die "download failed: $base/$file"

if get "$base/SHA256SUMS" "$tmp/SHA256SUMS" 2>/dev/null; then
  want=$(awk -v f="$file" '$2 == f || $2 == "*" f { print $1 }' "$tmp/SHA256SUMS")
  if command -v sha256sum >/dev/null 2>&1; then
    have=$(sha256sum "$tmp/$file" | awk '{ print $1 }')
  else
    have=$(shasum -a 256 "$tmp/$file" | awk '{ print $1 }')
  fi
  [ -n "$want" ] || die "$file is not listed in SHA256SUMS"
  [ "$want" = "$have" ] || die "checksum mismatch for $file"
  say "Checksum verified"
else
  say "warning: release $VERSION has no SHA256SUMS; skipping the checksum check"
fi

mkdir -p "$DIR"
installed=""
case "$file" in
  *.tar.gz)
    tar -xzf "$tmp/$file" -C "$tmp"
    src="$tmp/$asset" ;;
  *)
    # Only stardust was published as a bare binary.
    mkdir "$tmp/bare"
    mv "$tmp/$file" "$tmp/bare/$NAME"
    src="$tmp/bare" ;;
esac
for e in $ENGINES; do
  if [ ! -f "$src/$e" ]; then
    say "warning: release $VERSION has no $e; skipping it"
    continue
  fi
  chmod +x "$src/$e"
  mv -f "$src/$e" "$DIR/$e"
  # A file downloaded by a browser is quarantined on macOS; curl downloads are not, but clear it anyway.
  [ "$(uname -s)" = Darwin ] && xattr -d com.apple.quarantine "$DIR/$e" 2>/dev/null || true
  say "Installed $DIR/$e"
  installed="$installed $e"
done
[ -n "$installed" ] || die "nothing installed: none of ($ENGINES) is in $file"

case ":$PATH:" in
  *":$DIR:"*) ;;
  *) say "Note: $DIR is not on your PATH. Add it, or run the engines from there directly." ;;
esac
set -- $installed
say "Add them to a chess GUI as UCI engines, or try: $1 bench"
