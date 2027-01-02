#!/usr/bin/env bash
# Builds the macOS release artefacts from a release build:
#   dist/ScaleUP.app                               app bundle: Info.plist, icon.icns, both binaries, any
#                                                  libonnxruntime*.dylib in Contents/MacOS
#   dist/scaleup-<version>-macos.dmg               compressed disk image of the bundle
#   dist/scaleup-<version>-<target>.tar.gz         archive: scaleup, scaleup-app, dylibs, LICENSE,
#                                                  README.md, models/licenses/
# A second build directory makes the bundle universal (lipo) and adds that target's archive; `ort`
# 2.0.0-rc.15 ships no prebuilt ONNX Runtime for x86_64-apple-darwin, so releases are arm64-only.
#
# Signing (packaging/SIGNING.md), from the environment:
#   SCALEUP_SIGN_IDENTITY   "Developer ID Application: <name> (<TEAMID>)" or its SHA-1. Unset, empty or
#                           "-": ad-hoc signature, no hardened runtime, no notarization
#   SCALEUP_SIGN_KEYCHAIN   keychain that holds the identity (optional)
#   APPLE_API_KEY_PATH, APPLE_API_KEY, APPLE_API_ISSUER
#                           App Store Connect API key (path of the .p8, key id, issuer id); together
#                           with an identity they turn on notarization and stapling
# Usage: packaging/bundle_macos.sh <version> <aarch64-bin-dir> [x86_64-bin-dir] [out-dir]
set -euo pipefail
version="$1"
arm="${2:-target/aarch64-apple-darwin/release}"
x86="${3:-}"
out="${4:-dist}"
app="$out/ScaleUP.app"
macos="$app/Contents/MacOS"
res="$app/Contents/Resources"
dmg="$out/scaleup-$version-macos.dmg"

identity="${SCALEUP_SIGN_IDENTITY:--}"
signer=(--sign "$identity")
if [ -n "${SCALEUP_SIGN_KEYCHAIN:-}" ]; then
  signer+=(--keychain "$SCALEUP_SIGN_KEYCHAIN")
fi
notarize=0
if [ "$identity" != "-" ] && [ -n "${APPLE_API_KEY_PATH:-}" ]; then
  : "${APPLE_API_KEY:?the key id is required with APPLE_API_KEY_PATH}"
  : "${APPLE_API_ISSUER:?the issuer id is required with APPLE_API_KEY_PATH}"
  command -v jq > /dev/null || { echo "jq is required to read the notary service's answer" >&2; exit 1; }
  notary_auth=(--key "$APPLE_API_KEY_PATH" --key-id "$APPLE_API_KEY" --issuer "$APPLE_API_ISSUER")
  notarize=1
fi
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

copy_docs() {
  mkdir -p "$1/models/licenses"
  cp LICENSE README.md "$1/"
  cp models/licenses/*.txt "$1/models/licenses/"
}

# merge <name>: universal when an x86_64 build is present, else the arm64 file.
merge() {
  if [ -n "$x86" ] && [ -f "$x86/$1" ]; then
    lipo -create "$x86/$1" "$arm/$1" -output "$macos/$1"
  else
    cp -L "$arm/$1" "$macos/$1"
  fi
}

# sign_code <path> [codesign options]: Developer ID, hardened runtime, secure timestamp. No
# entitlements: see packaging/SIGNING.md.
sign_code() {
  local path="$1"
  shift
  codesign --force --options runtime --timestamp "${signer[@]}" "$@" "$path"
}

# sign_tree <dir> [main-executable]: signs every Mach-O below dir, libraries before executables. The
# main executable of a bundle is left out: signing the bundle signs it.
sign_tree() {
  local dir="$1" main="${2:-}" file kind
  local -a programs=()
  while IFS= read -r -d '' file; do
    kind="$(file -b "$file")"
    [[ "$kind" == *Mach-O* ]] || continue
    if [ "$file" = "$main" ]; then
      continue
    elif [[ "$kind" == *executable* ]]; then
      programs+=("$file")
    else
      sign_code "$file"
    fi
  done < <(find "$dir" -type f -print0)
  for file in ${programs[@]+"${programs[@]}"}; do
    case "$(basename "$file")" in
      scaleup) sign_code "$file" --identifier com.scaleup.cli ;;
      scaleup-app) sign_code "$file" --identifier com.scaleup.app ;;
      *) sign_code "$file" ;;
    esac
  done
}

# notarize_file <zip-or-dmg>: submits, waits, prints the log and stops unless the status is Accepted.
# notarytool's exit status is not documented, so only the status in its answer counts.
notarize_file() {
  local file="$1" answer="$work/notary.json" id status
  echo "notarizing $(basename "$file")"
  xcrun notarytool submit "$file" "${notary_auth[@]}" --wait --timeout 45m --output-format json > "$answer" || true
  cat "$answer"
  echo
  id="$(jq -r '.id // empty' "$answer" || true)"
  status="$(jq -r '.status // empty' "$answer" || true)"
  if [ -n "$id" ]; then
    xcrun notarytool log "$id" "${notary_auth[@]}" || true
  fi
  if [ "$status" != "Accepted" ]; then
    echo "::error::notarization of $(basename "$file") ended with status '${status:-unknown}'"
    exit 1
  fi
}

# staple <app-or-dmg>: a fresh ticket can take a moment to become available.
staple() {
  local attempt
  for attempt in 1 2 3 4 5; do
    if xcrun stapler staple "$1"; then
      xcrun stapler validate "$1"
      return 0
    fi
    echo "stapling attempt $attempt failed"
    sleep 15
  done
  echo "::error::could not staple $1"
  exit 1
}

rm -rf "$app"
mkdir -p "$macos" "$res" "$out"

# --- app bundle -----------------------------------------------------------------------------------
merge scaleup
merge scaleup-app
chmod 755 "$macos/scaleup" "$macos/scaleup-app"

# ONNX Runtime is linked statically on macOS (pyke binaries); copy any dylib `ort` did produce so the
# bundle keeps working when moved.
shopt -s nullglob
for lib in "$arm"/libonnxruntime*.dylib; do
  merge "$(basename "$lib")"
done
shopt -u nullglob

sed "s/SCALEUP_VERSION/$version/g" packaging/Info.plist > "$app/Contents/Info.plist"
printf 'APPL????' > "$app/Contents/PkgInfo"
if [ ! -f assets/icon.icns ]; then
  packaging/make_icns.sh crates/scaleup-app/assets/icon.png assets/icon.icns
fi
cp assets/icon.icns "$res/icon.icns"
copy_docs "$res"

if [ "$identity" = "-" ]; then
  # Ad-hoc signature so Gatekeeper reports "unidentified developer" rather than "damaged".
  codesign --force --deep --sign - "$app"
else
  # Inside out: nested code, then the bundle, which signs scaleup-app and seals the resources.
  sign_tree "$app" "$macos/scaleup-app"
  sign_code "$app"
fi

# --- per-target archive directories: signed now, packed after notarization ------------------------
stage_archive() {
  local target="$1" bin_dir="$2" stage
  stage="$work/archives/scaleup-$version-$target"
  mkdir -p "$stage"
  cp -L "$bin_dir/scaleup" "$bin_dir/scaleup-app" "$stage/"
  shopt -s nullglob
  for lib in "$bin_dir"/libonnxruntime*.dylib; do
    cp -L "$lib" "$stage/"
  done
  shopt -u nullglob
  copy_docs "$stage"
  if [ "$identity" != "-" ]; then
    sign_tree "$stage"
  fi
}
stage_archive aarch64-apple-darwin "$arm"
if [ -n "$x86" ]; then
  stage_archive x86_64-apple-darwin "$x86"
fi

# --- notarize the app and the loose binaries, staple the app --------------------------------------
# One zip holds both. Only the app can carry its ticket; Gatekeeper looks up the one of the loose
# binaries online. The app is stapled before it goes in the dmg, so a copy of it opens offline.
if [ "$notarize" = 1 ]; then
  mkdir -p "$work/payload"
  ditto "$app" "$work/payload/ScaleUP.app"
  ditto "$work/archives" "$work/payload/archives"
  ditto -c -k "$work/payload" "$work/payload.zip"
  notarize_file "$work/payload.zip"
  staple "$app"
fi

# --- disk image -----------------------------------------------------------------------------------
# -srcfolder names the folder whose contents fill the volume, so the app goes in a folder of its own.
# ditto keeps the signature and the stapled ticket.
mkdir -p "$work/volume"
ditto "$app" "$work/volume/ScaleUP.app"
hdiutil create -volname ScaleUP -srcfolder "$work/volume" -ov -format UDZO "$dmg"
if [ "$identity" != "-" ]; then
  codesign --force --timestamp "${signer[@]}" "$dmg"
fi
if [ "$notarize" = 1 ]; then
  notarize_file "$dmg"
  staple "$dmg"
fi

# --- archives -------------------------------------------------------------------------------------
for stage in "$work"/archives/*/; do
  name="$(basename "$stage")"
  tar -C "$work/archives" -czf "$out/$name.tar.gz" "$name"
done

echo "bundle contents:"
find "$app" -type f | sort
lipo -info "$macos/scaleup"
ls -la "$out"
