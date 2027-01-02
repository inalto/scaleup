#!/usr/bin/env bash
# Checks what bundle_macos.sh produced, before it is uploaded. Needs no secret.
#   both modes      the bundle signature is intact, the dmg is readable and holds ScaleUP.app,
#                   `scaleup --version` starts
#   developer-id   Developer ID authority, secure timestamp and hardened runtime on every Mach-O,
#                   stapled tickets and Gatekeeper's verdict on the app, the dmg and the app inside it
# Usage: packaging/verify_macos.sh <version> ad-hoc|developer-id [out-dir]
set -euo pipefail
version="$1"
mode="$2"
out="${3:-dist}"
case "$mode" in
  ad-hoc | developer-id) ;;
  *) echo "unknown mode '$mode'" >&2; exit 2 ;;
esac
app="$out/ScaleUP.app"
dmg="$out/scaleup-$version-macos.dmg"
archive="$out/scaleup-$version-aarch64-apple-darwin.tar.gz"

work="$(mktemp -d)"
cli="$work/cli"
mnt="$work/dmg"
mounted=0
finish() {
  if [ "$mounted" = 1 ]; then hdiutil detach "$mnt" -force || true; fi
  rm -rf "$work"
}
trap finish EXIT
mkdir -p "$cli" "$mnt"
tar -xzf "$archive" -C "$cli" --strip-components 1

fail() {
  echo "::error::$1"
  exit 1
}

# check_code <file>: the properties notarization asks for, read back from the signature.
check_code() {
  local info
  codesign --verify --strict --verbose=2 "$1"
  info="$(codesign --display --verbose=4 "$1" 2>&1)"
  grep -q '^Authority=Developer ID Application' <<< "$info" || fail "$1 is not signed with a Developer ID"
  grep -q '^Timestamp=' <<< "$info" || fail "$1 has no secure timestamp"
  grep -Eq 'flags=0x[0-9a-f]+\([^)]*runtime' <<< "$info" || fail "$1 lacks the hardened runtime"
}

# check_all_code <dir>: check_code on every Mach-O below dir.
check_all_code() {
  local file count=0
  while IFS= read -r -d '' file; do
    if [[ "$(file -b "$file")" == *Mach-O* ]]; then
      check_code "$file"
      count=$((count + 1))
    fi
  done < <(find "$1" -type f -print0)
  [ "$count" -ge 2 ] || fail "expected at least two Mach-O files in $1, found $count"
}

# check_app <app>: signature, stapled ticket, Gatekeeper.
check_app() {
  codesign --verify --deep --strict --verbose=2 "$1"
  xcrun stapler validate "$1"
  spctl --assess --type execute --verbose=2 "$1"
}

codesign --verify --deep --strict --verbose=2 "$app"
hdiutil verify "$dmg"

# The signed code must still start. `devices` opens the GPU, which the runner's virtual one may not
# survive, so its result is information only.
"$app/Contents/MacOS/scaleup" --version
"$cli/scaleup" --version
"$app/Contents/MacOS/scaleup" devices || echo "::notice::scaleup devices exited with $? on this runner (advisory)"

# What the user gets: the app at the top of the mounted image.
hdiutil attach "$dmg" -nobrowse -readonly -mountpoint "$mnt"
mounted=1
[ -x "$mnt/ScaleUP.app/Contents/MacOS/scaleup-app" ] || fail "the dmg does not hold ScaleUP.app"
codesign --verify --deep --strict --verbose=2 "$mnt/ScaleUP.app"

if [ "$mode" = ad-hoc ]; then
  echo "Ad-hoc build: Developer ID and notarization checks skipped"
  exit 0
fi

check_all_code "$app"
check_all_code "$cli"
check_app "$app"

codesign --verify --strict --verbose=2 "$dmg"
xcrun stapler validate "$dmg"
spctl --assess --type open --context context:primary-signature --verbose=2 "$dmg"
check_app "$mnt/ScaleUP.app"

# Bare executables carry no stapled ticket, and spctl does not assess them: ask for the online ticket.
# The notary service already accepted them, so a slow lookup is only reported.
for file in "$cli/scaleup" "$cli/scaleup-app"; do
  codesign --verify --strict --check-notarization -R='notarized' --verbose=2 "$file" \
    || echo "::warning::no online notarization ticket found yet for $(basename "$file") of the tar.gz"
done

if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
  {
    echo "### macOS: signed and notarized"
    echo
    echo "Developer ID signature, hardened runtime, stapled app and dmg, accepted by Gatekeeper."
  } >> "$GITHUB_STEP_SUMMARY"
fi
echo "signatures and notarization verified"
