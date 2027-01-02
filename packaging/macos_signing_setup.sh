#!/usr/bin/env bash
# Prepares and removes the Apple signing material of the release workflow (see packaging/SIGNING.md).
#   setup     imports the Developer ID certificate into a temporary keychain and writes the App Store
#             Connect API key, both under $RUNNER_TEMP/apple. Writes `signed=true|false` to
#             $GITHUB_OUTPUT; without a certificate it only warns, and the build is signed ad hoc.
#   cleanup   deletes the keychain and the key; safe to run when setup failed or did nothing.
# Input (environment, same names as the repository secrets): APPLE_CERTIFICATE,
# APPLE_CERTIFICATE_PASSWORD, APPLE_SIGNING_IDENTITY, APPLE_API_KEY, APPLE_API_ISSUER,
# APPLE_API_KEY_P8. No value is ever printed: never add `set -x` here.
# Usage: packaging/macos_signing_setup.sh setup|cleanup
set -euo pipefail
dir="${RUNNER_TEMP:?RUNNER_TEMP is not set}/apple"
keychain="$dir/signing.keychain-db"

fail() {
  echo "::error::$1"
  exit 1
}

setup() {
  local name keychain_password identities line
  local -a search=()

  if [ -z "${APPLE_CERTIFICATE:-}" ]; then
    echo "::warning title=macOS build NOT notarized::APPLE_CERTIFICATE is not set: the macOS files are signed ad hoc and are NOT notarized. Gatekeeper blocks them on first launch."
    {
      echo "### macOS: NOT notarized"
      echo
      echo "The \`APPLE_CERTIFICATE\` secret is not set, so the app, the dmg and the archive of this build are"
      echo "**NOT notarized** (ad-hoc signature only). Do not publish them as a signed release; see \`packaging/SIGNING.md\`."
    } >> "$GITHUB_STEP_SUMMARY"
    echo "signed=false" >> "$GITHUB_OUTPUT"
    return 0
  fi
  for name in APPLE_CERTIFICATE_PASSWORD APPLE_SIGNING_IDENTITY APPLE_API_KEY APPLE_API_ISSUER APPLE_API_KEY_P8; do
    [ -n "${!name:-}" ] || fail "APPLE_CERTIFICATE is set, so every Apple secret is required: $name is empty"
  done

  # Files are created readable by this user only.
  umask 077
  rm -rf "$dir"
  mkdir -p "$dir"
  trap 'rm -f "$dir/certificate.p12"' EXIT
  # A secret stored from a file with CRLF line endings would leave them in the key.
  printf '%s\n' "$APPLE_API_KEY_P8" | tr -d '\r' > "$dir/AuthKey.p8"
  printf '%s' "$APPLE_CERTIFICATE" | tr -d '[:space:]' | base64 --decode > "$dir/certificate.p12" \
    || fail "APPLE_CERTIFICATE is not valid base64"

  keychain_password="$(openssl rand -hex 24)"
  security create-keychain -p "$keychain_password" "$keychain"
  security set-keychain-settings -lut 21600 "$keychain"
  security unlock-keychain -p "$keychain_password" "$keychain"
  security import "$dir/certificate.p12" -f pkcs12 -k "$keychain" -P "$APPLE_CERTIFICATE_PASSWORD" -T /usr/bin/codesign > /dev/null
  rm -f "$dir/certificate.p12"
  # Lets codesign use the private key without a prompt.
  security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k "$keychain_password" "$keychain" > /dev/null

  # Add the keychain to the search list and keep the others, which hold the Apple intermediates.
  while IFS= read -r line; do
    line="${line#"${line%%[![:space:]]*}"}"
    line="${line#\"}"
    line="${line%\"}"
    if [ -n "$line" ]; then search+=("$line"); fi
  done < <(security list-keychains -d user)
  security list-keychains -d user -s "$keychain" ${search[@]+"${search[@]}"}

  # The identity must be valid, present and of the right kind: notarization refuses any other.
  identities="$(security find-identity -v -p codesigning "$keychain" | grep 'Developer ID Application' || true)"
  [[ "$identities" == *"$APPLE_SIGNING_IDENTITY"* ]] \
    || fail "APPLE_SIGNING_IDENTITY does not match a valid 'Developer ID Application' identity in APPLE_CERTIFICATE"
  echo "signed=true" >> "$GITHUB_OUTPUT"
  echo "Developer ID certificate imported into a temporary keychain"
}

cleanup() {
  if [ -e "$keychain" ]; then
    security delete-keychain "$keychain" || true
  fi
  rm -rf "$dir"
}

case "${1:-}" in
  setup) setup ;;
  cleanup) cleanup ;;
  *) echo "usage: $0 setup|cleanup" >&2; exit 2 ;;
esac
