# Code signing and notarization

The release workflow signs the macOS files with a Developer ID certificate and notarizes them when the
Apple secrets are set; without them it falls back to an ad-hoc signature and says so. Windows and
Linux files are not signed, so Windows SmartScreen warns on first launch: those sections list what
signing would take.

## Windows (Authenticode)

1. Buy a code-signing certificate. An **EV** certificate removes the SmartScreen warning
   immediately; an OV certificate only builds reputation over time. EV keys live on a hardware
   token or in a cloud HSM (Azure Trusted Signing, DigiCert KeyLocker, SSL.com eSigner), so CI signs
   through the vendor's tool rather than with a `.pfx` file.
2. Sign `scaleup.exe` and `scaleup-app.exe` after `cargo build` and before `zip_windows.ps1` and
   `cargo wix`, then sign the `.msi` too:

   ```powershell
   signtool sign /fd SHA256 /td SHA256 /tr http://timestamp.digicert.com `
     /a /n "ScaleUP contributors" target\x86_64-pc-windows-msvc\release\scaleup.exe
   signtool verify /pa /v dist\scaleup-<version>-x86_64-pc-windows-msvc.msi
   ```

   With Azure Trusted Signing use the `azure/trusted-signing-action` instead of `signtool /a`.
3. Secrets needed: the vendor's credentials (`AZURE_TENANT_ID`, `AZURE_CLIENT_ID`,
   `AZURE_CLIENT_SECRET` and the signing account/profile names for Trusted Signing; or the token
   vendor's user, password and TOTP secret for eSigner/KeyLocker). Never store a `.pfx` in the repo.

## macOS (Developer ID + notarization): implemented

The `macOS bundle` job of `.github/workflows/release.yml` does the work with three scripts:
`packaging/macos_signing_setup.sh` (temporary keychain and API key), `packaging/bundle_macos.sh`
(bundle, sign, notarize, package) and `packaging/verify_macos.sh` (checks). The `build` job, which runs
third-party code, never sees an Apple secret.

### The six secrets

Repository secrets (Settings > Secrets and variables > Actions), with the same names as in the
owner's other project. One certificate and one API key serve every app of the same Apple team.

| Secret | Content |
|---|---|
| `APPLE_CERTIFICATE` | the **Developer ID Application** certificate with its private key, as a base64-encoded `.p12` |
| `APPLE_CERTIFICATE_PASSWORD` | the password chosen when exporting the `.p12` (must not be empty) |
| `APPLE_SIGNING_IDENTITY` | `Developer ID Application: <name> (<TEAMID>)`, or the SHA-1 of the certificate |
| `APPLE_API_KEY` | key id of the App Store Connect API key |
| `APPLE_API_ISSUER` | issuer id (a UUID) of the App Store Connect API keys |
| `APPLE_API_KEY_P8` | the text of `AuthKey_<key id>.p8`, including its BEGIN and END lines |

GitHub never shows a secret again: copying them from another repository means setting them again from
the original files.

**Certificate** (needs a paid Apple Developer Program membership; only the Account Holder can create
this type):

1. In Keychain Access: Certificate Assistant > Request a Certificate From a Certificate Authority,
   saved to disk.
2. On <https://developer.apple.com/account/resources/certificates>, create a *Developer ID
   Application* certificate (intermediate: G2 Sub-CA) from that request. Download it and open it, so
   that it joins its private key in the login keychain.
3. In Keychain Access > My Certificates, select the certificate (it must show its private key) and
   export it as `.p12` with a password.
4. `security find-identity -v -p codesigning` prints the identity for `APPLE_SIGNING_IDENTITY`.

**API key**: on <https://appstoreconnect.apple.com/access/integrations/api>, tab *Team Keys*, generate a
key with the *Developer* role. The page shows the key id and the issuer id. The `.p8` file can be
downloaded only once.

**Store them** (commands without a value ask for it, which keeps it out of the shell history):

```bash
base64 -i certificate.p12 | gh secret set APPLE_CERTIFICATE -R <owner>/<repo>
gh secret set APPLE_CERTIFICATE_PASSWORD -R <owner>/<repo>
gh secret set APPLE_SIGNING_IDENTITY -R <owner>/<repo>
gh secret set APPLE_API_KEY -R <owner>/<repo>
gh secret set APPLE_API_ISSUER -R <owner>/<repo>
gh secret set APPLE_API_KEY_P8 -R <owner>/<repo> < AuthKey_<key id>.p8
```

Never commit any of these files.

### Without the secrets

If `APPLE_CERTIFICATE` is empty (forks, or secrets not added yet) the job still succeeds, also for a
`v*` tag: the app is signed ad hoc, and the run shows a warning and a "NOT notarized" section in its
summary. Gatekeeper blocks such an app on first launch (System Settings > Privacy & Security > Open
Anyway, or `xattr -dr com.apple.quarantine ScaleUP.app`). **Check the summary of a dry run before
tagging.** If `APPLE_CERTIFICATE` is set and another secret is missing, the job fails.

### What the job does

1. Imports the `.p12` into a temporary keychain under `$RUNNER_TEMP` and writes the `.p8` next to it,
   readable by the runner user only. An `always()` step deletes both right after packaging.
2. Signs with `codesign --options runtime --timestamp`, inside out: every Mach-O in the bundle, then
   the bundle. `--deep` is used to verify, not to sign. The loose binaries of the `.tar.gz` are signed
   the same way.
3. Submits the app and the loose binaries in one zip with `xcrun notarytool submit --wait`, prints the
   notary log, stops unless the status is `Accepted`, and staples the app.
4. Builds the dmg from the stapled app, signs it, notarizes it and staples it.
5. Packs the `.tar.gz`. Archives and bare executables cannot carry a stapled ticket, so Gatekeeper
   looks up the ticket of the command-line binaries online.
6. Verifies: `codesign --verify --deep --strict`, Developer ID, timestamp and hardened runtime on
   every Mach-O, `stapler validate` and `spctl --assess` on the app, the dmg and the app inside the
   mounted dmg, and `scaleup --version`. `scaleup devices` also runs, but only as information: the
   GPU of the runner is virtual. An ad-hoc build is checked too: bundle signature, dmg content and
   `scaleup --version`.

### Entitlements: none

ONNX Runtime is linked statically, and its CoreML provider and wgpu's Metal backend use frameworks
signed by Apple. ScaleUP loads no plug-ins, does not generate machine code and is not sandboxed. A
`libonnxruntime*.dylib`, should a future `ort` produce one, is signed with the same identity and so
passes library validation. An exception (`com.apple.security.cs.disable-library-validation`, on the
executables only) becomes necessary only to load code signed by someone else, for example a
user-supplied ONNX Runtime through `load-dynamic`.

### Testing

Push a `release-dry-run/<name>` branch, or start the workflow by hand: it signs and notarizes like a
tag but publishes nothing. On a Mac (notarizing needs `jq`):

```bash
export SCALEUP_SIGN_IDENTITY="Developer ID Application: <name> (<TEAMID>)"
export APPLE_API_KEY=<key id> APPLE_API_ISSUER=<issuer id> APPLE_API_KEY_PATH=<path>/AuthKey_<key id>.p8
packaging/bundle_macos.sh <version> target/aarch64-apple-darwin/release
packaging/verify_macos.sh <version> developer-id
```

Without these variables the first script signs ad hoc (verify with `ad-hoc`); with the identity alone
it signs but does not notarize.

## Linux

Debian packages are not signed by the workflow. Options: sign the release assets with a GPG
detached signature (`gpg --armor --detach-sign`) and publish the public key, or host an apt
repository (reprepro, aptly) signed with a release key. Secrets: `GPG_PRIVATE_KEY`,
`GPG_PASSPHRASE`.

## Checklist when implementing Windows or Linux signing

- Sign before packaging, verify after, and fail the job if verification fails.
- Timestamp every signature so it outlives the certificate.
- Keep the unsigned path working for forks without secrets. An `if:` expression cannot read
  `secrets`: test the value in a step's shell and set a step output, as `macos_signing_setup.sh` does.
- Document in `CHANGELOG.md` the first release that ships signed binaries.
