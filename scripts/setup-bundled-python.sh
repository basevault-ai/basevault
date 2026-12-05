#!/usr/bin/env bash
# Materialize a self-contained Python interpreter for the BaseVault .app
# bundle, with pipeline deps pre-installed.
#
# Output: src-tauri/binaries/python/  (gitignored, ~120MB on disk)
# Idempotent: skips re-download + reinstall if the existing tree was built
# from the same requirements.txt + same Python URL.
#
# Run when:
#   - First time setup on a new machine
#   - python/engine/requirements.txt changes
#   - PBS_URL below changes (Python version bump)

set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PY_DIR="$APP_DIR/src-tauri/binaries/python"
REQS="$APP_DIR/python/engine/requirements.txt"
STAMP="$PY_DIR/.basevault-stamp"
TAURI_CONF="$APP_DIR/src-tauri/tauri.conf.json"

# Single source of truth for the min-supported macOS: tauri.conf.json's
# bundle.macOS.minimumSystemVersion (which also drives LSMinimumSystemVersion
# and the Rust build's deployment target). MLX ships a separate wheel per
# macOS target, so the bundled MLX binaries are pinned to this floor — see
# the install step below.
MIN_MACOS="$(python3 -c "import json; print(json.load(open('$TAURI_CONF'))['bundle']['macOS']['minimumSystemVersion'])")"
MACOS_WHEEL_TAG="macosx_${MIN_MACOS//./_}_arm64"

# Pinned: cpython 3.14.4 for aarch64-apple-darwin, stripped variant (~22MB compressed).
# https://github.com/astral-sh/python-build-standalone/releases/tag/20260414
#
# PBS_URL and PBS_SHA256 move together on every version bump: PBS_SHA256 is the
# sha256 of the exact tarball PBS_URL points at, taken from that release's
# canonical SHA256SUMS asset and verified after download / before extraction
# (see below). On a version bump, update BOTH — a stale hash fails the build
# loudly rather than silently trusting a different tarball. Do NOT fetch the
# hash at build time: pulling the expected digest over the same channel as the
# artifact it guards defeats the check.
PBS_URL="https://github.com/astral-sh/python-build-standalone/releases/download/20260414/cpython-3.14.4%2B20260414-aarch64-apple-darwin-install_only_stripped.tar.gz"
PBS_SHA256="6f304f4ec30854611f23316578302235fb517cd970519ecdd11a8c4db87fd843"

# OpenSSL for the bundle, built here from source for the minimum macOS. A
# few compiled deps load libcrypto / libssl from a Homebrew path (see
# relocate-bundled-libs.py); Homebrew's own build targets the build machine's
# macOS, which can be newer than the minimum, so its copy is not bundled.
# OPENSSL_URL and OPENSSL_SHA256 move together, like the Python pin above.
# Keep it on the newest patch release of its series: this copy does not get
# security updates from anywhere else.
OPENSSL_URL="https://github.com/openssl/openssl/releases/download/openssl-3.6.5/openssl-3.6.5.tar.gz"
OPENSSL_SHA256="a2157c2830efdec3788939b00c9b0638306d3f0bbb76dc4832ee503bb397df98"

# Compute target stamp from inputs — if the existing stamp matches, skip.
# Includes PBS_SHA256 so bumping the pinned hash (which always accompanies a
# PBS_URL change, but also guards against an in-place edit) forces a clean
# wipe + rebuild rather than reusing a tree built from a different tarball.
WANT_STAMP="$(printf '%s\n' "$PBS_URL" | shasum -a 256 | cut -d' ' -f1)-$(shasum -a 256 "$REQS" | cut -d' ' -f1)-${PBS_SHA256}-${OPENSSL_SHA256}-${MIN_MACOS}"

if [[ -f "$STAMP" ]] && [[ "$(cat "$STAMP")" == "$WANT_STAMP" ]]; then
    echo "Bundled Python already up to date (stamp matches): $PY_DIR"
    exit 0
fi

echo "Materializing bundled Python at $PY_DIR"
echo "  url: $PBS_URL"
echo "  reqs: $REQS"

# Wipe + recreate
rm -rf "$PY_DIR"
mkdir -p "$PY_DIR"

# Download + extract
TMP_TAR="$(mktemp -t basevault-pbs.XXXXXX.tar.gz)"
trap 'rm -f "$TMP_TAR"' EXIT

echo "Downloading $(basename "$PBS_URL")..."
curl -fL --progress-bar -o "$TMP_TAR" "$PBS_URL"

# Verify the interpreter tarball BEFORE extraction. The pip wheels installed on
# top are hash-pinned (--require-hashes against requirements.txt), but the
# interpreter underneath them is the weakest link — a MITM, compromised CDN, or
# tampered release asset would otherwise be baked into the bundle unchecked.
# Fail-closed, same posture as the attestation gate: an empty pin or a mismatch
# deletes the download and aborts the build rather than trusting it.
if [[ -z "$PBS_SHA256" ]]; then
    echo "ERROR: PBS_SHA256 is empty — refusing to extract an unverified interpreter tarball." >&2
    echo "  Pin it to the sha256 of $(basename "$PBS_URL") from the release's SHA256SUMS." >&2
    rm -f "$TMP_TAR"
    exit 1
fi
echo "Verifying tarball sha256..."
GOT_SHA256="$(shasum -a 256 "$TMP_TAR" | cut -d' ' -f1)"
if [[ "$GOT_SHA256" != "$PBS_SHA256" ]]; then
    echo "ERROR: PBS tarball sha256 mismatch — aborting (possible tampered/corrupt download)." >&2
    echo "  expected: $PBS_SHA256" >&2
    echo "  got:      $GOT_SHA256" >&2
    echo "  url:      $PBS_URL" >&2
    rm -f "$TMP_TAR"
    exit 1
fi
echo "  ok: sha256 $GOT_SHA256"

echo "Extracting..."
# PBS tarballs have a top-level `python/` dir — strip it so we get $PY_DIR/bin/, etc.
tar -xzf "$TMP_TAR" -C "$PY_DIR" --strip-components=1

if [[ ! -x "$PY_DIR/bin/python3" ]]; then
    echo "ERROR: extracted tarball does not contain bin/python3" >&2
    exit 1
fi

# Install pipeline deps into the bundled Python. mlx-vlm and its
# transitive closure (mlx, transformers, tokenizers, safetensors,
# huggingface_hub, …) are pinned with wheel hashes in requirements.txt
# alongside everything else, so the whole runtime is one coherent
# --require-hashes install. MLX is the primary local-inference path;
# huggingface_hub is also imported directly by download_model.py and is
# in the pinned set, so the in-app downloader's dependency is explicit.
#
# We deliberately do NOT `pip install --upgrade pip wheel` first: that pulls
# pip + wheel from PyPI UNPINNED, and pip is the very tool that enforces
# --require-hashes on every line below — a tampered pip fetched here would
# subvert the whole guarantee. The PBS interpreter ships a current pip + wheel
# (verified above by tarball hash), so the upgrade is both redundant and the
# last unpinned download in the build path. Rely on the bundled pip.
#
# Packages with no prebuilt wheel compile on this machine (llama-cpp-python
# today). MACOSX_DEPLOYMENT_TARGET makes that build target the minimum macOS
# instead of this machine's. LLAMA_OPENSSL=OFF drops llama.cpp's HTTPS client,
# which the app never uses (it loads a local model file), so the build does
# not link the build machine's OpenSSL. --no-cache-dir keeps pip from reusing
# a wheel it built earlier for a different target.
echo "Installing pipeline requirements..."
MACOSX_DEPLOYMENT_TARGET="$MIN_MACOS" \
CMAKE_ARGS="${CMAKE_ARGS:+$CMAKE_ARGS }-DLLAMA_OPENSSL=OFF" \
    "$PY_DIR/bin/python3" -m pip install --no-cache-dir -r "$REQS"

# MLX publishes one wheel per macOS deployment target (e.g. 14.0 / 15.0 /
# 26.0); pip picks the one matching the build host, so a bundle built on a
# newer macOS embeds a libmlx.dylib referencing libc++ symbols absent on
# older OSes and dies at `import mlx.core`. Reinstall the MLX binaries pinned
# to the min-supported target so the bundle imports on every macOS we support.
# Other compiled deps top out at or below this floor, so only MLX needs the
# override. Hashes stay sourced from requirements.txt (the same pinned set the
# main install used) so the whole runtime remains hash-verified.
echo "Pinning MLX binaries to macOS $MIN_MACOS ($MACOS_WHEEL_TAG)..."
SITE_PACKAGES="$("$PY_DIR/bin/python3" -c 'import site; print(site.getsitepackages()[0])')"
MLX_REQS="$(mktemp -t basevault-mlx-reqs.XXXXXX)"
trap 'rm -f "$TMP_TAR" "$MLX_REQS"' EXIT
awk '
    /^mlx==/ {grab=1}
    /^mlx-metal==/ {grab=1}
    /^[A-Za-z0-9._-]+==/ && !/^mlx==/ && !/^mlx-metal==/ {grab=0}
    grab {print}
' "$REQS" > "$MLX_REQS"
"$PY_DIR/bin/python3" -m pip install \
    --platform "$MACOS_WHEEL_TAG" --only-binary=:all: \
    --target "$SITE_PACKAGES" --upgrade --force-reinstall --no-deps \
    --require-hashes -r "$MLX_REQS"

# Relocate any Homebrew-linked dylibs (e.g. rfc3161_client/_rust.abi3.so
# linking to /opt/homebrew/opt/openssl@3/lib/libssl.3.dylib) into the
# sidecar so the bundle is fully self-contained. Required for hardened
# runtime under notarization — see scripts/relocate-bundled-libs.py.
#
# The OpenSSL copies come from the source build below, not from Homebrew.
# The tarball is verified before use, same posture as the interpreter. The
# prefix is Homebrew's path only so the built libraries name each other the
# way the dependents already do; nothing is installed there.
echo "Building OpenSSL for macOS $MIN_MACOS..."
OPENSSL_BUILD="$(mktemp -d -t basevault-openssl.XXXXXX)"
trap 'rm -rf "$TMP_TAR" "$MLX_REQS" "$OPENSSL_BUILD"' EXIT
curl -fL --progress-bar -o "$OPENSSL_BUILD/openssl.tar.gz" "$OPENSSL_URL"
GOT_SHA256="$(shasum -a 256 "$OPENSSL_BUILD/openssl.tar.gz" | cut -d' ' -f1)"
if [[ "$GOT_SHA256" != "$OPENSSL_SHA256" ]]; then
    echo "ERROR: OpenSSL tarball sha256 mismatch — aborting." >&2
    echo "  expected: $OPENSSL_SHA256" >&2
    echo "  got:      $GOT_SHA256" >&2
    echo "  url:      $OPENSSL_URL" >&2
    exit 1
fi
mkdir "$OPENSSL_BUILD/src"
tar -xzf "$OPENSSL_BUILD/openssl.tar.gz" -C "$OPENSSL_BUILD/src" --strip-components=1
(
    cd "$OPENSSL_BUILD/src"
    ./Configure darwin64-arm64-cc shared no-tests no-apps no-docs \
        "-mmacosx-version-min=$MIN_MACOS" \
        --prefix=/opt/homebrew/opt/openssl@3 > "$OPENSSL_BUILD/configure.log" 2>&1
    make -j"$(sysctl -n hw.ncpu)" build_libs > "$OPENSSL_BUILD/make.log" 2>&1
) || {
    echo "ERROR: OpenSSL build failed; last lines of its log:" >&2
    tail -20 "$OPENSSL_BUILD/make.log" "$OPENSSL_BUILD/configure.log" >&2 || true
    exit 1
}

echo "Relocating Homebrew-linked libraries into sidecar..."
BUNDLED_LIB_OVERRIDE_DIR="$OPENSSL_BUILD/src" \
    python3 "$APP_DIR/scripts/relocate-bundled-libs.py" "$PY_DIR"

# install_name_tool invalidates the code signature on every file it
# modifies. Re-apply an ad-hoc signature so the libraries can load
# again. In CI, the recursive-sign workflow step replaces these
# ad-hoc signatures with Developer ID + hardened runtime before
# notarization. For local dev builds, ad-hoc is sufficient.
echo "Re-applying ad-hoc signatures to modified libraries..."
find "$PY_DIR" -type f \( -name "*.dylib" -o -name "*.so" \) -print0 | \
    xargs -0 codesign --force -s - 2>&1 | grep -v "replacing existing signature" || true

# Sanity check: the deps that runner.py preflights for, plus the package
# whose Rust extension links to relocated openssl.
echo "Verifying critical imports..."
"$PY_DIR/bin/python3" -c "import dotenv, ollama, openai; print('  ok: dotenv, ollama, openai')"
"$PY_DIR/bin/python3" -c "import rfc3161_client; print('  ok: rfc3161_client (relocated openssl)')"
"$PY_DIR/bin/python3" -c "import mlx, mlx_vlm, huggingface_hub; print('  ok: mlx, mlx_vlm, huggingface_hub')"

# Guard: every binary in the sidecar must load on the minimum macOS. This
# covers the MLX pin, the source builds and the vendored libraries above; a
# binary built for a newer macOS fails the build here, not on a user's Mac.
python3 "$APP_DIR/scripts/check_bundle_min_macos.py" "$PY_DIR"

# Write stamp last — only after everything succeeded.
echo "$WANT_STAMP" > "$STAMP"

echo
echo "Done. Bundled Python ready at $PY_DIR"
echo "Size: $(du -sh "$PY_DIR" | cut -f1)"
