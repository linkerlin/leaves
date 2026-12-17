#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

OUT_DIR="${1:-dist}"
if [[ "$OUT_DIR" != /* ]]; then
  OUT_DIR="$REPO_ROOT/$OUT_DIR"
fi
mkdir -p "$OUT_DIR"

COMMIT="${LEAVES_COMMIT:-$(git rev-parse --short HEAD 2>/dev/null || echo unknown)}"
DIRTY=""
if [[ -n "$(git status --porcelain 2>/dev/null || true)" ]]; then
  DIRTY="-dirty"
fi
if [[ -z "${LEAVES_VERSION:-}" ]]; then
  VERSION="$(git describe --tags --exact-match 2>/dev/null || true)"
  if [[ -z "$VERSION" ]]; then
    VERSION="dev-${COMMIT}"
  fi
  VERSION="${VERSION}${DIRTY}"
else
  VERSION="${LEAVES_VERSION}"
fi
if [[ -n "${LEAVES_BUILD_DATE:-}" ]]; then
  BUILD_DATE="${LEAVES_BUILD_DATE}"
elif [[ -n "${SOURCE_DATE_EPOCH:-}" ]]; then
  BUILD_DATE="$(date -u -d "@${SOURCE_DATE_EPOCH}" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || date -u -r "${SOURCE_DATE_EPOCH}" +%Y-%m-%dT%H:%M:%SZ)"
else
  GIT_TS="$(git show -s --format=%ct HEAD 2>/dev/null || true)"
  if [[ -n "$GIT_TS" ]]; then
    BUILD_DATE="$(date -u -d "@${GIT_TS}" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || date -u -r "${GIT_TS}" +%Y-%m-%dT%H:%M:%SZ)"
  else
    BUILD_DATE="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  fi
fi

EXE_EXT=""
case "$(go env GOOS)" in
  windows) EXE_EXT=".exe" ;;
esac

export CGO_ENABLED=0
BASE_LDFLAGS="-s -w -buildid="
CLI_LDFLAGS="${BASE_LDFLAGS} -X main.Version=${VERSION} -X main.Commit=${COMMIT} -X main.BuildDate=${BUILD_DATE}"

echo "==> Building leaves CLI (${VERSION} / ${COMMIT})..."
go build -trimpath -ldflags "${CLI_LDFLAGS}" -o "${OUT_DIR}/leaves${EXE_EXT}" ./cmd/leaves

echo "==> Building recsys-control CLI (${VERSION} / ${COMMIT})..."
go build -trimpath -ldflags "${CLI_LDFLAGS}" -o "${OUT_DIR}/recsys-control${EXE_EXT}" ./recsys/cmd/control

echo "==> Building leaves-serving (${VERSION} / ${COMMIT})..."
(
  cd "${REPO_ROOT}/examples/serving-template"
  go build -trimpath -ldflags "${CLI_LDFLAGS}" -o "${OUT_DIR}/leaves-serving${EXE_EXT}" .
)

echo "==> Building leaves.wasm (js/wasm)..."
GOOS=js GOARCH=wasm go build -trimpath -ldflags "${BASE_LDFLAGS}" -o "${OUT_DIR}/leaves.wasm" ./examples/wasm

WASM_SIZE="$(wc -c < "${OUT_DIR}/leaves.wasm" | tr -d '[:space:]')"
WASM_LIMIT=$((16 * 1024 * 1024))
if (( WASM_SIZE > WASM_LIMIT )); then
  echo "WASM size gate failed: ${WASM_SIZE} bytes > ${WASM_LIMIT} bytes (16 MiB)" >&2
  exit 1
fi

echo "==> Generating SHA256SUMS.txt..."
(
  cd "${OUT_DIR}"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "leaves${EXE_EXT}" "recsys-control${EXE_EXT}" "leaves-serving${EXE_EXT}" "leaves.wasm" > SHA256SUMS.txt
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "leaves${EXE_EXT}" "recsys-control${EXE_EXT}" "leaves-serving${EXE_EXT}" "leaves.wasm" > SHA256SUMS.txt
  else
    echo "Neither sha256sum nor shasum found" >&2
    exit 1
  fi
)

echo "Build completed successfully in ${OUT_DIR}"
cat "${OUT_DIR}/SHA256SUMS.txt"
