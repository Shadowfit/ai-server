#!/usr/bin/env bash
# requirements*.in → requirements*.txt (정확한 버전 + 해시). §1-27.
#
# 운영 이미지와 같은 python:3.12-slim(리눅스 x86_64) 안에서 푼다 — Windows·macOS 에서 풀면 플랫폼 전용 의존성
# (예: uvicorn[standard] 의 uvloop)이 빠지거나 다른 것이 들어가 운영과 다른 목록이 된다. Docker 가 필요하다.
#
#   bash ai-server/scripts/lock_requirements.sh            # 지금 고정된 버전은 그대로, .in 에 새로 넣은 것만 푼다
#   bash ai-server/scripts/lock_requirements.sh --upgrade  # 범위 안에서 전부 최신으로
set -euo pipefail
# Git Bash(Windows)의 `pwd -W` 는 C:/… 모양을 준다 — docker 는 /c/… 를 못 읽는다. 리눅스·macOS 에는 -W 가 없어 pwd 로 물러선다.
here="$(cd "$(dirname "$0")/.." && (pwd -W 2>/dev/null || pwd))"
PIP_TOOLS="pip-tools==7.7.0"
args=(--generate-hashes --allow-unsafe --strip-extras --no-emit-index-url --resolver=backtracking "$@")

# Git Bash(Windows)에서 경로가 바뀌지 않게
export MSYS_NO_PATHCONV=1
docker run --rm --platform linux/amd64 -v "$here:/w" -w /w python:3.12-slim sh -c "
  pip install -q '$PIP_TOOLS' &&
  pip-compile -q ${args[*]} -o requirements.txt requirements.in &&
  pip-compile -q ${args[*]} -o requirements-dev.txt requirements-dev.in
"
echo "만들었다: ai-server/requirements.txt · requirements-dev.txt"
