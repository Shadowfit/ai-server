"""앱이 직접 부르는 AI API 의 계약 — 저장소 루트 `api/ai-openapi.json` 이 지금 코드와 같은지 본다.

앱 타입(`frontend/types/ai.gen.ts`)은 이 파일에서 만든다. 백엔드의 `OpenApiContractTest`(api/openapi.json)와 같은 방식이다.
이 검사가 없을 때는 앱이 `models/pose.py` 를 손으로 따라 적어서, 한쪽만 바뀌어도 아무 시험도 실패하지 않았다.

모델을 바꿔 이 시험이 실패하면 파일을 다시 만들어 같은 PR 에 넣는다:

    cd ai-server && OPENAPI_UPDATE=1 python -m pytest tests/test_openapi_contract.py
    cd tools/api-types && npm ci && npm run gen

스펙 모양은 FastAPI·Pydantic 버전에 따라 달라진다 — requirements-dev.txt 로 깐 환경에서 만든다.
"""

import json
import os
from pathlib import Path

from fastapi import FastAPI

from app.api.router import api_router

COMMITTED = Path(__file__).resolve().parents[2] / "api" / "ai-openapi.json"

# 앱이 부르는 경로만 싣는다. 나머지(/sync·/diag)는 서버끼리 쓰는 경로라 앱 계약이 아니다.
APP_PATHS = ("/api/v1/pose/frames",)

_REF = "#/components/schemas/"


def _refs(node) -> set[str]:
    if isinstance(node, dict):
        found = {node["$ref"].removeprefix(_REF)} if isinstance(node.get("$ref"), str) else set()
        return found.union(*(_refs(v) for v in node.values()))
    if isinstance(node, list):
        return set().union(*(_refs(v) for v in node))
    return set()


def _app_spec() -> dict:
    app = FastAPI(title="ShadowFit AI — 앱이 부르는 API", version="1.0.0")
    app.include_router(api_router)
    spec = app.openapi()
    paths = {p: spec["paths"][p] for p in APP_PATHS}

    # 위 경로가 (간접으로라도) 쓰는 스키마만 남긴다.
    schemas = spec["components"]["schemas"]
    keep: set[str] = set()
    todo = _refs(paths)
    while todo:
        name = todo.pop()
        if name not in keep:
            keep.add(name)
            todo |= _refs(schemas[name])

    spec["paths"] = paths
    spec["components"] = {"schemas": {n: schemas[n] for n in keep}}
    return spec


def test_committed_spec_matches_code():
    generated = json.dumps(_app_spec(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"

    if os.environ.get("OPENAPI_UPDATE") == "1":
        COMMITTED.write_text(generated, encoding="utf-8", newline="\n")
        return

    assert COMMITTED.exists(), "api/ai-openapi.json 이 없다 — OPENAPI_UPDATE=1 로 이 시험을 한 번 돌려 만든다"
    assert COMMITTED.read_text(encoding="utf-8") == generated, (
        "api/ai-openapi.json 이 코드와 다르다. ai-server 에서 OPENAPI_UPDATE=1 python -m pytest "
        "tests/test_openapi_contract.py 로 다시 만들고, tools/api-types 에서 npm run gen 을 돌려 같은 PR 에 넣는다"
    )
