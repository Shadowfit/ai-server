"""운영 로그 JSON — 필드 이름이 백엔드·CloudWatch 필터와 맞는지, uvicorn 로그까지 JSON 인지."""
import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPT = """
import logging, logging.config
from uvicorn.config import LOGGING_CONFIG
logging.config.dictConfig(LOGGING_CONFIG)      # uvicorn 은 앱을 부르기 전에 자기 핸들러를 단다
import app.main
log = logging.getLogger("t")
log.warning("한글 %s", "값")
try:
    1 / 0
except ZeroDivisionError:
    log.exception("터짐")
logging.getLogger("uvicorn.access").info('%s - "%s %s HTTP/%s" %d', "1.2.3.4", "GET", "/health", "1.1", 200)
logging.getLogger("uvicorn.error").error("서버 오류")
"""


def _run(fmt):
    env = {**os.environ, "LOG_FORMAT": fmt, "PYTHONIOENCODING": "utf-8"}
    p = subprocess.run([sys.executable, "-c", SCRIPT], cwd=Path(__file__).parents[1], env=env,
                       capture_output=True, encoding="utf-8", timeout=120)
    assert p.returncode == 0, p.stderr
    return (p.stdout + p.stderr).splitlines()


def test_json_one_line_per_record_including_uvicorn():
    rows = [json.loads(line) for line in _run("json") if line.startswith("{")]
    by_message = {r["message"]: r for r in rows}

    assert by_message["한글 값"]["level"] == "WARNING"
    assert {"@timestamp", "logger_name", "cid"} <= by_message["한글 값"].keys()
    assert "ZeroDivisionError" in by_message["터짐"]["stack_trace"]
    assert by_message["터짐"]["level"] == "ERROR"
    assert by_message['1.2.3.4 - "GET /health HTTP/1.1" 200']["logger_name"] == "uvicorn.access"
    assert by_message["서버 오류"]["level"] == "ERROR"
    assert len(rows) == len(by_message), "같은 줄이 두 번 나갔다"


def test_text_stays_default():
    lines = _run("text")
    assert any("[WARNING]" in line and "한글 값" in line for line in lines)
    assert not any(line.startswith("{") for line in lines)
