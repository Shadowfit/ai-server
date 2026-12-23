"""운영 로그를 한 줄 JSON 으로 (자동화 후보 §1-19).

필드 이름은 백엔드의 logstash 형식(backend/src/main/resources/logback-spring.xml)과 같다 —
CloudWatch 필터 `{ $.level = "ERROR" }` 하나로 두 서비스를 본다.
"""
import json
import logging
from datetime import datetime, timezone

_UVICORN_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {
            "@timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger_name": record.name,
            "thread_name": record.threadName,
            "cid": getattr(record, "cid", None),
            "message": record.getMessage(),
        }
        if record.exc_info:
            out["stack_trace"] = self.formatException(record.exc_info)
        return json.dumps(out, ensure_ascii=False)


def use_json_logs() -> None:
    """루트 핸들러를 JSON 으로 바꾸고, uvicorn 이 따로 단 글자 형식 핸들러를 떼어 루트로 모은다."""
    for handler in logging.getLogger().handlers:
        handler.setFormatter(JsonFormatter())
    for name in _UVICORN_LOGGERS:
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.propagate = True
