"""구간마다 하나씩 일부러 잃게 하고, 관리자 조회가 그 구간을 맞히는지 본다 (#1454).

실제 백엔드·AI 서버·MySQL 이 떠 있어야 한다. AI 의 BACKEND_HTTP_URL 은 이 스크립트가 여는 프록시(--proxy-port)를 가리키고,
늦은 재시도는 꺼 둔다(POSE_RETRY_WINDOW_SEC=0). 켜 두면 끊긴 회차를 10분 동안 다시 보내 결과가 늦게 나온다.

  세션 1 정상 · 2 정상(끝낼 때 보내던 묶음이 있음) · 3 휴대폰→AI 에서 묶음을 버림 · 4 AI→백엔드 연결을 끊음(2회)
  · 5 DB 가 저장을 거절(3회)

시험용 계정과 트리거를 만든다. 운영 DB 에는 쓰지 않는다 — --mysql-container 는 시험용 컨테이너 이름이다.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

import exercise_pb2

# AI 가 부르는 백엔드 경로. 이 밖의 것은 넘기지 않는다.
PATHS = ("/internal/ai/pose-batch", "/internal/ai/complete", "/internal/ai/rejected-attempt", "/internal/ai/feedback-batch")
DROP: dict[int, int] = {}  # 세션 → 백엔드로 보내지 않을 회차


def open_proxy(port: int, backend: str) -> None:
    client = httpx.Client(base_url=backend, trust_env=False, timeout=30)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            path = next((p for p in PATHS if p == self.path), None)
            if path is None:
                self.send_error(404)
                return
            if path == PATHS[0]:
                batch = exercise_pb2.PoseDataBatchRequest.FromString(body)
                if DROP.get(batch.session_id) == batch.pose_data[0].rep_number:
                    self.close_connection = True
                    self.connection.close()  # 답 없이 끊는다
                    return
            headers = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length", "connection")}
            res = client.post(path, content=body, headers=headers)
            self.send_response(res.status_code)
            for key in ("X-Rpc-Status", "Content-Type"):
                if key in res.headers:
                    self.send_header(key, res.headers[key])
            self.send_header("Content-Length", str(len(res.content)))
            self.end_headers()
            self.wfile.write(res.content)

        def log_message(self, *args) -> None:
            pass

    threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever, daemon=True).start()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--spring", default="http://127.0.0.1:18080")
    p.add_argument("--ai", default="http://127.0.0.1:18000")
    p.add_argument("--proxy-port", type=int, default=18081)
    p.add_argument("--mysql-container", required=True)
    p.add_argument("--landmarks", default="../frontend/lib/motion/fixtures/squat_normal_01.json")
    p.add_argument("--repeat", type=int, default=3)
    args = p.parse_args()
    open_proxy(args.proxy_port, args.spring)
    http = httpx.Client(timeout=30, trust_env=False)

    def sql(statement: str) -> str:
        return subprocess.run(["docker", "exec", args.mysql_container, "mysql", "-uroot", "-proot", "-N", "shadowfit", "-e", statement],
                              capture_output=True, text=True, check=True).stdout

    def login(name: str) -> dict[str, str]:
        account = {"email": f"{name}@test.invalid", "password": "E1passw0rd!"}
        http.post(f"{args.spring}/member/signup", json={**account, "username": name, "sex": "NONE"}).raise_for_status()
        if name.startswith("admin"):
            sql(f"UPDATE users SET role='ADMIN' WHERE email='{account['email']}'")
        return {"Authorization": "Bearer " + http.post(f"{args.spring}/member/login", json=account).json()["accessToken"]}

    rec = json.load(open(args.landmarks, encoding="utf-8"))
    one = [{"t_ms": round(f["t"] * 1000), "lm": f["lm"]} for f in rec["frames"]]
    span = one[-1]["t_ms"] + 400
    frames = [{**f, "t_ms": f["t_ms"] + n * span} for n in range(args.repeat) for f in one]
    batches = [frames[i:i + 5] for i in range(0, len(frames), 5)]

    def workout(name: str, lose_batches: range = range(0), drop_rep: int | None = None, fail_rep: int | None = None,
                late_tail: bool = False) -> tuple[int, int]:
        auth = login(name)
        s = http.post(f"{args.spring}/exercises/sessions", json={"exerciseId": 1}, headers=auth).json()
        sid = s["sessionId"]
        if drop_rep:
            DROP[sid] = drop_rep
        if fail_rep:
            # 그 회차의 저장만 «NULL 은 안 된다» 로 거절된다
            sql(f"CREATE TRIGGER lose_{sid} BEFORE INSERT ON pose_data FOR EACH ROW SET NEW.session_id = "
                f"IF(NEW.session_id = {sid} AND NEW.rep_number = {fail_rep}, NULL, NEW.session_id)")
        made = reps = 0
        for i, batch in enumerate(batches):
            made += len(batch)
            if i in lose_batches or (late_tail and i == len(batches) - 1):
                continue
            while True:
                r = http.post(f"{args.ai}/api/v1/pose/frames", json={
                    "session_id": sid, "session_nonce": s["sessionNonce"], "pose_model": "blazepose_full",
                    "image_aspect_ratio": rec["aspect"], "frames": batch}).json()
                if r["success"]:
                    break
                time.sleep(0.3)  # AI 배정 전
            reps = r["rep_count"]
            time.sleep(0.18)  # 초당 수락 상한(2초에 60장) 아래로
        counts = {"framesMade": made, "framesDiscarded": 0, "framesUncertain": len(batches[-1]) if late_tail else 0}
        http.patch(f"{args.spring}/sessions/{sid}/end", json=counts, headers=auth).raise_for_status()
        return sid, reps

    third = len(batches) // 3
    plans = {
        "ok": {}, "tail": {"late_tail": True}, "phone": {"lose_batches": range(third, 2 * third)},
        "network": {"drop_rep": 2}, "database": {"fail_rep": 3},
    }
    results: dict[str, tuple[int, int]] = {}
    threads = [threading.Thread(target=lambda n=n, k=k: results.__setitem__(n, workout(n + str(int(time.time())), **k)))
               for n, k in plans.items()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    admin = login("admin" + str(int(time.time())))
    ids = [sid for sid, _ in results.values()]
    for _ in range(60):
        done = int(sql(f"SELECT COUNT(*) FROM session_delivery WHERE compared_at IS NOT NULL AND session_id IN ({','.join(map(str, ids))})"))
        if done == len(ids):
            break
        time.sleep(1)
    summary = http.get(f"{args.spring}/admin/sessions/delivery?days=1", headers=admin).json()
    lost = {r["sessionId"]: r for r in summary["recent"]}
    print({k: v for k, v in summary.items() if k != "recent"})
    for name, (sid, reps) in results.items():
        r = lost.get(sid)
        print(f"{name:9} 세션 {sid} · AI 가 센 {reps}회 →", "빠진 것 없음" if r is None else
              f"잃은 프레임 {r['framesLost']}, 빠진 회차 {[(x['repNumber'], x['stage']) for x in r['lostReps']]}")

    def stages(name: str) -> list:
        return [(x["repNumber"], x["stage"]) for x in lost.get(results[name][0], {"lostReps": []})["lostReps"]]

    dropped = sum(len(batches[i]) for i in plans["phone"]["lose_batches"])
    ok = (results["ok"][0] not in lost and results["tail"][0] not in lost
          and lost.get(results["phone"][0], {}).get("framesLost") == dropped and stages("phone") == []
          and stages("network") == [(2, "AI_TO_BACKEND")] and lost[results["network"][0]]["framesLost"] == 0
          and stages("database") == [(3, "BACKEND_TO_DB")] and lost[results["database"][0]]["framesLost"] == 0)
    print("통과" if ok else "실패")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
