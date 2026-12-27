#!/bin/bash
# entrypoint.sh 의 워커 감시를 docker 없이 시험한다:  bash ai-server/tests/entrypoint_supervise_test.sh
#
# PATH 앞에 가짜 `uvicorn` 을 둔다. 가짜는 자기 --port 로 PID 파일을 쓰고 신호를 기다린다.
#   1) 워커 하나를 SIGKILL → 그 워커만 새 PID 로 다시 뜨고, 나머지 워커 PID 는 그대로인가
#   2) 같은 워커가 계속 죽으면(한도 초과) entrypoint 가 exit 1 로 끝나고 나머지 워커도 내리는가
#   3) entrypoint 에 SIGTERM → 워커 전부 SIGTERM 받고 entrypoint 가 exit 0, 다시 띄우지 않는가
#   4) 워커 여럿을 동시에 SIGKILL → 모두 다시 뜨는가 (#1237)
#   5) 다시 띄우려고 기다리는 사이에 다른 워커가 죽어도 다시 뜨는가 (#1237)
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENTRY="$ROOT/entrypoint.sh"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

mkdir -p "$WORK/bin"
cat > "$WORK/bin/uvicorn" <<'EOF'
#!/bin/bash
# 가짜 uvicorn: --port 값을 찾아 PID 를 남기고, die_<port> 파일이 있으면 바로 죽는다.
port=""
while [ $# -gt 0 ]; do
  if [ "$1" = "--port" ]; then port=$2; fi
  shift
done
echo $$ > "$FAKE_STATE/pid_$port"
echo "${AI_WORKER_INDEX:-없음}" > "$FAKE_STATE/index_$port"
echo "start $port $$" >> "$FAKE_STATE/events"
if [ -e "$FAKE_STATE/die_$port" ]; then exit 3; fi
trap 'echo "term $port $$" >> "$FAKE_STATE/events"; exit 0' TERM
sleep 1000 &
wait $!
EOF
chmod +x "$WORK/bin/uvicorn"

passed=0; failed=0
ok()   { passed=$((passed + 1)); echo "  ✓ $1"; }
fail() { failed=$((failed + 1)); echo "  ✗ $1"; }

# 조건이 참이 될 때까지 0.1초 간격으로 최대 $1초 기다린다.
wait_until() {
  local limit=$1; shift
  local n=0
  while ! eval "$@"; do
    sleep 0.1; n=$((n + 1))
    if (( n >= limit * 10 )); then return 1; fi
  done
}

# entrypoint 를 이 셸의 자식으로 띄우고 PID 를 전역 E 에 둔다.
# $(...) 로 감싸면 안 된다 — 서브셸의 자식이 되어 이 셸의 wait 가 기다릴 수 없고(곧바로 127),
# 백그라운드 프로세스가 표준출력을 물고 있어 명령 치환 자체가 끝나지 않는다.
# $1 = 상태 디렉터리, 나머지 = 추가 환경변수(KEY=VALUE).
run_entry() {
  local state=$1; shift
  env FAKE_STATE="$state" PATH="$WORK/bin:$PATH" AI_WORKER_COUNT=3 AI_WORKER_RESTART_DELAY_SECONDS=0 "$@" \
    bash "$ENTRY" >>"$state/entry.log" 2>&1 &
  E=$!
}

alive() { kill -0 "$1" 2>/dev/null; }
all_up() { [ -s "$1/pid_8000" ] && [ -s "$1/pid_8001" ] && [ -s "$1/pid_8002" ]; }

echo "1) 워커 하나만 다시 띄운다"
S="$WORK/s1"; mkdir -p "$S"
run_entry "$S"
if wait_until 5 all_up "$S"; then
  p0=$(cat "$S/pid_8000"); p1=$(cat "$S/pid_8001"); p2=$(cat "$S/pid_8002")
  kill -KILL "$p1"
  if wait_until 5 '[ "$(cat "$S/pid_8001")" != "$p1" ]'; then ok "죽인 워커(8001)가 새 PID 로 다시 떴다"; else fail "8001 이 다시 뜨지 않았다"; fi
  if [ "$(cat "$S/pid_8000")" = "$p0" ] && [ "$(cat "$S/pid_8002")" = "$p2" ] && alive "$p0" && alive "$p2"; then
    ok "나머지 워커(8000·8002)는 같은 PID 로 살아 있다"
  else
    fail "나머지 워커가 바뀌었거나 죽었다"
  fi
  # 다시 뜬 워커가 제 번호를 받아야 앞 프로세스가 남긴 결과 폴더를 찾는다(app/grpc/result_spool.py)
  if [ "$(cat "$S"/index_800[012] | tr '\n' ' ')" = "0 1 2 " ]; then ok "워커마다 제 번호를 받았다"; else fail "워커 번호가 다르다"; fi
  if alive "$E"; then ok "entrypoint 는 계속 돈다"; else fail "entrypoint 가 끝났다"; fi
else
  fail "워커 3개가 뜨지 않았다"
fi
kill -TERM "$E" 2>/dev/null; wait "$E" 2>/dev/null

echo "2) 같은 워커가 계속 죽으면 컨테이너를 내린다"
S="$WORK/s2"; mkdir -p "$S"
touch "$S/die_8002"
run_entry "$S" AI_WORKER_RESTART_LIMIT=3 AI_WORKER_RESTART_WINDOW_SECONDS=60
wait "$E"; code=$?
if [ "$code" = 1 ]; then ok "exit 1 로 끝났다"; else fail "exit 코드가 1 이 아니다: $code"; fi
starts=$(grep -c "^start 8002 " "$S/events")
if [ "$starts" = 4 ]; then ok "8002 는 처음 1번 + 다시 띄우기 3번(한도) = 4번 떴다"; else fail "8002 기동 횟수가 4 가 아니다: $starts"; fi
if grep -q "^term 8000 " "$S/events" && grep -q "^term 8001 " "$S/events"; then ok "나머지 워커에 SIGTERM 을 넘겼다"; else fail "나머지 워커가 SIGTERM 을 못 받았다"; fi

echo "3) SIGTERM 을 받으면 워커 전부 내리고 다시 띄우지 않는다"
S="$WORK/s3"; mkdir -p "$S"
run_entry "$S"
wait_until 5 all_up "$S"
sleep 0.5 # 가짜 uvicorn 이 TERM trap 을 걸 때까지
kill -TERM "$E"
wait "$E"; code=$?
if [ "$code" = 0 ]; then ok "exit 0 으로 끝났다"; else fail "exit 코드가 0 이 아니다: $code"; fi
terms=$(grep -c "^term " "$S/events")
if [ "$terms" = 3 ]; then ok "워커 3개 모두 SIGTERM 을 받았다"; else fail "SIGTERM 받은 워커 수: $terms"; fi
starts=$(grep -c "^start " "$S/events")
if [ "$starts" = 3 ]; then ok "종료 중에 다시 띄우지 않았다"; else fail "기동 횟수가 3 이 아니다: $starts"; fi

echo "4) 여러 워커가 한꺼번에 죽어도 모두 다시 띄운다 (#1237)"
S="$WORK/s4"; mkdir -p "$S"
run_entry "$S"
if wait_until 5 all_up "$S"; then
  p0=$(cat "$S/pid_8000"); p1=$(cat "$S/pid_8001"); p2=$(cat "$S/pid_8002")
  kill -KILL "$p0" "$p1" "$p2"
  if wait_until 8 '[ "$(cat "$S/pid_8000")" != "$p0" ] && [ "$(cat "$S/pid_8001")" != "$p1" ] && [ "$(cat "$S/pid_8002")" != "$p2" ]'; then
    ok "동시에 죽인 셋이 모두 새 PID 로 다시 떴다"
  else
    fail "동시에 죽인 셋 중 다시 뜨지 않은 워커가 있다"
  fi
else
  fail "워커 3개가 뜨지 않았다"
fi
kill -TERM "$E" 2>/dev/null; wait "$E" 2>/dev/null

echo "5) 다시 띄우려고 기다리는 사이에 다른 워커가 죽어도 놓치지 않는다 (#1237)"
S="$WORK/s5"; mkdir -p "$S"
run_entry "$S" AI_WORKER_RESTART_DELAY_SECONDS=2
if wait_until 5 all_up "$S"; then
  p0=$(cat "$S/pid_8000"); p1=$(cat "$S/pid_8001")
  kill -KILL "$p0"
  wait_until 5 'grep -q "종료 status" "$S/entry.log"' # 여기서부터 2초를 기다리는 중이다
  kill -KILL "$p1"
  if wait_until 10 '[ "$(cat "$S/pid_8000")" != "$p0" ] && [ "$(cat "$S/pid_8001")" != "$p1" ]'; then
    ok "기다리는 사이에 죽은 워커도 다시 떴다"
  else
    fail "기다리는 사이에 죽은 워커가 다시 뜨지 않았다"
  fi
else
  fail "워커 3개가 뜨지 않았다"
fi
kill -TERM "$E" 2>/dev/null; wait "$E" 2>/dev/null

echo
echo "$passed passed, $failed failed"
if (( failed > 0 )); then
  echo "--- entrypoint 로그"; cat "$WORK"/s*/entry.log
  exit 1
fi
