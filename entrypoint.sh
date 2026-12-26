#!/bin/bash
# 워커 N개를 SO_REUSEPORT 공유 포트가 아니라 각자 다른 포트로 띄우고, 죽은 워커만 다시 띄운다.
#
# ── 왜 포트를 나누나 ──
# 2026-08-26 실측: --workers 3 로 포트를 공유시키면 커널이 프레임 HTTP 요청을
# 세션과 무관하게 아무 워커에나 분산시켜, 세션 상태(get_registry)가 없는 워커로 가는
# 프레임이 NO_LEASE 로 거절됐다(6건 중 4건, 67%). Spring 이 세션 시작 시 워커 인덱스를
# 프론트에 알려주려면 워커가 애초에 "다른 주소"여야 한다 — 같은 주소를 공유하면 알려줄 게 없다.
#
# 워커 수는 AI_WORKER_COUNT 환경변수(docker-compose 의 shadowfit-ai 서비스) 하나로 정한다.
# Spring 쪽(ExerciseAnalysisService.java 의 aiChannelPoolSize)도 같은 compose 변수
# (${AI_WORKER_COUNT})를 읽으므로 여기서 값을 바꾸는 것만으로 둘이 같이 움직인다
# (docs/decisions/ai-channel-pool-hardening.md).
#
# 포트는 base(HTTP 8000·gRPC 8585) + 워커 인덱스로 산술 유도한다 — 목록을 손으로 안 늘린다.
#
# 🔴 nginx-ai(default.conf)는 이 변수를 못 읽는다(정적 설정 파일이라 반복문이 없음).
# 대신 base+인덱스 공식을 그대로 믿고 워커 0~9 자리를 미리 다 열어뒀다 — AI_WORKER_COUNT 가
# 10 을 넘지 않는 한 nginx 는 손댈 필요가 없다. 넘긴다면 nginx-ai/default.conf 의 map 블록에
# 그만큼 줄을 추가해야 한다(이 파일의 base 포트 공식과 반드시 맞춰서).
#
# ── 왜 죽은 워커만 다시 띄우나 (D5, docs/tasks/38-product-readiness-improvements.md) ──
# 예전에는 `wait -n; exit $?` 로 워커 하나만 죽어도 컨테이너 전체를 내렸다. 실측(2026-08-26,
# loadtest/measure_ai_worker_kill_recovery.sh, 7회): 다운타임 평균 25.3초(17.3~35.3초), 그동안
# **멀쩡한 다른 워커의 세션까지 전부** 끊겼다. 세션은 워커에 붙어 있고(session_id → 워커 인덱스)
# 워커끼리 상태를 나누지 않으므로, 죽은 워커의 세션만 잃는 것이 실제 피해의 하한이다.
# 그 세션은 Spring 이 워커별 서킷 OPEN 을 보고 같은 워커 자리로 재부착한다(W-09, #581).
#
# «일부만 살아 있는 상태를 정상으로 보이게 두지 않는다»(#430) 는 원칙은 이렇게 지킨다:
#   - 다시 띄우는 동안 그 워커의 /health 가 실패한다. compose healthcheck 는 워커 전부를 본다.
#   - 같은 워커가 AI_WORKER_RESTART_WINDOW_SECONDS(기본 60초) 안에 AI_WORKER_RESTART_LIMIT(기본 5)번
#     죽은 뒤 또 죽으면 «다시 띄워도 안 되는 장애»(설정 오류·의존성 깨짐 등)로 보고 예전처럼
#     컨테이너 전체를 내린다(exit 1). 그러면 docker 의 restart 정책과 RestartCount 에 그대로 드러난다.
#
# ── 종료 신호 ──
# 이 스크립트는 PID 1 이다. PID 1 은 기본 신호 처리가 없어 SIGTERM 을 받아도 그냥 있으므로
# (`docker stop` 이 10초 기다렸다 SIGKILL), 받은 신호를 워커 전부에 넘기고 그들이 끝나길 기다린다.
# 종료 중에는 다시 띄우지 않는다.
#
# 시험: ai-server/tests/entrypoint_supervise_test.sh (가짜 uvicorn 으로 docker 없이 돈다).
set -u

WORKER_COUNT="${AI_WORKER_COUNT:-3}"
HTTP_BASE_PORT=8000
GRPC_BASE_PORT=8585
RESTART_LIMIT="${AI_WORKER_RESTART_LIMIT:-5}"
RESTART_WINDOW_SECONDS="${AI_WORKER_RESTART_WINDOW_SECONDS:-60}"
# 바로 다시 띄우면 포트가 아직 안 풀렸거나 원인이 그대로라 같은 자리에서 즉시 또 죽는다.
RESTART_DELAY_SECONDS="${AI_WORKER_RESTART_DELAY_SECONDS:-1}"

declare -a WORKER_PID=()       # 워커 인덱스 → 현재 PID
declare -a RESTART_TIMES=()    # 워커 인덱스 → 창 안의 재기동 시각(epoch 초, 공백 구분)
STOPPING=0

log() { echo "[entrypoint] $*" >&2; }

start_worker() {
  local i=$1
  AI_GRPC_PORT="$((GRPC_BASE_PORT + i))" AI_WORKER_COUNT="$WORKER_COUNT" AI_WORKER_INDEX="$i" \
    uvicorn app.main:app --host 0.0.0.0 --port "$((HTTP_BASE_PORT + i))" &
  WORKER_PID[$i]=$!
  log "워커 $i 기동 pid=$! http=$((HTTP_BASE_PORT + i)) grpc=$((GRPC_BASE_PORT + i))"
}

stop_all() {
  local pid
  for pid in "${WORKER_PID[@]}"; do
    kill -TERM "$pid" 2>/dev/null || true
  done
  wait "${WORKER_PID[@]}"
}

on_signal() {
  STOPPING=1
  log "종료 신호 — 워커 ${#WORKER_PID[@]}개에 SIGTERM 을 넘기고 기다린다"
  stop_all
  exit 0
}
trap on_signal TERM INT

for i in $(seq 0 $((WORKER_COUNT - 1))); do
  start_worker "$i"
done

# 워커가 살아 있는지 1초마다 직접 확인한다 (#1237).
# 예전에는 `wait -n` 이 «누가 죽었다» 고 알려 주기를 기다렸는데, 둘이 거의 동시에 죽으면 하나만 알려 줬다. 나머지 하나는 컨테이너를
# 재시작할 때까지 다시 뜨지 않았다(2026-12-24 EC2, 동시에 죽인 17판 모두). 다시 띄우려고 기다리는 사이에 죽은 워커도 놓쳤다.
# 직접 확인하면 한 번 놓쳐도 다음 번에 잡힌다.
# ⚠️ Claude 선택(사용자 미확정): 간격 1초 — 다시 띄우기 전에 어차피 1초를 기다리므로, 알아채는 데 1초가 더 걸려도 차이가 작다.
while true; do
  # sleep 을 뒤에서 돌리고 wait 로 기다려야 종료 신호를 받는 즉시 on_signal 이 돈다.
  sleep 1 &
  wait $!
  # 신호로 깨어났으면 on_signal 이 이미 처리했다(exit). 여기 오는 것은 남은 경우뿐이다.
  [ "$STOPPING" = 1 ] && break

  dead=()
  for i in "${!WORKER_PID[@]}"; do
    pid=${WORKER_PID[$i]}
    kill -0 "$pid" 2>/dev/null && continue
    wait "$pid" 2>/dev/null
    status=$?
    now=$(date +%s)

    recent=()
    for t in ${RESTART_TIMES[$i]:-}; do
      if (( now - t < RESTART_WINDOW_SECONDS )); then recent+=("$t"); fi
    done

    if (( ${#recent[@]} >= RESTART_LIMIT )); then
      log "🔴 워커 $i 가 ${RESTART_WINDOW_SECONDS}초 안에 $((${#recent[@]} + 1))번째로 죽었다(status=$status)" \
          "— 다시 띄워도 안 되는 장애로 보고 컨테이너를 내린다"
      STOPPING=1
      stop_all
      exit 1
    fi

    recent+=("$now")
    RESTART_TIMES[$i]="${recent[*]}"
    log "워커 $i (pid=$pid) 종료 status=$status — 이 워커만 다시 띄운다" \
        "(${RESTART_WINDOW_SECONDS}초 안 ${#recent[@]}/${RESTART_LIMIT}번째). 다른 워커의 세션은 그대로다"
    dead+=("$i")
  done
  (( ${#dead[@]} == 0 )) && continue

  # 함께 죽은 워커들은 한 번만 기다렸다가 같이 띄운다.
  sleep "$RESTART_DELAY_SECONDS"
  [ "$STOPPING" = 1 ] && break
  for i in "${dead[@]}"; do start_worker "$i"; done
done
