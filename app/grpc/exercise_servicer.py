"""ExerciseService gRPC servicer.

Spring → FastAPI 진입점:
- StartAnalysis: reference 좌표를 받아 세션 상태 초기화
- StopAnalysis: 누적 결과로 CompleteAnalysis 콜백
- ExtractReferenceData: 기준 영상(컨테이너 안 파일 경로) → 좌표 추출을 **접수**하고 백그라운드로 처리
"""

from __future__ import annotations

import functools
import logging
import os
import threading
import time

from pydantic_core import from_json

import grpc
from google.protobuf.timestamp_pb2 import Timestamp

import exercise_pb2
import exercise_pb2_grpc
from app.config import settings
from app.core.rule_version import judgement_rule
from app.core.analyzer_registry import get_rule, resolve_exercise_type, supported_exercise_types
from app.core.angle_calculator import extract_angles
from app.core.dtw_calculator import resolve_sync_thresholds
from app.grpc import spring_client
from app.core.reference_extraction import REFERENCE_MSG_UNEXPECTED_PREFIX, ReferenceExtractionError
from app.grpc.callback_pool import CallbackPool
from app.grpc.correlation import ensure_correlation_id
from app.grpc.correlation import wrap as correlation_wrap
from app.grpc.reference_process import extract_in_child_process
from app.grpc.result_recovery import finish_without_state
from app.grpc.result_spool import get_spool
from app.grpc.session_state import get_registry
from app.grpc.spring_client import pose_line
from app.models.pose import Landmark
from app.observability import metrics

logger = logging.getLogger(__name__)


def _parse_reference_poses(
    reference_poses, exercise_type: str
) -> list[list[float]]:
    """Spring이 보낸 reference PoseDataRequest 리스트 → 각도 시퀀스로 변환."""
    if not get_rule(exercise_type).scores_sync:  # type: ignore[union-attr]
        return []  # 횟수만 세는 종목 — 비교할 점수가 없다.
    sequences: list[list[float]] = []
    missing_aspect = 0
    for ref in reference_poses:
        if not ref.joint_coordinates:
            continue
        try:
            raw = from_json(ref.joint_coordinates, allow_inf_nan=False)
            # index=-1 표식 = 기준 영상의 너비/높이 (_landmarks_to_json). 2026-10-20 이전에 추출한 기준에는 없다 —
            # 그때는 보정 없이(1.0) 재고 경고를 남긴다. 관리자 화면에서 기준 영상을 다시 올리면 표식이 생긴다.
            aspect = next((float(item["image_aspect_ratio"]) for item in raw
                           if item.get("index") == -1 and item.get("image_aspect_ratio")), None)
            if aspect is None:
                missing_aspect += 1
                aspect = 1.0
            landmarks = [
                Landmark(
                    index=int(item["index"]),
                    x=float(item["x"]),
                    y=float(item["y"]),
                    z=float(item.get("z", 0.0)),
                    visibility=float(item.get("visibility", 1.0)),
                )
                for item in raw
                if item.get("index", -1) >= 0
            ]
            sequences.append(extract_angles(landmarks, exercise_type, aspect))
        except (KeyError, TypeError, ValueError) as e:  # TypeError: 좌표가 null
            logger.warning("reference 좌표 파싱 실패: %s", e)
            continue
    if missing_aspect:
        logger.warning("reference 좌표 %d/%d 프레임에 영상 비율 표식이 없다 — 보정 없이(1.0) 각도를 잰다. "
                       "관리자 화면에서 기준 영상을 다시 올리면 표식이 생긴다.", missing_aspect, len(sequences))
    return sequences


def _resolve_request_sync_thresholds(request, session_id: int, where: str) -> tuple[float, float]:
    """StartAnalysis/ReattachAnalysis 요청의 싱크로율 임계값 한 쌍 → 쓸 값 (2026-10-21).

    proto3 라 «안 보냄» 이 0.0 으로 온다. 0·범위 밖(≤0, >100)·뒤집힌 쌍(warn ≥ good)은
    `resolve_sync_thresholds` 가 기본값(80/60)으로 바꾸고, 바뀌었으면 여기서 경고를 남긴다 —
    Spring 이 값을 안 싣고 있다는 사실이 조용히 묻히지 않게.
    """
    raw_good = request.sync_good_threshold
    raw_warn = request.sync_warn_threshold
    good, warn = resolve_sync_thresholds(raw_good, raw_warn)
    if (good, warn) != (raw_good, raw_warn):
        logger.warning(
            "세션 %s%s — 싱크로율 임계값이 없거나 잘못됨 (good=%r, warn=%r) → good=%.1f · warn=%.1f 로 대체",
            session_id, where, raw_good, raw_warn, good, warn,
        )
    return good, warn


class ExerciseServicer(exercise_pb2_grpc.ExerciseServiceServicer):

    def StartAnalysis(self, request, context):
        """[Spring → FastAPI] 운동 분석 세션 시작."""
        session_id = request.session_id
        exercise_id = request.exercise_id
        persona = request.persona or "BEGINNER"
        depth_mode = request.depth_mode or "FULL"
        if depth_mode not in ("FULL", "HALF"):
            logger.warning(
                "세션 %s — 알 수 없는 depth_mode %r, FULL로 대체", session_id, depth_mode,
            )
            depth_mode = "FULL"
        sync_good, sync_warn = _resolve_request_sync_thresholds(request, session_id, "")
        logger.info(
            "[Spring → AI] StartAnalysis 수신 (session=%s, exercise=%s, persona=%s, "
            "depth_mode=%s, sync_good=%.1f, sync_warn=%.1f, reference_frames=%d, input=%s)",
            session_id,
            exercise_id,
            persona,
            depth_mode,
            sync_good,
            sync_warn,
            len(request.reference_poses),
            request.input_source or "-",
        )

        # exercise_id → 분석기. 여기 없으면 이 종목은 분석할 수 없다(이슈 #147).
        #
        # 예전에는 exercise_type = "squat" 이 못박혀 있었다. 그러면 런지로 세션을 시작해도
        # 스쿼트 분석기가 돌아 **조용히 틀린 점수**가 나온다 — rep 카운팅이 무릎 각도를
        # 스쿼트 고유의 무릎·고관절 규칙으로 세기 때문이다.
        exercise_type = resolve_exercise_type(exercise_id, request.exercise_code)
        if exercise_type is None:
            # abort 인 이유: Spring 의 onNext 는 success 필드를 보지 않고 세션 id 만 로깅한다
            # (ExerciseAnalysisService.java:244-247). 즉 success=False 로 거절하면 그대로
            # 삼켜져 세션이 IN_PROGRESS 로 남는다 — «명시적 실패» 라는 이 변경의 목적이
            # 무너진다. onError 경로는 markAsFailedIfStillInProgress 로 세션을 닫아준다.
            logger.error(
                "[Spring → AI] StartAnalysis 거절 — 분석기 없음 (session=%s, exercise=%s, code=%s, 지원=%s)",
                session_id,
                exercise_id,
                request.exercise_code or "-",
                supported_exercise_types(),
            )
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"분석기가 없는 운동입니다 (exercise_id={exercise_id})",
            )

        reference_angles = _parse_reference_poses(
            request.reference_poses, exercise_type  # type: ignore[arg-type]
        )

        if not reference_angles and get_rule(exercise_type).scores_sync:  # type: ignore[union-attr, arg-type]
            logger.warning(
                "세션 %s에 reference 각도 시퀀스가 비어 있음 — sync_rate는 0으로 계산됨",
                session_id,
            )

        # 검출기 자리는 잡지 않는다 — 관절은 앱(웹은 브라우저)이 찾고 서버는 좌표만 판정한다. 사진 경로(`POST /pose`)와
        # 세션별 검출기 풀(#164)은 2026-12-20 걷어냈다. 그래서 «풀 소진» 거절(RESOURCE_EXHAUSTED)도 없다.

        # 소유권 비밀값을 세션 상태에 보관한다 (#187 안 (d)). POST /pose/frames 가 동봉한 값과
        # 여기를 대조한다. proto3 라 «없음» 이 빈 문자열로 오므로 None 으로 되돌린다 —
        # 빈 문자열을 그대로 두면 «빈 값을 보낸 요청» 과 «값이 없는 세션» 이 같아진다.
        #
        # create() 가 아니라 create_if_absent() 다 — 같은 session_id 로 StartAnalysis 가 다시 오면(재시도·중복 호출)
        # create() 는 진행 중이던 rep 과 스무딩 이력을 통째로 덮어써 세션을 처음 상태로 되돌린다. 재부착
        # (ReattachAnalysis)이 이미 같은 이유로 쓰는 방식이다. 기존 상태가 있으면 그대로 두고 성공으로 답한다.
        _, already_active = get_registry().create_if_absent(
            session_id=session_id,
            exercise_id=exercise_id,
            reference_angles=reference_angles,
            exercise_type=exercise_type,  # type: ignore[arg-type]
            persona=persona,
            session_nonce=request.session_nonce or None,
            depth_mode=depth_mode,
            sync_good_threshold=sync_good,
            sync_warn_threshold=sync_warn,
        )
        if already_active:
            logger.warning(
                "[Spring → AI] StartAnalysis 중복 — 이미 분석 중인 세션이라 기존 상태를 유지한다 (session=%s)",
                session_id,
            )

        now = Timestamp()
        now.GetCurrentTime()
        return exercise_pb2.AnalyzeResponse(
            success=True,
            session_id=session_id,
            exercise_id=exercise_id,
            start_time=now,
            status=exercise_pb2.SessionStatus.IN_PROGRESS,
        )

    def ReattachAnalysis(self, request, context):
        """[Spring → FastAPI] 진행 중이던 세션의 분석 상태를 되살린다 (이슈 #59 2단계).

        StartAnalysis 와 분리한 이유는 **멱등 규칙이 정반대**라서다. StartAnalysis 는 새 세션이니
        상태를 새로 만드는 게 맞고, 재부착은 살아있는 상태를 절대 덮어쓰면 안 된다. 한 핸들러에
        분기로 섞으면 둘 중 하나는 조용히 틀린 동작을 하게 된다.

        되살리는 것 / 못 되살리는 것:
          - 되살림: rep 카운트(Spring 이 pose_data 의 MAX(rep_number) 로 계산해 주입),
                    스쿼트 미인정 시도 수(initial_rejected_count, Spring 이 저장한 행 수, 2026-10-21),
                    기준 각도·persona·exercise (원래 Spring 이 DB 에서 읽어 넣어주던 것)
          - 못 되살림: rep_state, frame_index, 스무딩 이력, 진행 중이던 rep 의 프레임
            → 재개 직후 몇 프레임 동안 자세 판정이 흔들릴 수 있다. 감수하기로 한 결정이며
              (docs/decisions/session-resume-and-ai-state.md §4-0, 2026-07-31) 클라에는
              Spring 이 analyzerStateReset 으로 알린다.
        """
        session_id = request.session_id
        logger.info(
            "[Spring → AI] ReattachAnalysis 수신 (session=%s, exercise=%s, initial_rep_count=%d, "
            "initial_rejected_count=%d)",
            session_id,
            request.exercise_id,
            request.initial_rep_count,
            request.initial_rejected_count,
        )

        # StartAnalysis 와 같은 판정이지만 **거절 방식이 다르다**(이슈 #147).
        #
        # 여기는 abort 가 아니라 success=False 다. 재부착은 Spring 이 응답을 실제로 읽고
        # W009(SESSION_REATTACH_UNAVAILABLE) 로 옮기는 경로가 이미 있어서다 — 바로 아래
        # «기준 좌표 복원 실패» 분기와 같은 형태다. StartAnalysis 쪽은 Spring 이 success 를
        # 안 읽어서 abort 가 아니면 삼켜진다.
        exercise_type = resolve_exercise_type(request.exercise_id, request.exercise_code)
        if exercise_type is None:
            logger.error(
                "세션 %s 재부착 실패 — 분석기 없음 (exercise=%s, code=%s, 지원=%s)",
                session_id,
                request.exercise_id,
                request.exercise_code or "-",
                supported_exercise_types(),
            )
            return exercise_pb2.ReattachResponse(
                success=False,
                session_id=session_id,
                message="분석기가 없는 운동입니다.",
            )

        reference_angles = _parse_reference_poses(request.reference_poses, exercise_type)

        if not reference_angles and get_rule(exercise_type).scores_sync:  # type: ignore[union-attr]
            # 시작 경로는 경고만 하고 진행한다(sync_rate 0). 재부착은 다르게 취급한다 — 이미 rep 을
            # 쌓아둔 세션을 sync_rate 가 전부 0 으로 나오는 상태로 이어붙이면, 사용자는 이어진 줄
            # 알지만 뒷부분 기록만 조용히 망가진다. 차라리 실패로 돌려 새로 시작하게 한다.
            logger.error("세션 %s 재부착 실패 — 기준 각도 시퀀스가 비어 있음", session_id)
            return exercise_pb2.ReattachResponse(
                success=False,
                session_id=session_id,
                message="기준 좌표를 복원하지 못했습니다.",
            )

        depth_mode = request.depth_mode or "FULL"
        if depth_mode not in ("FULL", "HALF"):
            logger.warning(
                "세션 %s 재부착 — 알 수 없는 depth_mode %r, FULL로 대체", session_id, depth_mode,
            )
            depth_mode = "FULL"
        # depth_mode 와 같은 규약 — 상태가 살아 있으면 create_if_absent 가 보관값을 유지한다.
        sync_good, sync_warn = _resolve_request_sync_thresholds(request, session_id, " 재부착")

        # 재시작 전에 끝냈지만 아직 Spring 에 없는 회차가 파일에 있을 수 있다. Spring 이 아는 횟수부터 다시 세면 그 회차와 번호가
        # 겹쳐 서로 다른 두 회가 한 회로 합쳐진다 — 둘 중 큰 쪽에서 잇는다(docs/decisions/ai-result-spool.md §4-5).
        tail = get_spool().tail(session_id)
        initial_rep_count = max(request.initial_rep_count, tail.rep_number if tail else 0)
        elapsed_sec = max(0.0, request.elapsed_sec, tail.timestamp_sec if tail else 0.0)

        state, already_active = get_registry().create_if_absent(
            session_id=session_id,
            exercise_id=request.exercise_id,
            reference_angles=reference_angles,
            exercise_type=exercise_type,
            persona=request.persona or "BEGINNER",
            initial_rep_count=initial_rep_count,
            session_nonce=request.session_nonce or None,
            depth_mode=depth_mode,
            sync_good_threshold=sync_good,
            sync_warn_threshold=sync_warn,
            # 미인정 시도 수(2026-10-21) — rep 축과 같은 방식으로 Spring 이 저장한 행 수에서 잇는다. 구버전 Spring 은
            # 이 필드를 몰라 0 을 보내는데, 그런 Spring 은 SaveRejectedAttempt 도 몰라(UNIMPLEMENTED) 저장된 행이
            # 없으니 0 이 맞다.
            initial_rejected_count=max(0, request.initial_rejected_count),
        )

        with state.state_lock:
            state.frames_whole = False
        if already_active:
            # 상태는 그대로 두되, 앱이 새로 떠 촬영 시계가 바뀌었을 수 있으니 다음 묶음에서 확인하게 한다.
            with state.state_lock:
                state.device_clock_check = True
            logger.info(
                "세션 %s 는 이미 분석 중 — 상태 보존 (rep_count=%d). 중복 호출이거나 재시도다.",
                session_id,
                state.rep_count,
            )
        else:
            # 시간 축 이어붙이기 (이슈 #156). 새로 만든 상태의 프레임 시각은 «첫 프레임 도착» 이
            # 0 이므로, 그대로 두면 재부착 이후 프레임이 0 초부터 다시 시작해 리포트의 시각이
            # 뒤로 감는다. rep 축을 initial_rep_count 로 잇는 것과 같은 처리다.
            #
            # already_active 면 건드리지 않는다 — 그 세션은 기준점을 이미 갖고 있고, 여기서 덮으면
            # 중복 호출·재시도만으로 시각이 앞으로 튄다. create_if_absent 가 상태를 보존하는 이유와
            # 같은 이유다.
            state.elapsed_offset_sec = elapsed_sec
            state.first_rep_number = initial_rep_count + 1
            # 앞 회차는 지금과 다른 코드나 기준으로 판정했을 수 있다. 한 규칙으로 적으면 틀리므로 모름으로 둔다.
            # 보관 파일로만 알게 된 회차도 앞 프로세스가 판정한 것이다.
            if initial_rep_count > 0 or request.initial_rejected_count > 0:
                state.judged_by_one_rule = False
            get_spool().forget_tail(session_id)
            logger.info(
                "세션 %s 재부착 완료 — rep %d · 미인정 %d · 경과 %.1f초 부터 이어서 셈 "
                "(분석기 내부 상태는 초기화)",
                session_id,
                state.rep_count,
                state.rejected_count,
                state.elapsed_offset_sec,
            )

        return exercise_pb2.ReattachResponse(
            success=True,
            session_id=session_id,
            rep_count=state.rep_count,
            already_active=already_active,
            message="이미 분석 중" if already_active else "재부착 완료",
        )

    def StopAnalysis(self, request, context):
        """[Spring → FastAPI] 사용자 강제 중단. 누적 결과로 CompleteAnalysis 콜백."""
        session_id = request.session_id
        logger.info("[Spring → AI] StopAnalysis 수신 (session=%s)", session_id)

        registry = get_registry()
        state = registry.remove(session_id)
        if state is None:
            # 아웃박스가 at-least-once 라 같은 StopAnalysis 가 두 번 올 수 있다(#152). 전에는
            # 두 번째가 무조건 success=False 였고, 그러면 Spring 은 «이미 처리됨»(가) 과
            # «세션을 정말 잃음»(나) 를 응답만으로 못 갈랐다 (#191).
            #
            # 이 분기가 실제로 되찾는 것 — 보유 기간(66초) 안에 온 재송신을 (가) 로 확정한다.
            # 그러면 Spring 은 SENT 로 기록하고 지표도 ok 로 오른다. 전에는 같은 상황이
            # TERMINAL_FAILED + session-missing-redelivery 였다 — 정상 처리된 건을 아웃박스가
            # 실패로 종결하고 있었다.
            #
            # ⚠️ 되찾지 **못하는** 것 — (나) 의 빠른 실패. 보유 기간을 넘겨 도착한 재송신은
            #    여기서도 success=False 가 되고, Spring 은 그게 «늦게 온 (가)» 인지 «진짜 (나)»
            #    인지 여전히 못 가른다. 그래서 Spring 의 possiblyRedelivered 보수 분기는
            #    그대로 있어야 한다 — 그걸 떼면 늦은 재송신이 정상 세션을 FAILED 로 뒤집는다.
            #    (나) 의 안전망은 계속 타임아웃 스케줄러다.
            if registry.was_recently_stopped(session_id):
                logger.info(
                    "[Spring → AI] StopAnalysis 재수신 — 이미 중단 처리된 세션 (session=%s)",
                    session_id,
                )
                return exercise_pb2.StopResponse(
                    success=True,
                    message="이미 중단 처리된 세션입니다(재송신).",
                    session_id=session_id,
                )
            # 재시작으로 상태는 잃었지만 파일이 남은 세션 — 완료 통보까지 있으면 그것이 가고 있고, 회차만 있으면 여기서 만든다.
            if get_spool().already_stopped(session_id):
                return exercise_pb2.StopResponse(
                    success=True, message="재시작 전에 중단 처리된 세션입니다. 결과를 보내는 중입니다.", session_id=session_id)
            tail = get_spool().take_over_stop(session_id)
            if tail is not None:
                logger.warning(
                    "[Spring → AI] StopAnalysis — 재시작으로 상태를 잃은 세션을 남은 회차(%d회)로 끝낸다 (session=%s)",
                    tail.rep_number, session_id,
                )
                finish_without_state(session_id, tail)
                return exercise_pb2.StopResponse(
                    success=True, message="남은 회차로 결과 보고 예약 완료.", session_id=session_id)
            logger.warning(
                "[Spring → AI] StopAnalysis — 보유 기간 내 종료 기록이 없는 세션 (session=%s)",
                session_id,
            )
            return exercise_pb2.StopResponse(
                success=False,
                message="진행 중인 세션을 찾을 수 없습니다.",
                session_id=session_id,
            )

        # 세션 지속시간 (#674) — 이 SessionState 가 만들어진 뒤로(재부착이면 재부착부터).
        metrics.record_session_duration("stopped", time.monotonic() - state.created_mono)

        # 유입 속도 상한의 관측 지점 (#143 ㄱ-2). AI 쪽에는 메트릭 익스포터가 없어서(#151)
        # 지금은 세션 종료 로그가 유일한 창구다. 드롭이 0 이 아니면 «클라가 규약보다 빨리
        # 보내고 있다» 는 뜻이고, 그건 판정 상수 4/15/60 을 재검증할 근거가 된다.
        total_frames = state.accepted_frame_count + state.dropped_frame_count
        if total_frames:
            logger.info(
                "[#143] 프레임 수락/드롭 (session=%s): 수락 %d · 드롭 %d (%.1f%%)",
                session_id,
                state.accepted_frame_count,
                state.dropped_frame_count,
                state.dropped_frame_count * 100.0 / total_frames,
            )

        # 「되고 있는데 0」을 운영 중에 잡는 자리다 (#267 곁가지). 위 로그는 «상한에 걸렸나» 만
        # 답하고, 상한을 통과한 뒤 가시성에서 떨어진 프레임은 «수락» 으로 세어져 보이지 않는다.
        # 판정에 들어간 프레임이 하나도 없으면 리포트는 전 필드 0 으로 끝나는데, 그때 원인이
        # 「사람이 안 왔다」가 아니라 「하체가 프레임 밖이었다」라는 것을 여기서만 알 수 있다.
        #
        # 🔴 **판정 0 이면 무조건 찍는다.** 「가시성 스킵이 있을 때만」으로 걸면 정작 제일 나쁜
        #    경우를 놓친다 — 사람을 아예 못 찾은 세션은 (예전 사진 경로의 NO_POSE 처럼) 판정
        #    **앞에서** 반환하므로 세 카운터가 전부 0 이고, 그러면 위 #143 로그도 이 로그도
        #    안 찍혀 **StopAnalysis 가 프레임 유입에 대해 아무 말도 안 한다.** 리포트만 전 필드
        #    0 으로 나오고 왜인지는 어디에도 안 남는다 — #196 이 겪은 것이 정확히 그 상태다.
        if state.input_source == "device":
            # 좌표 입력 세션(온디바이스 설계 §6) — 어느 모델로 찍었는지와 시계 어긋남(§3·§7)을 남긴다. 기준값은 실기기 측정 뒤.
            logger.info(
                "세션 %s 좌표 입력 요약 — pose_model=%s · 촬영 시각이 도착보다 앞선 최대 %.1f초 · 빈 구간(>1초) %d번 합 %.1f초",
                session_id, state.pose_model, state.device_clock_lead_max_sec,
                state.device_gap_count, state.device_gap_total_ms / 1000,
            )
        if state.needs_intake_warning:
            logger.warning(
                "[#267] 판정에 들어간 프레임 %d개 (session=%s) — 수락 %d · 가시성 스킵 %d · 대상 변경 %d · 상한 드롭 %d%s",
                state.judged_frame_count,
                session_id,
                state.accepted_frame_count,
                state.visibility_skip_count,
                state.target_change_count,
                state.dropped_frame_count,
                (
                    " 🔴 한 프레임도 판정되지 않았다"
                    " (수락까지 0 이면 사람을 못 찾은 것이다 — NO_POSE 는 이 숫자에 안 잡힌다)"
                    if state.judged_frame_count <= 0
                    else ""
                ),
            )

        # «받았다» 고 답하면 Spring 은 다시 보내지 않는다. 그래서 답하기 전에 지금까지의 결과를 파일로 남긴다 — 보내기 직전에
        # 최종 값으로 덮어쓴다. 저장이 실패해도 종료는 그대로 진행한다(result_spool).
        if get_spool().enabled:
            _save_complete(session_id, _complete_kwargs(state))

        # 누적된 rep들로 최종 통계 산출 → 콜백 풀에서 Spring 콜백 (#614: 예전엔 호출마다 스레드를
        # 새로 만들어 Spring 이 느리면 수백 개로 불었다 — 풀은 상한이 있고 넘치면 큐에서 기다린다).
        # correlation_wrap 필수 — 풀 스레드는 이 핸들러의 ContextVar 를 상속하지 않아서,
        # 감싸지 않으면 CompleteAnalysis 콜백이 자기를 촉발한 StopAnalysis 와 안 이어진다.
        # 이 콜백이 곧 타임아웃 스케줄러와 같은 세션을 두고 경쟁하는 쪽이라 추적이 끊기면 곤란하다.
        get_complete_callback_pool().submit(correlation_wrap(_send_complete_analysis), state)

        return exercise_pb2.StopResponse(
            success=True,
            message="분석 중단 및 결과 보고 예약 완료.",
            session_id=session_id,
        )

    def ExtractReferenceData(self, request, context):
        """[Spring → FastAPI] 기준 영상 → 기준 좌표(정답지) 추출 **접수** (#192).

        `youtube_url` 필드는 **컨테이너 안에서 읽을 수 있는 영상 파일 경로**로 해석한다.
        관리자 mp4 업로드(Spring `ReferenceVideoService`)가 공유 볼륨에 쓴 경로가 온다.

        🔴 **HTTP(S) URL 은 거부한다.** 유튜브 다운로드는 ToS 상 금지이고, 이 프로젝트는
           그 리스크 수용 여부를 **아직 결정하지 않았다**
           (`docs/decisions/youtube-coordinate-harvest.md` §4-2·§7). 결정 전에 코드가 먼저
           내려받기 시작하면 그 미결정이 조용히 없어진다. 필드 이름은 proto 호환 때문에
           그대로 두되 **의미만 좁힌다.**

        🔴 **응답은 «접수됨» 이지 «추출됨» 이 아니다** (2026-09-17). 예전엔 추출을 끝내고
           응답했는데, Spring 은 이 호출에 다른 제어 호출과 같은 **5초 데드라인**을 걸어서
           (`ExerciseAnalysisService.GRPC_CALL_TIMEOUT_SECONDS`) 데모 영상(308프레임)조차
           DEADLINE_EXCEEDED 로 끝났다. 추출은 어차피 됐지만 Spring 쪽 서킷브레이커가 그걸
           **실패로 집계**해(윈도 10·최소 5·50%) 업로드 5번이면 그 채널의 라이브 세션까지
           거부됐다. 그래서 여기서는 즉시 반환할 수 있는 검사(원격 URL·파일 존재)만 하고
           추출·역호출은 백그라운드로 넘긴다(추출은 별도 프로세스, 2026-12-24). `extracted_poses` 는 항상 비어 있다.

        저장은 이 응답이 아니라 **Spring 역호출**로 한다 — 같은 이름의 RPC 를 Spring 도
        서버로 구현하고 있고(`ExerciseGrpcService.extractReferenceData`), 그쪽이
        `saveReferencePoses` 로 DB 에 넣는다.
        """
        url = request.youtube_url or ""
        logger.info(
            "[Spring → AI] ExtractReferenceData 수신 (exercise=%s, source=%s)",
            request.exercise_id, url,
        )

        if url.startswith("http://") or url.startswith("https://"):
            logger.error(
                "[#192] 원격 URL 은 지원하지 않는다 — 유튜브 다운로드는 미결정 항목이다. "
                "컨테이너에서 읽을 수 있는 파일 경로를 줄 것 (받은 값: %s)", url,
            )
            return exercise_pb2.ExtractResponse(
                success=False, exercise_id=request.exercise_id, extracted_poses=[]
            )

        # 파일이 없으면 지금 거절한다 — 백그라운드에서 알아채면 Spring 은 «접수됨» 만 받고
        # 좌표는 영영 안 바뀐다. 공유 볼륨 마운트가 빠졌을 때 드러나는 자리가 여기다.
        if not os.path.isfile(url):
            logger.error(
                "[#192] 기준 영상 파일이 없다 — 공유 볼륨 마운트·REFERENCE_VIDEO_AI_DIR 를 확인할 것 (%s)",
                url,
            )
            return exercise_pb2.ExtractResponse(
                success=False, exercise_id=request.exercise_id, extracted_poses=[]
            )

        get_reference_extraction_pool().submit(
            correlation_wrap(_extract_and_send_reference), request.exercise_id, url
        )
        return exercise_pb2.ExtractResponse(
            success=True, exercise_id=request.exercise_id, extracted_poses=[]
        )


_reference_extraction_pool: CallbackPool | None = None
_reference_extraction_pool_lock = threading.Lock()


def get_reference_extraction_pool() -> CallbackPool:
    """프로세스당 스레드 **하나** — 관리자가 연달아 올려도 FIFO 로 한 건씩 간다.

    이 스레드는 추출을 직접 하지 않고 자식 프로세스를 띄워 기다리기만 한다(`reference_process`). 그래서 추출이
    이 워커의 GIL 을 잡지 않는다. 워커가 여럿일 때의 «한 번에 하나» 는 그쪽 파일 잠금이 지킨다.
    """
    global _reference_extraction_pool
    if _reference_extraction_pool is None:
        with _reference_extraction_pool_lock:
            if _reference_extraction_pool is None:
                _reference_extraction_pool = CallbackPool(1, name="reference-extraction")
    return _reference_extraction_pool


def _extract_and_send_reference(exercise_id: int, path: str) -> None:
    """백그라운드: 추출 → Spring 역호출.

    실패도 역호출로 알린다 (2026-10-21). 이 시점엔 돌려줄 응답이 없어서 예전엔 로그로만 남았고,
    관리자 화면에서는 «접수됨» 뒤로 아무 일도 안 일어난 것처럼 보였다. 이제 같은 RPC 에
    `error_message` 를 실어 보낸다(`spring_client.send_reference_failure`).
    """
    try:
        poses = extract_in_child_process(path)
    except ReferenceExtractionError as e:
        logger.warning("[#192] 기준 좌표 추출 실패 (exercise=%s, %s): %s", exercise_id, path, e.message)
        _report_reference_failure(exercise_id, e.message)
        return
    except Exception as e:  # noqa: BLE001 — 예상 못 한 오류도 관리자에게 알린다
        logger.exception("[#192] 기준 좌표 추출 중 예외 (exercise=%s, %s)", exercise_id, path)
        _report_reference_failure(exercise_id, f"{REFERENCE_MSG_UNEXPECTED_PREFIX}{type(e).__name__}")
        return
    ok = spring_client.send_reference_poses(exercise_id, poses)
    logger.info(
        "[#192] 기준 좌표 역호출 %s (exercise=%s, %d프레임)",
        "완료" if ok else "실패", exercise_id, len(poses),
    )


def _report_reference_failure(exercise_id: int, message: str) -> None:
    ok = spring_client.send_reference_failure(exercise_id, message)
    logger.info(
        "[#192] 기준 좌표 추출 실패 통보 %s (exercise=%s): %s",
        "완료" if ok else "실패", exercise_id, message,
    )


_complete_callback_pool: CallbackPool | None = None
_complete_callback_pool_lock = threading.Lock()


def get_complete_callback_pool() -> CallbackPool:
    """프로세스당 하나. 크기는 settings.complete_callback_workers() (#614)."""
    global _complete_callback_pool
    if _complete_callback_pool is None:
        with _complete_callback_pool_lock:
            if _complete_callback_pool is None:
                _complete_callback_pool = CallbackPool(settings.complete_callback_workers())
    return _complete_callback_pool


def _save_complete(session_id: int, kwargs: dict) -> None:
    get_spool().save_complete(session_id, spring_client.build_complete_request(**kwargs), ensure_correlation_id())


def _complete_kwargs(state) -> dict:
    """지금까지의 회차로 완료 통보의 값을 만든다."""
    # 🔴 «끝난 뒤의 값» 을 한 번에, 락 안에서 읽는다. /pose 는 프레임을 수락한 뒤 가시성 스킵을 기록하기까지 state_lock 을 쥐고
    # 있는데, 종료 처리가 락 없이 읽으면 accepted_frame_count 만 오른 중간 상태를 볼 수 있다 — 그러면 측정 상태가
    # NOT_FULLY_VISIBLE 이 아니라 NO_REP 으로 나간다(0.1초 지연은 이 겹침을 막지 못한다). 락은 값을 복사하는 동안만 쥐고,
    # 아래 계산과 gRPC 호출은 락 밖에서 한다 — Spring 이 느릴 때 /pose 가 막히면 안 된다.
    with state.state_lock:
        reps = list(state.completed_reps)
        # 총 횟수는 len(completed_reps) 가 아니라 rep_count 를 쓴다 (이슈 #59 2단계).
        # 재부착하면 completed_reps 는 재부착 이후 rep 만 담고 있지만 rep_count 는 Spring 이 주입한
        # 재부착 이전 rep 수에서 이어서 올라간다. len() 을 쓰면 이어하기 후 총 횟수가 초기화된다.
        # 재부착이 없었던 세션에서는 rep_count == len(completed_reps) 라 값이 달라지지 않는다.
        total_reps = state.rep_count
        measurement_status = state.measurement_status
        analysis_source = state.input_source
        pose_model = state.pose_model
        frames = (state.received_frame_count, max(0, state.judged_frame_count), state.frames_whole)

    if not reps:
        avg = max_v = min_v = 0.0
    else:
        rates = [r.sync_rate for r in reps]
        avg = round(sum(rates) / len(reps), 2)
        max_v = round(max(rates), 2)
        min_v = round(min(rates), 2)
        # ⚠️ 알려진 한계: 싱크 통계는 **재부착 이후 rep 만** 반영한다. 재부착 이전 rep 의 sync_rate 는
        # Spring 의 pose_data 에는 남아 있지만 AI 메모리에는 없다. 즉 재부착이 일어난 세션은
        # "총 횟수는 정확하고 평균 싱크는 후반 구간 기준"이 된다.
        # (docs/decisions/session-resume-and-ai-state.md §4-0)

    return dict(
        session_id=state.session_id,
        total_reps=total_reps,
        avg_sync_rate=avg,
        max_sync_rate=max_v,
        min_sync_rate=min_v,
        calories_burned=0.0,  # 칼로리 계산은 추후
        # total_reps 가 0 인 «이유» — 사람이 안 잡혔는지, 하체가 화면 밖이었는지, 동작이 반복으로 인정되지 않았는지.
        measurement_status=measurement_status,
        # 프레임 입력 방식과 관절 모델 (온디바이스 설계 §6) — Spring 이 세션 행에 남긴다.
        analysis_source=analysis_source,
        pose_model=pose_model,
        # 이 세션을 판정한 규칙. 기준값은 세션이 시작·재부착할 때 받은 것이라 도중에 관리자가 바꿔도 달라지지 않는다.
        judgement_rule=judgement_rule(state.sync_good_threshold, state.sync_warn_threshold) if state.judged_by_one_rule else "",
        # 단계별 숫자(#1454)
        frames=frames,
        first_rep_number=state.first_rep_number,
    )


def _send_complete_analysis(state) -> None:
    """완료된 rep들의 통계를 모아 Spring에 CompleteAnalysis 호출."""
    # gRPC 서버 쓰레드와 다른 컨텍스트라서 작은 지연으로 race 회피
    time.sleep(0.1)

    # 세션이 끝나면 SessionState 째 사라지므로, 다음 rep 완성을 기다리며 재시도할 기회가
    # 더 없다 — 마지막으로 한 번 더 비워본다 (#193 재전송,
    # feedback-batch-retransmission.md §7). 이 시도도 실패하면 허용되는 손실로 둔다.
    from app.api.endpoints.frame_common import flush_pending_feedback
    from app.grpc.session_sender import get_session_sender

    # rep 마다의 전송은 응답 뒤 전송 큐로 나간다(#676) — 그 세션 줄이 다 돌기 전에 완료 보고를 보내면 리포트가 마지막 rep 을
    # 빠뜨린 채 만들어질 수 있다. 그래서 먼저 기다린다. 상한을 넘기면 기다리지 않고 보낸다(완료 보고를 잃는 쪽이 더 나쁘다).
    if not get_session_sender().wait_idle(state.session_id, settings.STOP_SEND_DRAIN_TIMEOUT_SEC):
        logger.warning(
            "세션 %s 종료 — rep 전송 %d건이 %.0f초 안에 안 끝나 기다리지 않고 완료 보고를 보낸다",
            state.session_id, get_session_sender().pending(state.session_id), settings.STOP_SEND_DRAIN_TIMEOUT_SEC,
        )
        # 줄이 아직 돌고 있다 — 그 작업도 rep 뒤에 같은 피드백 버퍼를 비운다. 여기서 같이 비우면 한 건을 두 번 보내고, 두 스레드가
        # 번갈아 꺼내다 빈 목록에서 터져 아래 완료 보고까지 못 나갔다(2026-12-25). 남은 피드백은 그 작업에 맡긴다.
    else:
        try:
            flush_pending_feedback(state)
        except Exception:  # 피드백은 잃어도 되지만 완료 보고는 잃으면 안 된다
            logger.exception("세션 %s 종료 — 남은 피드백 전송 실패, 완료 보고는 계속한다", state.session_id)

    kwargs = _complete_kwargs(state)
    if get_spool().enabled:
        _save_complete(state.session_id, kwargs)
    send = functools.partial(spring_client.report_complete_analysis, **kwargs)

    # 못 보낸 회차 좌표가 남아 있으면 완료 통보를 그 뒤로 미룬다. Spring 은 완료된 세션에 온 좌표를 버리고 리포트도 완료 순간의
    # 회차로 만들어서, 먼저 보내면 늦게 도착한 회차가 영영 빠진다(app/grpc/pose_late_retry.py). 이 스레드는 기다리지 않고 풀려난다.
    # 2026-12-25 사용자 확정: 기본 570초까지 기다린다(좌표 재시도 창에서 간격 하나를 뺀 값) — Spring 이 유휴 10분에 저장된 회차만으로
    # 끝내기 전에 총 횟수라도 보내 보려는 값이다. 완료 통보 쪽 설정(COMPLETE_RETRY_*)과는 따로 둔다 — 그쪽을 꺼도 순서는 지켜야 한다.
    held = pose_line.hold(
        state.session_id,
        functools.partial(get_complete_callback_pool().submit, correlation_wrap(send)),
        max_wait=settings.POSE_RETRY_WINDOW_SEC - settings.POSE_RETRY_INTERVAL_SEC,
    )
    if held:
        logger.warning("세션 %s 완료 통보를 미룬다 — 아직 못 보낸 회차 좌표가 있다", state.session_id)
        return
    send()
