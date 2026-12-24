"""기준 영상 → 기준 좌표(정답지) 추출. **실시간 워커와 다른 프로세스에서 돈다** (2026-12-24).

`python -m app.core.reference_extraction <영상 경로> <결과 파일>` 로 실행한다. 띄우는 쪽은 `app/grpc/reference_process.py`.

왜 나눴나: MediaPipe·OpenCV 가 필요한 일은 이것 하나뿐인데(실시간 관절은 앱이 찾는다, ADR-0014), 예전에는 워커마다
기동할 때 모델을 올려 두고 추출도 워커 안 스레드로 돌렸다. 메모리는 늘 차지하고, 추출하는 동안 GIL 을 나눠 썼다.
설계: `docs/decisions/ai-reference-extraction-process.md`

🔴 이 모듈의 **최상단에서 cv2·mediapipe 를 import 하지 말 것** — 워커가 오류 문구 때문에 이 모듈을 읽는다.
   `tests/test_reference_process.py` 가 지킨다.
"""

from __future__ import annotations

import logging
import os
import sys

import exercise_pb2

logger = logging.getLogger(__name__)


class ReferenceExtractionError(Exception):
    """기준 영상 추출 실패 — `message` 는 관리자 화면에 그대로 보여줄 한국어 사유다 (2026-10-21).

    `_extract_and_send_reference` 가 이 예외의 메시지를 `spring_client.send_reference_failure` 로
    Spring 에 보낸다. 그 밖의 예외는 «예상 못 한 오류» 로 보고 예외 이름만 싣는다.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


REFERENCE_MSG_CANNOT_OPEN = "영상을 열 수 없어요. mp4 파일인지 확인해주세요."
REFERENCE_MSG_NO_PERSON = "영상에서 사람을 찾지 못했어요. 전신이 보이게 찍은 영상을 올려주세요."
REFERENCE_MSG_NO_REP = (
    "서기→앉기→서기로 이어지는 스쿼트 1회를 찾지 못했어요. "
    "옆이나 45°에서 전신이 보이게 찍은 영상을 올려주세요."
)
REFERENCE_MSG_REP_WITHOUT_FRAMES = (
    "스쿼트 1회는 찾았지만 그 구간의 관절 좌표를 읽지 못했어요. "
    "전신이 또렷하게 보이는 영상을 다시 올려주세요."
)
REFERENCE_MSG_UNEXPECTED_PREFIX = "기준 좌표 추출 중 오류가 났어요: "

# 반복을 못 찾았을 때, 샘플링한 프레임 중 사람이 잡힌 비율이 이보다 낮으면 «사람을 못 찾음» 으로 알린다.
# 근거 있는 측정값이 아니라 문구를 고르는 기준일 뿐이다 — 10% 미만이면 «거의 안 보였다» 가 맞는 설명이고,
# 그 이상이면 «사람은 보였는데 반복이 안 됐다» 가 맞다. 추출 성공·실패 자체는 이 값과 무관하다.
_REFERENCE_MIN_PERSON_FRAME_RATIO = 0.10


def extract_reference_poses_from_video(path: str) -> list:
    """기준 영상 → **점수가 가장 높은 rep 1회**의 프레임별 좌표 (#192).

    🔴 **영상 전체를 넣지 않는다.** 이 좌표는 DTW 대조의 «정답지» 라, 서 있는 구간·촬영
       전후가 섞이면 사용자의 rep 이 그것들과 비교된다. 실제 rep 하나가 정답지다.

    🔴 **여러 rep 을 평균한 «대표 시퀀스» 는 쓸 수 없다.** `reference_builder` 는 «각도» 를
       평균하는데 이 표(`exercise_references`)는 «랜드마크» 를 저장하고 AI 가 읽어서 각도로
       바꾼다. 각도 평균은 랜드마크로 되돌릴 수 없다. 그래서 한 rep 을 그대로 쓴다 —
       `V4__seed_squat_reference.sql` 이 같은 규칙으로 만들어졌으므로 두 경로가 같은 것을 낸다.

    🔴 **이 함수는 결정적이지 않다** ([#224](https://github.com/Shadowfit/init/issues/224)).
       같은 영상·같은 코드인데 실행마다 결과가 갈린다 — 2026-08-16 실측에서 **37↔36프레임,
       score 105.53↔102.87, 최저무릎 95.4°↔96.7°**. 원인 미규명(트래킹 상태·CPU 부하·rep
       경계 판정 — 셋 다 안 갈랐다).

       **그래서 재추출은 «같은 정답지를 다시 만드는 일» 이 아니다.** `saveReferencePoses` 가
       기존 행을 교체하므로(#220) 달라진 값이 즉시 전면 적용된다. 관리자가 «영상은 그대로인데
       한 번 더 눌렀다» 로 채점 기준이 미묘하게 바뀐다는 뜻이다. 크기는 작지만(±1.3 score)
       **«같은 입력에 같은 출력» 이 성립하지 않는다는 사실 자체**가, 나중에 「정답지를
       바꿨나?」를 되짚을 때 근거를 없앤다.

    🔴 **기준 영상 모드로 읽는다** (2026-10-21, `analyze_video(..., reference=True)`). 관리자가 고른
       영상이라 사용자 영상용 오검출 필터(ROI·하체 폭/비율)와 «런지 자세» 반복 버리기를 끈다 — 45° 에서
       찍은 3D 마네킹 스쿼트가 그 둘에 걸려 반복 0회로 실패하던 문제다. 가시성 검사는 그대로다.

    실패는 `ReferenceExtractionError` 로 올린다 — 메시지는 관리자 화면에 그대로 뜨는 한국어 사유다.
    """
    from app.api.endpoints.frame_common import _landmarks_to_json
    from app.core.reference_builder import _segment_reps
    from app.core.video_processor import analyze_video

    try:
        result = analyze_video(path, "squat", reference=True)
    except FileNotFoundError:
        # cv2 가 열지 못했다 — 파일 존재는 ExtractReferenceData 가 이미 확인했으니 형식 문제다.
        raise ReferenceExtractionError(REFERENCE_MSG_CANNOT_OPEN) from None
    if result.sampled_frames <= 0:
        # 열리긴 했는데 한 장도 디코드되지 않았다 — 사용자 입장에서는 «열 수 없음» 과 같다.
        raise ReferenceExtractionError(REFERENCE_MSG_CANNOT_OPEN)

    segments = _segment_reps(result.frames)
    if not segments:
        person_ratio = len(result.frames) / result.sampled_frames
        logger.warning(
            "[#192] 기준 영상에서 반복을 못 찾음 — 샘플 %d프레임 중 사람 %d프레임(%.0f%%) · 카운터 %s회",
            result.sampled_frames, len(result.frames), person_ratio * 100,
            result.squat_analysis.reps_detected if result.squat_analysis else 0,
        )
        # «사람이 거의 안 보임» 은 반복을 못 찾았을 때만 따진다 — 앞뒤로 빈 화면이 길어도 반복이 있으면 쓴다.
        if person_ratio < _REFERENCE_MIN_PERSON_FRAME_RATIO:
            raise ReferenceExtractionError(REFERENCE_MSG_NO_PERSON)
        raise ReferenceExtractionError(REFERENCE_MSG_NO_REP)

    best = max(segments, key=lambda r: r.score)
    frames = [
        f for f in result.frames
        if best.start_frame_index <= f.frame_index <= best.end_frame_index and f.squat_metrics
    ]
    if not frames:
        raise ReferenceExtractionError(REFERENCE_MSG_REP_WITHOUT_FRAMES)

    # 최저 무릎·고관절 — extract_angles(…, 영상 비율) 의 2D 비율 보정 각도다. 사용자 rep 과 DTW 로
    # 대조되는 바로 그 값이라(_parse_reference_poses 가 같은 함수로 다시 잰다) 정답지의 깊이를 이걸로 남긴다.
    # 열 배치는 EXERCISE_ANGLES['squat'] 순서(무릎 L·R, 고관절 L·R).
    min_knee = min((f.angles[0] + f.angles[1]) / 2 for f in frames)
    min_hip = min((f.angles[2] + f.angles[3]) / 2 for f in frames)
    t0 = frames[0].timestamp
    logger.info(
        "[#192] rep %d개 중 최고점 선택 — score=%.2f · %d프레임 · 최저무릎 %.1f° · 최저고관절 %.1f° "
        "(2D 비율 보정, 영상 비율 %.3f)",
        len(segments), best.score, len(frames), min_knee, min_hip, result.image_aspect_ratio,
    )
    return [
        exercise_pb2.PoseDataRequest(
            timestamp_sec=round(f.timestamp - t0, 3),
            # 영상 비율 표식을 같이 싣는다 — 사용자 프레임(세로)과 x 축 눈금을 맞춰 2D 각도를 재기 위해
            joint_coordinates=_landmarks_to_json(f.landmarks, result.image_aspect_ratio),
        )
        for f in frames
    ]


def main(argv: list[str]) -> int:
    """자식 프로세스 진입점. 결과는 `ExtractRequest` 직렬화로 파일에 쓴다 — stdout 은 MediaPipe C++ 로그가 섞여 못 쓴다.

    실패 사유도 `error_message` 로 같은 파일에 담는다. 종료 코드가 0 이 아니면 «사유조차 못 남기고 죽었다» 는 뜻이다.
    """
    from app.grpc import correlation

    correlation.install_log_record_factory()
    correlation.set_correlation_id(os.environ.get("SHADOWFIT_CORRELATION_ID"))
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] [%(cid)s] [기준 추출] %(name)s: %(message)s"
    )
    video_path, result_path = argv
    result = exercise_pb2.ExtractRequest()
    try:
        result.extracted_poses.extend(extract_reference_poses_from_video(video_path))
    except ReferenceExtractionError as e:
        result.error_message = e.message
    except Exception as e:  # noqa: BLE001 — 예상 못 한 오류도 관리자에게 알린다
        logger.exception("[#192] 기준 좌표 추출 중 예외 (%s)", video_path)
        result.error_message = f"{REFERENCE_MSG_UNEXPECTED_PREFIX}{type(e).__name__}"
    with open(result_path, "wb") as f:
        f.write(result.SerializeToString())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
