# 설치와 gRPC 코드 생성은 이 단계에서 끝낸다 — 생성기(grpcio-tools)는 실행할 때 쓰지 않아 최종 이미지에 넣지 않는다.
FROM python:3.12-slim AS builder
WORKDIR /build
# requirements.txt 는 requirements.in 을 정확한 버전 + 해시로 푼 고정본이다(§1-27, scripts/lock_requirements.sh).
# --require-hashes: 해시가 없는 줄·다른 파일이 오면 설치를 멈춘다 — 같은 커밋이면 언제 구워도 같은 패키지가 들어간다.
COPY ai-server/requirements.txt .
# mediapipe 가 의존성으로 적었지만 우리가 쓰는 길(mp.solutions.pose)에서는 안 불리는 것을 뺀다.
#   jax·jaxlib(와 그 하위 ml-dtypes·opt-einsum·scipy): mediapipe 의 생성형 AI 모델 변환 도구만 쓴다.
#   opencv-contrib-python: opencv-python-headless 와 같은 cv2 폴더에 겹쳐 깔린다. headless 하나면 된다.
#   sentencepiece·sounddevice(와 그 하위 cffi·pycparser): mediapipe 의 글·소리 기능만 쓴다.
# 우리가 적었지만 서버가 실행 중에 안 쓰는 것도 뺀다.
#   httpx(와 httpcore·certifi): scripts/ 와 시험만 쓴다. python-multipart: 파일·폼을 받는 API 가 없다.
#   watchfiles·websockets: uvicorn[standard] 가 가져온다. --reload 와 웹소켓을 쓰지 않는다.
#   grpcio-tools(와 setuptools): 아래에서 코드를 만들 때만 쓴다. 그래서 /install 밖에 따로 깐다.
# 고정 목록(requirements.txt)은 그대로 두고 설치할 때만 거른다. 목록에 모든 하위 의존성이 적혀 있어 --no-deps 로 빠지는 것은 없다.
# 뺄 이름이 목록에서 사라지면(mediapipe 를 올리는 날) awk 가 실패해 빌드가 멈춘다.
RUN awk -v drop="jax jaxlib ml-dtypes opt-einsum scipy opencv-contrib-python \
      sentencepiece sounddevice cffi pycparser httpx httpcore certifi python-multipart watchfiles websockets \
      grpcio-tools setuptools" \
      'BEGIN { n = split(drop, a, " "); for (i = 1; i <= n; i++) d[a[i]] = 1 } \
       /^[A-Za-z0-9]/ { split($0, p, "=="); skip = (p[1] in d); if (skip) hit++ } \
       !skip { print } END { if (hit != n) exit 1 }' requirements.txt > /tmp/requirements.image.txt && \
    pip install --no-cache-dir --no-deps --require-hashes --prefix=/install -r /tmp/requirements.image.txt
# 코드 생성에 필요한 것만 이 단계에 깐다. 버전·해시는 같은 고정 목록에서 고른다.
RUN awk -v want="grpcio-tools setuptools grpcio protobuf typing-extensions" \
      'BEGIN { n = split(want, a, " "); for (i = 1; i <= n; i++) w[a[i]] = 1 } \
       /^[A-Za-z0-9]/ { split($0, p, "=="); keep = (p[1] in w); if (keep) hit++ } \
       keep { print } END { if (hit != n) exit 1 }' requirements.txt > /tmp/requirements.gen.txt && \
    pip install --no-cache-dir --no-deps --require-hashes -r /tmp/requirements.gen.txt
# 커밋된 exercise_pb2*.py 를 쓰지 않고 이미지에서 다시 생성한다 — 계약 원본이 진실이다.
# (커밋본은 로컬 실행·pytest 용이고, CI 가 원본에서 재생성한 것과 같은지 검사한다)
COPY proto/ /proto/
RUN mkdir /gen && python -m grpc_tools.protoc -I/proto --python_out=/gen --grpc_python_out=/gen /proto/exercise.proto

FROM python:3.12-slim

WORKDIR /app

# 시스템 의존성 (OpenCV용)
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

COPY --from=builder /install/ /usr/local/

# 빌드 컨텍스트는 저장소 루트다(compose: context: . / dockerfile: ai-server/Dockerfile) —
# gRPC 계약 proto/exercise.proto 가 backend 와 한 벌이라 서비스 폴더 밖에 있다.
COPY ai-server/ .
COPY --from=builder /gen/ .

EXPOSE 8000 8001 8002 8585 8586 8587

# 3개 워커를 각자 다른 포트로 띄운다 (entrypoint.sh 참고 — SO_REUSEPORT 공유 포트는 세션별 sticky routing이 안 됨, 2026-08-26 실측)
COPY ai-server/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

# root 로 돌지 않는다(2026-12-11, 보안 점검) — 앱이 뚫려도 컨테이너 안 root 권한·호스트 볼륨 전체 쓰기를 얻지 못하게.
# UID/GID 10001 은 세 이미지(backend·ai-server·admin-web) 공통이다. 쓰기가 필요한 호스트 폴더(피드 사진·기준 영상)는
# infra/host/deploy.sh 가 이 번호로 소유자를 맞춘다 — 번호를 바꾸면 거기도 같이 바꾼다.
# HOME=/tmp: 라이브러리 캐시(~/.cache 등)가 쓸 곳. 집 폴더 없는 사용자라 기본값이면 쓰기에 실패한다.
RUN groupadd --gid 10001 app && useradd --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app
# 못 보낸 결과를 남기는 폴더(app/grpc/result_spool.py). 이름 있는 볼륨은 처음 만들어질 때 이 폴더의 소유자를 물려받는다 — 여기서
# 만들어 두지 않으면 볼륨이 root 소유가 되어 쓰지 못한다.
RUN install -d -o 10001 -g 10001 -m 700 /var/spool/shadowfit-ai
ENV HOME=/tmp
USER 10001:10001
# 위에서 뺀 패키지가 정말 필요 없는지 빌드에서 확인한다 — 서버는 mediapipe 를 첫 영상 추출 때에야 불러와서, 여기서 안 보면 운영에서 드러난다.
RUN INTERNAL_API_TOKEN=build-check python -c "import numpy as np; import app.main; from app.core.mediapipe_detector import mp; import app.core.video_processor; p = mp.solutions.pose.Pose(model_complexity=1); p.process(np.zeros((256, 256, 3), np.uint8)); p.close()"
CMD ["/entrypoint.sh"]
