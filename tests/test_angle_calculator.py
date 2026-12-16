"""각도 계산이 이미지 평면 2D 인지 지킨다 — #217.

MediaPipe z 는 단안 깊이 추정이라 같은 프레임이 3D 로 108°, 2D 로 178° 로 갈렸다(2026-08-15 실측 프레임).
반복 판정 문턱(squat_counter)과 앱의 비교(frontend lib/motion/features.ts)가 모두 2D 기준이라, 누가 z 를 다시 섞으면
판정 자가 바뀐다 — 실영상 6세션 중 3세션의 rep 수가 달라졌다(#217 댓글, 2026-09-19).
"""

import unittest

from app.core.angle_calculator import calculate_angle, extract_angles
from app.models.pose import Landmark

# #217 본문의 선 자세 프레임 — x·y 는 거의 수직선, z 만 발목에서 튄다.
HIP = (0.5294, 0.5446, -0.0168)
KNEE = (0.5315, 0.7389, -0.0637)
ANKLE = (0.5288, 0.9042, 0.1991)


def lm(index: int, p: tuple[float, float, float], z: float | None = None) -> Landmark:
    return Landmark(index=index, x=p[0], y=p[1], z=p[2] if z is None else z, visibility=0.99)


class AngleIs2DTest(unittest.TestCase):
    def test_issue_217_standing_frame_reads_straight(self):
        angle = calculate_angle(lm(23, HIP), lm(25, KNEE), lm(27, ANKLE))
        self.assertGreater(angle, 170.0)  # 3D 로 재면 108.57° 였다

    def test_z_does_not_change_angle(self):
        with_z = calculate_angle(lm(23, HIP), lm(25, KNEE), lm(27, ANKLE))
        for z in (-1.0, 0.0, 0.7):
            flat = calculate_angle(lm(23, HIP, z), lm(25, KNEE, -z), lm(27, ANKLE, z * 3))
            self.assertAlmostEqual(with_z, flat, places=9)

    def test_aspect_ratio_scales_x_only(self):
        # 세로 사진(너비/높이 0.5625)에서 정규화 x 0.2 는 y 0.1125 와 같은 길이 → 보정하면 직각이 된다.
        a, b, c = Landmark(index=0, x=0.5, y=0.3, z=0, visibility=1), Landmark(index=1, x=0.5, y=0.5, z=0, visibility=1), \
            Landmark(index=2, x=0.7, y=0.5, z=0, visibility=1)
        self.assertAlmostEqual(calculate_angle(a, b, c, 0.5625), 90.0, places=3)
        self.assertAlmostEqual(calculate_angle(a, b, c), 90.0, places=3)
        # 대각선은 보정에 따라 달라진다 — x 만 눌리는지 본다.
        d = Landmark(index=3, x=0.7, y=0.3, z=0, visibility=1)
        self.assertAlmostEqual(calculate_angle(d, b, c), 45.0, places=3)
        self.assertGreater(calculate_angle(d, b, c, 0.5625), 45.0)

    def test_extract_angles_ignores_z(self):
        base = [Landmark(index=i, x=0.5, y=0.1 + i * 0.02, z=0.0, visibility=0.99) for i in range(33)]
        noisy = [Landmark(index=p.index, x=p.x, y=p.y, z=(p.index % 5 - 2) * 0.4, visibility=p.visibility) for p in base]
        self.assertEqual(extract_angles(base, "squat"), extract_angles(noisy, "squat"))


if __name__ == "__main__":
    unittest.main()
