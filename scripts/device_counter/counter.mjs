// 스쿼트 횟수 세기를 휴대폰에서 하면 서버와 같은가 — 비교용 시제품 (#1480). 앱에 넣지 않는다.
//
// 옮긴 것: app/core/squat_counter.py · stance.py · pose_filter.LiveTargetContinuity · pose_frames._process_batch 의 순서.
// 안 옮긴 것: 싱크로율(DTW), 자세 결함, 런지, 하프 깊이, 초당 장수 제한(서버 남용 방어), 재부착 뒤 시계 보정.
// 서버 규칙이 바뀌면 이 파일은 낡는다. compare.py 가 어긋난 곳을 찾는다.

const T = {
  standingKnee: 160, standingHip: 160, bottomKnee: 100, bottomHip: 150, standingKneeMargin: 8, initialHipMargin: 10,
  bottomKneeMargin: 15, bottomDwellMargin: 5, minHipDrop: 0.25, hipReturnTolerance: 0.3, ankleOutlierGraceSec: 0.7, lostGraceSec: 0.5,
  minActiveSec: 0.4, standingConfirmSec: 0.2, bottomConfirmSec: 0.12, maxBottomSec: 8, maxGapSec: 1.2,
  smoothingSec: 0.12, visibility: 0.55, ankleTolerance: 0.35,
};
const VIEW_HIDDEN_MIN_HIP_DROP = 0.35;
const VIEW_HIDDEN_MIN_KNEE = 139;
const TRUNK_FOLD_TILT = 70;
const SPLIT_MIN_RATIO = 0.74;
const SPLIT_MIN_THIGH_ASYMMETRY = 25;
const MSG = {
  trunk: '상체가 많이 숙여져 세지 못했어요. 가슴을 들고 무릎을 굽혀 앉아보세요.',
  view: '무릎이 굽는 모습이 잘 안 보여 세지 못했어요. 카메라에 45도로 서서 다시 해보세요.',
  shallow: '이번 동작에서 충분히 내려간 장면을 확인하지 못했어요.',
  split: '런지 자세로 인식돼 이번 동작은 세지 않았어요.',
  counted: '스쿼트 깊이를 확인하고 1회 기록했어요.',
};
const MIN_CAPTURE_GAP_MS = 20;
const ASPECT_TOLERANCE = 0.02;
const MAX_TORSO_SHIFT_X = 0.35;
const MAX_TORSO_SCALE_RATIO = 2;
const CHAINS = [[11, 23, 25, 27], [12, 24, 26, 28]]; // 어깨·골반·무릎·발목, 왼쪽·오른쪽

const deg = (r) => (r * 180) / Math.PI;
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const mean = (xs) => xs.reduce((s, x) => s + x, 0) / xs.length;

function angle(a, b, c) {
  const u = [a[0] - b[0], a[1] - b[1]];
  const v = [c[0] - b[0], c[1] - b[1]];
  const norm = Math.hypot(...u) * Math.hypot(...v);
  if (norm < 1e-8) return null;
  return deg(Math.acos(Math.max(-1, Math.min(1, (u[0] * v[0] + u[1] * v[1]) / norm))));
}

const thighTilt = (hip, knee) => deg(Math.atan2(Math.abs(hip[0] - knee[0]), Math.abs(knee[1] - hip[1])));

/** 좌표 33개([x, y, z, visibility]) → 판정에 쓰는 값. 보이는 다리가 없으면 null. */
function observe(lm, aspect) {
  const p = {};
  const valid = [];
  CHAINS.forEach((chain, side) => {
    if (chain.some((i) => !lm[i].every(Number.isFinite) || lm[i][3] < T.visibility)) return;
    for (const i of chain) p[i] = [lm[i][0] * aspect, lm[i][1]];
    const knee = angle(p[chain[1]], p[chain[2]], p[chain[3]]);
    const hip = angle(p[chain[0]], p[chain[1]], p[chain[2]]);
    if (knee !== null && hip !== null) valid.push({ side, knee, hip });
  });
  if (!valid.length) return null;
  const center = (joint) => [0, 1].map((axis) => mean(valid.map((v) => p[CHAINS[v.side][joint]][axis])));
  const shoulder = center(0);
  const hip = center(1);
  const torso = dist(shoulder, hip);
  if (torso < 1e-8) return null;
  const bySide = (key) => [0, 1].map((s) => (valid.find((v) => v.side === s) ?? valid[0])[key]);
  let split = false;
  if (valid.length === 2) {
    const ratio = Math.abs(p[27][0] - p[28][0]) / torso;
    split = ratio >= SPLIT_MIN_RATIO
      && Math.abs(thighTilt(p[23], p[25]) - thighTilt(p[24], p[26])) >= SPLIT_MIN_THIGH_ASYMMETRY;
  }
  return {
    knees: bySide('knee'), hips: bySide('hip'), hipHeight: hip[1], ankles: [p[27] ?? null, p[28] ?? null], torso,
    tilt: Math.abs(deg(Math.atan2(shoulder[0] - hip[0], hip[1] - shoulder[1]))),
    visible: [0, 1].map((s) => valid.some((v) => v.side === s)), split,
  };
}

export class SquatCounter {
  repCount = 0;
  rejectedCount = 0;
  lastTime = null;

  constructor() {
    this.invalidate();
  }

  /** 진행 중 시도만 버린다. 센 횟수와 시각은 남긴다. */
  invalidate() {
    this.stage = 'waiting_for_standing';
    this.standingSince = this.startedAt = this.bottomSince = this.bottomBandSince = null;
    this.filtered = this.anchors = this.topHip = this.ankleOutlierSince = this.lostSince = null;
    this.tracked = [false, false];
    this.#clearAttempt();
    this.coaching = this.rejected = null;
  }

  /** 사람이나 다리를 놓친 장. 잠깐이면 그 장이 오지 않은 것처럼 두고 회차를 지킨다. @returns {boolean} 지켰는가 */
  lose(now) {
    this.coaching = this.rejected = null;
    if (this.stage !== 'waiting_for_standing' && this.lastTime !== null && now - this.lastTime <= T.maxGapSec) {
      this.lostSince ??= now;
      if (now - this.lostSince <= T.lostGraceSec) return true;
    }
    this.lastTime = now;
    this.invalidate();
    return false;
  }

  #clearAttempt() {
    this.maxHipDrop = 0;
    this.minKnee = 180;
    this.maxTilt = 0;
    this.split = false;
  }

  #anchor(o) {
    this.anchors = o.ankles;
    this.scale = o.torso;
  }

  /** @returns {{seen: boolean, completed: boolean}} */
  update(lm, now, aspect) {
    this.coaching = this.rejected = null;
    const none = { seen: false, completed: false };
    const seen = { seen: true, completed: false };
    if (this.lastTime !== null && now <= this.lastTime) return none;
    const dt = this.lastTime === null ? 0 : now - this.lastTime;
    if (dt > T.maxGapSec) this.invalidate();
    let o = observe(lm, aspect);
    if (!o) {
      this.lose(now);
      return none;
    }
    this.lastTime = now;
    this.lostSince = null;
    let knee = mean(o.knees);
    let hip = mean(o.hips);
    if (this.anchors) {
      const shared = this.tracked.map((was, i) => was && o.visible[i]);
      if (!shared.some(Boolean)) {
        this.invalidate();
        return seen;
      }
      if (this.stage === 'ready' && knee >= T.standingKnee && hip >= T.standingHip && this.topHip !== null
          && o.hipHeight - this.topHip <= T.hipReturnTolerance * this.scale) {
        this.#anchor(o);
        this.ankleOutlierSince = null;
      }
      const moved = o.ankles.some((a, i) => a && this.anchors[i] && o.visible[i]
        && dist(a, this.anchors[i]) > T.ankleTolerance * this.scale);
      if (moved) {
        if (this.ankleOutlierSince === null) this.ankleOutlierSince = now;
        else if (now - this.ankleOutlierSince >= T.ankleOutlierGraceSec) this.invalidate();
        return none;
      }
      this.ankleOutlierSince = null;
      this.tracked = shared;
    }

    if (this.filtered) {
      const alpha = 1 - Math.exp(-dt / T.smoothingSec);
      const mix = (a, b) => a + alpha * (b - a);
      const prev = this.filtered;
      o = { ...o, knees: o.knees.map((v, i) => mix(prev.knees[i], v)), hips: o.hips.map((v, i) => mix(prev.hips[i], v)),
        hipHeight: mix(prev.hipHeight, o.hipHeight) };
      knee = mean(o.knees);
      hip = mean(o.hips);
    }
    this.filtered = o;

    const straight = knee >= T.standingKnee - T.standingKneeMargin;
    let standing = straight && hip >= T.standingHip - T.initialHipMargin;
    let bottom = false;
    if (this.topHip !== null) {
      const drop = o.hipHeight - this.topHip;
      standing = straight && drop <= T.hipReturnTolerance * this.scale;
      bottom = knee <= T.bottomKnee + T.bottomKneeMargin && hip <= T.bottomHip && drop >= T.minHipDrop * this.scale;
    }

    if (this.stage === 'waiting_for_standing') {
      if (standing) {
        this.stage = 'ready';
        this.#anchor(o);
        this.topHip = o.hipHeight;
        this.tracked = o.visible;
      } else this.standingSince = null;
      return seen;
    }
    if (this.stage === 'ready') {
      if (standing) this.topHip = 0.9 * this.topHip + 0.1 * o.hipHeight;
      else {
        this.stage = 'descending';
        this.startedAt = now;
        this.standingSince = this.bottomSince = this.bottomBandSince = null;
        this.#clearAttempt();
      }
    }
    if (this.stage !== 'ready' && Math.min(...o.knees) <= T.bottomKnee + T.bottomKneeMargin && o.split) this.split = true;

    if (this.stage === 'descending') this.#descending(o, now, knee, standing, bottom);
    else if (this.stage === 'bottom') return { seen: true, completed: this.#bottom(o, now, dt, knee, hip, standing, bottom) };
    return seen;
  }

  #descending(o, now, knee, standing, bottom) {
    this.maxHipDrop = Math.max(this.maxHipDrop, o.hipHeight - this.topHip);
    this.minKnee = Math.min(this.minKnee, knee);
    this.maxTilt = Math.max(this.maxTilt, o.tilt);
    if (!bottom) this.bottomSince = null;
    else if (this.bottomSince === null) this.bottomSince = now;
    else if (now - this.bottomSince >= T.bottomConfirmSec) {
      this.stage = 'bottom';
      this.bottomBandSince = this.bottomSince;
      this.bottomSince = null;
    }
    if (!standing) return;
    if (now - this.startedAt >= T.minActiveSec && this.maxHipDrop >= T.minHipDrop * this.scale) {
      const hidden = this.maxHipDrop >= VIEW_HIDDEN_MIN_HIP_DROP * this.scale && this.minKnee > VIEW_HIDDEN_MIN_KNEE;
      this.coaching = this.maxTilt >= TRUNK_FOLD_TILT ? MSG.trunk : hidden ? MSG.view : MSG.shallow;
      this.rejectedCount += 1;
      this.rejected = 'DEPTH_NOT_CONFIRMED';
    }
    this.stage = 'ready';
    this.topHip = o.hipHeight;
    this.split = false;
  }

  #bottom(o, now, dt, knee, hip, standing, bottom) {
    if (bottom && this.bottomBandSince === null) this.bottomBandSince = now;
    if (bottom && now - this.bottomBandSince > T.maxBottomSec) {
      this.invalidate();
      return false;
    }
    if (!bottom) this.bottomBandSince = null;
    if (!standing) {
      this.standingSince = null;
      return false;
    }
    if (this.standingSince === null) this.standingSince = now;
    const confirmed = now - this.standingSince >= T.standingConfirmSec || dt >= T.standingConfirmSec;
    if (!confirmed || now - this.startedAt < T.minActiveSec) return false;

    const split = this.split;
    this.stage = 'ready';
    this.topHip = o.hipHeight;
    this.#anchor(o);
    this.tracked = o.visible;
    this.standingSince = this.bottomSince = this.bottomBandSince = this.startedAt = null;
    this.#clearAttempt();
    if (split) {
      this.coaching = MSG.split;
      this.rejectedCount += 1;
      this.rejected = 'SPLIT_STANCE';
      return false;
    }
    this.repCount += 1;
    this.coaching = MSG.counted;
    return true;
  }
}

/** 몸통 중심이 옆으로 튀거나 크기가 확 바뀌면 다른 사람으로 본다. */
class TargetContinuity {
  last = null;

  check(lm, aspect) {
    const [ls, rs, lh, rh] = [11, 12, 23, 24].map((i) => lm[i]);
    if ([ls, rs, lh, rh].some((p) => p[3] < 0.5)) return true;
    const sx = (ls[0] + rs[0]) / 2;
    const hx = (lh[0] + rh[0]) / 2;
    const length = Math.hypot((sx - hx) * aspect, (ls[1] + rs[1]) / 2 - (lh[1] + rh[1]) / 2);
    if (length <= 1e-6) return true;
    const prev = this.last;
    this.last = { x: (sx + hx) / 2, length };
    if (!prev) return true;
    if (Math.abs(this.last.x - prev.x) > MAX_TORSO_SHIFT_X) return false;
    const ratio = length / prev.length;
    return ratio >= 1 / MAX_TORSO_SCALE_RATIO && ratio <= MAX_TORSO_SCALE_RATIO;
  }
}

/** 프레임을 한 장씩 넣고 사건을 받는다 — 서버 `POST /pose/frames` 의 판정 순서와 같다. */
export class DeviceSession {
  counter = new SquatCounter();
  #continuity = new TargetContinuity();
  #t0 = null;
  #last = null;
  #aspect = null;

  /** @returns {{t_ms: number, type: string, reason?: string, message?: string, rep_count?: number}[]} */
  push({ t_ms: tMs, lm }, aspect) {
    if (this.#last !== null && tMs - this.#last < MIN_CAPTURE_GAP_MS) return [];
    if (this.#aspect !== null && Math.abs(aspect - this.#aspect) > ASPECT_TOLERANCE) return [];
    this.#t0 ??= tMs;
    this.#aspect ??= aspect;
    this.#last = tMs;
    const now = (tMs - this.#t0) / 1000;
    if (!lm) {
      if (!this.counter.lose(now)) this.#continuity.last = null;
      return [];
    }
    if (!this.#continuity.check(lm, aspect)) {
      this.counter.invalidate();
      return [];
    }
    const { counter } = this;
    const { seen, completed } = counter.update(lm, now, aspect);
    if (!seen) return [];
    const out = [];
    if (counter.coaching) out.push({ t_ms: tMs, type: 'COACHING', message: counter.coaching });
    if (counter.rejected) out.push({ t_ms: tMs, type: 'REJECTED', reason: counter.rejected, rep_count: counter.repCount });
    if (completed) out.push({ t_ms: tMs, type: 'REP_COMPLETED', rep_count: counter.repCount });
    return out;
  }
}
