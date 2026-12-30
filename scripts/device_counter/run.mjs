// compare.py 가 부른다: 표준 입력으로 [{aspect, frames}] 를 받아 판마다의 사건과 걸린 시간을 낸다.
import { readFileSync } from 'node:fs';
import { DeviceSession } from './counter.mjs';

const runs = JSON.parse(readFileSync(0, 'utf8'));
let frames = 0;
const started = performance.now();
const events = runs.map(({ aspect, frames: list }) => {
  const session = new DeviceSession();
  frames += list.length;
  return list.flatMap((f) => session.push(f, aspect));
});
const ms = performance.now() - started;
process.stdout.write(JSON.stringify({ events, frames, us_per_frame: (ms * 1000) / frames }));
