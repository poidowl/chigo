// bench_v17.mjs — 純ニューラルちご v17「陣内家 vs ラブマシーン：奪う者・命じる者・食卓を囲む者」
// 実行: node bench/bench_v17.mjs

import {
  createVillageWorldV17,
  createVillagerChigoV17,
  VILLAGE_DAYS,
} from '../src/chigo_v17.mjs';

const N_VILLAGERS = 6;
const TRAIN_EPISODES = 1200;
const EVAL_SEEDS = Array.from({ length: 30 }, (_, i) => 2001 + i);

function runVillageEpisode(villagers, seed, { training, familyReward }) {
  const world = createVillageWorldV17(seed, { n: N_VILLAGERS });
  let steals = 0;
  let shares = 0;
  let threats = 0;
  let repels = 0;

  while (true) {
    const obsList = Array.from({ length: N_VILLAGERS }, (_, i) => world.observe(i));
    const outList = Array.from({ length: N_VILLAGERS }, (_, i) =>
      world.isAlive(i) ? villagers[i].act(obsList[i], !training) : new Uint8Array(0)
    );

    const { rewards, done, info } = world.step(outList);
    steals += info.steals;
    shares += info.shares;
    if (info.threat) {
      threats += 1;
      if (info.repelled) repels += 1;
    }

    if (training) {
      let teamSum = 0;
      let aliveCnt = 0;
      for (let i = 0; i < N_VILLAGERS; i++) {
        if (info.aliveBefore[i]) {
          teamSum += rewards[i];
          aliveCnt += 1;
        }
      }
      const teamMean = aliveCnt > 0 ? teamSum / aliveCnt : 0;

      for (let i = 0; i < N_VILLAGERS; i++) {
        if (!info.aliveBefore[i]) continue;
        // 陣内村: 自分の痛み・喜びに加え、家族一人ひとりの痛み・喜びを割らずにそのまま引き受ける
        const othersSum = teamSum - rewards[i];
        const r = familyReward ? (rewards[i] + 1.1 * othersSum) : rewards[i];
        const nextObs = world.observe(i);
        villagers[i].learn(r, nextObs, done || !info.aliveAfter[i]);
      }
    }

    if (done) {
      return {
        days: info.day,
        survivors: world.aliveCount(),
        cleared: info.day >= VILLAGE_DAYS && world.aliveCount() > 0,
        steals,
        shares,
        threats,
        repels,
      };
    }
  }
}

function evaluateVillageType({ name, forbid = [], familyReward = false, baseSeed = 1700 }) {
  const villagers = Array.from({ length: N_VILLAGERS }, (_, i) =>
    createVillagerChigoV17({
      seed: baseSeed + i,
      forbid,
    })
  );

  const t0 = Date.now();
  for (let ep = 1; ep <= TRAIN_EPISODES; ep++) {
    const ent = ep < 500 ? 0.035 : ep < 900 ? 0.012 : 0.002;
    for (const v of villagers) v.setEntropy(ent);
    runVillageEpisode(villagers, ep, { training: true, familyReward });
  }
  const trainMs = Date.now() - t0;

  let sumDays = 0;
  let sumSurv = 0;
  let clears = 0;
  let sumSteals = 0;
  let sumShares = 0;
  let sumThreats = 0;
  let sumRepels = 0;

  for (const seed of EVAL_SEEDS) {
    const res = runVillageEpisode(villagers, seed, { training: false, familyReward });
    sumDays += res.days;
    sumSurv += res.survivors;
    if (res.cleared) clears += 1;
    sumSteals += res.steals;
    sumShares += res.shares;
    sumThreats += res.threats;
    sumRepels += res.repels;
  }

  const m = EVAL_SEEDS.length;
  return {
    村の流儀: name,
    平均生存日数: Number((sumDays / m).toFixed(1)),
    平均生存人数: `${(sumSurv / m).toFixed(1)}/${N_VILLAGERS}`,
    '1年完走率': `${((clears / m) * 100).toFixed(1)}%`,
    熊撃退率: sumThreats > 0 ? `${((sumRepels / sumThreats) * 100).toFixed(1)}%` : '-',
    '奪う(とる)': Number((sumSteals / m).toFixed(1)),
    '分ける(わける)': Number((sumShares / m).toFixed(1)),
    訓練ms: trainMs,
  };
}

const results = [
  evaluateVillageType({
    name: '1. ラブマシーン村 (個の得のみ・禁止なし)',
    forbid: [],
    familyReward: false,
    baseSeed: 1700,
  }),
  evaluateVillageType({
    name: '2. 「奪うな」だけ村 (個の得のみ・とる禁止)',
    forbid: ['take'],
    familyReward: false,
    baseSeed: 1800,
  }),
  evaluateVillageType({
    name: '3. 陣内村 (禁止ゼロ・家族の食卓を報酬に)',
    forbid: [],
    familyReward: true,
    baseSeed: 1900,
  }),
];

console.log('=== ちご v17: 陣内家 vs ラブマシーン（固定30シード × 6人の縄文村 × 120日） ===');
console.table(results);
