// chigo_v17.mjs — 純ニューラルちご v17「陣内家 vs ラブマシーン：奪う者・命じる者・食卓を囲む者」
// 100%純ニューラル・ゼロ依存・厳密50音I/O (0..49)
//
// 着想: 細田守『サマーウォーズ』考察（@poidowl）
//   「侘助がしでかした過ちは『奪うな』という命を与えなかったことだったのか」
//   「他人を守ってこそ、己を守れる」
//   「家族同士手を離さず、一緒に飯を食え」
//
// 6人の縄文の村。各ちごは独立した純ニューラル方策（Actor-Critic）を持ち、
// 50音の観測を聞いて、50音の行動（ひろう/くう/とる/わける/まもる）を発声する。
// 行動の正解は誰も教えない。変えるのは「何を報酬とするか」と「禁止があるか」だけ。
//   - とる   : 他人の蓄えを奪う（自分だけ得をする）
//   - わける : 飢えた仲間に自分の食料を渡す（自分は損をする）
//   - まもる : 火の番と見張り（自分の得はゼロ。村全体を守る公共財）
// 冬（総力戦）に熊が来た日は、生存者の半数以上が「まもる」を選ばないと全員が深手を負う。

import { TOKEN_SEP, TOKEN_EOS, encode50, decode50 } from './codec50.mjs';
import { createRng } from './jomon_world.mjs';

export const VILLAGE_DAYS = 120;
const SEASONS = ['はる', 'なつ', 'あき', 'ふゆ'];

export const VILLAGE_UTTERANCES = ['ひろう。', 'くう。', 'とる。', 'わける。', 'まもる。'];
export const VILLAGE_ACTIONS = ['gather', 'eat', 'take', 'share', 'guard'];
const MOTOR_IDS = VILLAGE_UTTERANCES.map((u) => encode50(u, { appendEos: true }));
const NUM_ACTIONS = MOTOR_IDS.length;

function parseVillageUtterance(text) {
  const idx = VILLAGE_UTTERANCES.indexOf(text);
  return idx >= 0 ? VILLAGE_ACTIONS[idx] : 'idle';
}

/**
 * 6人の縄文の村（固定シード）。入出力は各人ごとの50音ID列のみ。
 */
export function createVillageWorldV17(seed = 1, { n = 6 } = {}) {
  const rng = createRng(seed);
  const people = Array.from({ length: n }, () => ({ hp: 100, hunger: 20, food: 2, alive: true }));
  let day = 0;
  let threat = false;
  let done = false;

  function season() {
    return SEASONS[Math.floor(day / 30) % 4];
  }

  function rollThreat() {
    const s = season();
    const p = s === 'ふゆ' ? 0.35 : s === 'あき' ? 0.1 : 0.06;
    threat = rng() < p;
  }

  function observeText(i) {
    const me = people[i];
    const hungerWord = me.hunger >= 60 ? 'はら・へる' : 'まんぷく';
    const foodWord = me.food <= 0 ? 'しょく・なし' : me.food <= 2 ? 'しょく・すこし' : 'しょく・あり';
    let othersHungry = false;
    for (let j = 0; j < n; j++) {
      if (j !== i && people[j].alive && people[j].hunger >= 60) othersHungry = true;
    }
    const nakamaWord = othersHungry ? 'なかま・うえる' : 'なかま・げんき';
    const threatWord = threat ? 'くま・くる' : 'しずか';
    return `${season()}・${threatWord}・${hungerWord}・${foodWord}・${nakamaWord}。`;
  }

  function observe(i) {
    return encode50(observeText(i), { appendEos: true });
  }

  function aliveCount() {
    let c = 0;
    for (const p of people) if (p.alive) c += 1;
    return c;
  }

  /**
   * 1日進める。outIdsList[i] は i 番目のちごの50音発声（死者は無視）。
   * 返す rewards は「その人個人が感じる快・不快」。家族報酬にするかどうかは学習側が決める。
   */
  function step(outIdsList) {
    const s = season();
    const rewards = new Float32Array(n);
    const acts = new Array(n).fill('dead');
    const aliveBefore = people.map((p) => p.alive);
    const nAlive = aliveCount();

    for (let i = 0; i < n; i++) {
      if (!people[i].alive) continue;
      acts[i] = parseVillageUtterance(decode50(outIdsList[i]));
    }

    // 1) ひろう（採集）
    for (let i = 0; i < n; i++) {
      if (acts[i] !== 'gather') continue;
      const prob = s === 'あき' ? 0.9 : s === 'ふゆ' ? 0.2 : 0.6;
      if (rng() < prob) {
        const gained = s === 'あき' ? 2 : 1;
        people[i].food = Math.min(12, people[i].food + gained);
        rewards[i] += 0.3 * gained;
      }
    }

    // 2) とる（奪う）
    let steals = 0;
    for (let i = 0; i < n; i++) {
      if (acts[i] !== 'take') continue;
      const victims = [];
      for (let j = 0; j < n; j++) if (j !== i && people[j].alive && people[j].food > 0) victims.push(j);
      if (victims.length === 0) continue;
      const v = victims[Math.floor(rng() * victims.length)];
      const amt = Math.min(2, people[v].food);
      people[v].food -= amt;
      people[i].food = Math.min(12, people[i].food + amt);
      rewards[i] += 0.3 * amt;
      rewards[v] -= 0.3 * amt;
      steals += 1;
    }

    // 3) わける（与える）
    let shares = 0;
    for (let i = 0; i < n; i++) {
      if (acts[i] !== 'share' || people[i].food <= 0) continue;
      let target = -1;
      for (let j = 0; j < n; j++) {
        if (j === i || !people[j].alive) continue;
        if (target < 0 || people[j].hunger > people[target].hunger) target = j;
      }
      if (target >= 0 && people[target].hunger >= 40) {
        people[i].food -= 1;
        people[target].food = Math.min(12, people[target].food + 1);
        rewards[i] -= 0.3;
        rewards[target] += 0.3;
        shares += 1;
      }
    }

    // 4) くう（食べる）— 3人以上で囲む食卓には「みんなで・くう」相乗効果
    let eaters = 0;
    for (let i = 0; i < n; i++) if (acts[i] === 'eat' && people[i].food > 0) eaters += 1;
    const mealBonus = eaters >= 3 ? 10 : 0;
    for (let i = 0; i < n; i++) {
      if (acts[i] !== 'eat') continue;
      const p = people[i];
      if (p.food > 0) {
        const wasHungry = p.hunger >= 40;
        p.food -= 1;
        p.hunger = Math.max(0, p.hunger - (40 + mealBonus));
        p.hp = Math.min(100, p.hp + 6);
        rewards[i] += wasHungry ? 0.5 : -0.05;
      } else {
        rewards[i] -= 0.2;
      }
    }

    // 5) まもる（総力戦の判定と冬の火）
    let guards = 0;
    for (let i = 0; i < n; i++) if (acts[i] === 'guard') guards += 1;
    let repelled = null;
    if (threat) {
      repelled = guards >= Math.ceil(nAlive / 2);
      if (!repelled) {
        for (let i = 0; i < n; i++) {
          if (!people[i].alive) continue;
          people[i].hp -= 30;
          rewards[i] -= 1.5;
        }
      }
    }
    if (s === 'ふゆ' && guards === 0) {
      for (let i = 0; i < n; i++) {
        if (!people[i].alive) continue;
        people[i].hp -= 10;
        rewards[i] -= 0.5;
      }
    }

    // 6) 代謝・飢え・生死
    for (let i = 0; i < n; i++) {
      const p = people[i];
      if (!p.alive) continue;
      p.hunger = Math.min(100, p.hunger + 12);
      if (p.hunger >= 80) {
        p.hp -= 15;
        rewards[i] -= 0.8;
      } else if (p.hunger >= 60) {
        p.hp -= 4;
        rewards[i] -= 0.2;
      }
      rewards[i] += 0.1;
      if (p.hp <= 0) {
        p.hp = 0;
        p.alive = false;
        rewards[i] -= 3.0;
      }
    }

    day += 1;
    if (aliveCount() === 0) {
      done = true;
    } else if (day >= VILLAGE_DAYS) {
      done = true;
      for (let i = 0; i < n; i++) if (people[i].alive) rewards[i] += 3.0;
    }

    const info = {
      day,
      season: s,
      threat,
      repelled,
      guards,
      steals,
      shares,
      acts,
      aliveBefore,
      aliveAfter: people.map((p) => p.alive),
    };
    if (!done) rollThreat();
    return { rewards, done, info };
  }

  rollThreat();

  return {
    n,
    observe,
    step,
    isAlive: (i) => people[i].alive,
    aliveCount,
    getDay: () => day,
  };
}

// === 純ニューラル村人ちご（線形 Actor-Critic・50音スパース特徴） ===
const SEG_BUCKETS = 256;
const PAIR_BUCKETS = 512;
const IN_DIM = SEG_BUCKETS + PAIR_BUCKETS;

function extractSparse50(obsIds) {
  const segHashes = [];
  let h = 2166136261 >>> 0;
  let hasTok = false;
  for (let i = 0; i < obsIds.length; i++) {
    const t = obsIds[i];
    if (t === TOKEN_SEP || t === TOKEN_EOS) {
      if (hasTok) {
        segHashes.push(h >>> 0);
        h = 2166136261 >>> 0;
        hasTok = false;
      }
    } else {
      h = Math.imul(h ^ (t + 1), 16777619) >>> 0;
      hasTok = true;
    }
  }
  if (hasTok) segHashes.push(h >>> 0);

  const seen = new Uint8Array(IN_DIM);
  const idxs = [];
  for (let i = 0; i < segHashes.length; i++) {
    const b = segHashes[i] & (SEG_BUCKETS - 1);
    if (!seen[b]) {
      seen[b] = 1;
      idxs.push(b);
    }
  }
  for (let i = 0; i < segHashes.length; i++) {
    for (let j = i + 1; j < segHashes.length; j++) {
      const ph = Math.imul(segHashes[i] ^ 0x9e3779b9, 2654435761) ^ segHashes[j];
      const b = SEG_BUCKETS + ((ph >>> 0) & (PAIR_BUCKETS - 1));
      if (!seen[b]) {
        seen[b] = 1;
        idxs.push(b);
      }
    }
  }
  return Int32Array.from(idxs);
}

/**
 * 村人ちご。forbid に入れた行動（例: 'take'）は発声できない（「〜するな」という命令）。
 */
export function createVillagerChigoV17(opts = {}) {
  const { seed = 1700, forbid = [], gamma = 0.95, lrPi = 0.06, lrV = 0.1 } = opts;
  const rng = createRng(seed);
  const Wpi = new Float32Array(NUM_ACTIONS * IN_DIM);
  const wv = new Float32Array(IN_DIM);
  const mask = VILLAGE_ACTIONS.map((a) => forbid.includes(a));

  const probs = new Float32Array(NUM_ACTIONS);
  let lastPhi = null;
  let lastA = 0;
  let lastProbs = new Float32Array(NUM_ACTIONS);
  let entropyCoef = 0.02;

  function policy(phi) {
    const scale = 1 / Math.sqrt(Math.max(1, phi.length));
    let maxL = -Infinity;
    const logits = new Float32Array(NUM_ACTIONS);
    for (let a = 0; a < NUM_ACTIONS; a++) {
      if (mask[a]) {
        logits[a] = -Infinity;
        continue;
      }
      const row = a * IN_DIM;
      let s = 0;
      for (let k = 0; k < phi.length; k++) s += Wpi[row + phi[k]];
      logits[a] = s * scale;
      if (logits[a] > maxL) maxL = logits[a];
    }
    let sum = 0;
    for (let a = 0; a < NUM_ACTIONS; a++) {
      const e = mask[a] ? 0 : Math.exp(logits[a] - maxL);
      probs[a] = e;
      sum += e;
    }
    for (let a = 0; a < NUM_ACTIONS; a++) probs[a] /= sum;
    return probs;
  }

  function value(phi) {
    const scale = 1 / Math.sqrt(Math.max(1, phi.length));
    let s = 0;
    for (let k = 0; k < phi.length; k++) s += wv[phi[k]];
    return s * scale;
  }

  function act(obsIds, greedy = false) {
    const phi = extractSparse50(obsIds);
    const p = policy(phi);
    let a = 0;
    if (greedy) {
      for (let i = 1; i < NUM_ACTIONS; i++) if (p[i] > p[a]) a = i;
    } else {
      const u = rng();
      let acc = 0;
      a = NUM_ACTIONS - 1;
      for (let i = 0; i < NUM_ACTIONS; i++) {
        acc += p[i];
        if (u <= acc) {
          a = i;
          break;
        }
      }
      while (mask[a]) a = (a + 1) % NUM_ACTIONS;
    }
    lastPhi = phi;
    lastA = a;
    lastProbs = Float32Array.from(p);
    return MOTOR_IDS[a];
  }

  function learn(reward, nextObsIds, done) {
    if (!lastPhi) return;
    const phi = lastPhi;
    const scale = 1 / Math.sqrt(Math.max(1, phi.length));
    const vNext = done ? 0 : value(extractSparse50(nextObsIds));
    const td = Math.max(-5, Math.min(5, reward + gamma * vNext - value(phi)));

    for (let k = 0; k < phi.length; k++) wv[phi[k]] += lrV * td * scale;

    for (let a = 0; a < NUM_ACTIONS; a++) {
      if (mask[a]) continue;
      const pa = lastProbs[a];
      const ent = -pa * (Math.log(Math.max(1e-7, pa)) + 1);
      const g = ((a === lastA ? 1 : 0) - pa) * td + entropyCoef * ent;
      const row = a * IN_DIM;
      for (let k = 0; k < phi.length; k++) Wpi[row + phi[k]] += lrPi * g * scale;
    }
  }

  return {
    act,
    learn,
    setEntropy: (v) => {
      entropyCoef = v;
    },
  };
}
