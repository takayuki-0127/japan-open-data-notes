"""照らし合わせ：だれがどの輪にいるかを、人の集まりのまま1回ずつ動かす素朴な作り。共通の場のコードと同じ乱数を使う。"""
import numpy as np
from common import FIELD_SEED, RUNS, PEOPLE, MINUTES, LEAVE, ACT, CAP, SPLIT_AT, SPLIT_P


def plain_party(which, pairs=0, cap=CAP, host_every=None, host_pick="any", extra_seed=None):
    """会 which（番号の並び）を1回ずつ動かし、同じ輪にいた分・1人でいた分・分ごとの輪の数・案内した延べ人数を返す"""
    U = PEOPLE - pairs; w = [1] * (U - pairs) + [2] * pairs; heads = lambda c: sum(w[i] for i in c)
    rng = np.random.default_rng([FIELD_SEED, 0]); ex = np.random.default_rng([extra_seed, 1]) if host_every else None
    state = {r: [[i] for i in range(U)] for r in which}
    together = {r: np.zeros((U, U), int) for r in which}; alone = {r: [0] * U for r in which}; circles = {r: [] for r in which}; guided = dict.fromkeys(which, 0)
    for t in range(1, MINUTES + 1):
        draws = rng.random((6, RUNS, U)); host = ex.random((RUNS, U)) if host_every and t % host_every == 0 else None
        for r in which:
            leave, act, order, pick, side, split = draws[:, r]; groups = state[r]; free = [c[0] for c in groups if len(c) == 1]
            # 1. 抜ける
            new = []
            for c in groups:
                out = [i for i in c if len(c) > 1 and leave[i] < LEAVE]; stay = [i for i in c if i not in out]
                new += [[i] for i in out] + ([stay] if stay else [])
            # 2. 分かれる
            groups = []
            for c in new:
                if len(c) > 1 and heads(c) >= SPLIT_AT and split[min(c)] < SPLIT_P:
                    line = sorted(c, key=lambda i: side[i]); go = []
                    while heads(go) + w[line[0]] <= heads(c) // 2:
                        go.append(line.pop(0))
                    groups += [go, line]
                else:
                    groups.append(c)
            groups = {min(c): c for c in groups}
            # 3. 声をかける（空きのある先にいる人を1人ずつ並べ、その中から1人を選ぶ）
            for i in sorted((i for i in free if act[i] < ACT), key=lambda i: order[i]):
                if len(groups.get(i, [0, 0])) != 1:
                    continue
                people = [k for k in sorted(groups) if k != i and heads(groups[k]) + w[i] <= cap for _ in range(heads(groups[k]))]
                if people:
                    groups[people[int(pick[i] * len(people))]].append(i); del groups[i]
            # 世話役の案内
            if host is not None:
                for i in range(U):
                    if groups.get(i) != [i]:
                        continue
                    room = [k for k in sorted(groups) if len(groups[k]) > 1 and heads(groups[k]) + w[i] <= cap]
                    if host_pick == "small" and room:
                        least = min(heads(groups[k]) for k in room); room = [k for k in room if heads(groups[k]) == least]
                    if room:
                        groups[room[int(host[r, i] * len(room))]].append(i); del groups[i]; guided[r] += 1
            # 4. 数える
            state[r] = list(groups.values()); circles[r].append(sum(len(c) > 1 for c in state[r]))
            for c in state[r]:
                if len(c) == 1:
                    alone[r][c[0]] += 1
                for i in c:
                    for j in c:
                        together[r][i, j] += i != j
    return together, alone, circles, guided


def agree(p, runs, **kw):
    """共通の場のコードの結果 p と、前の runs 回の会を照らす"""
    together, alone, circles, guided = plain_party(range(runs), **kw)
    same = {"together": all((p["together"][r] == together[r]).all() for r in range(runs)), "alone": all(p["alone"][r].tolist() == alone[r] for r in range(runs)),
            "circles": all(p["circles"][r].tolist() == circles[r] for r in range(runs)), "guided": all(int(p["guided"][r]) == guided[r] for r in range(runs))}
    return {"parties": runs, **{k: bool(v) for k, v in same.items()}}
