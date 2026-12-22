"""2750 同じ人が続けて出ないよう試合の間に15分の休みを置くと、空いた台から始める進め方で終わる時刻は何分延びるのか？（大会の進行表）

企画163の共通の場（場の種2745、1,000大会、64人の勝ち抜き・台8つ）で、空いた台から始める進め方に15分の休みを足し、足さないときと大会ごとに比べる。
延びがちょうど60分（15分×4回）になる大会が多い理由を、次の2つで確かめる。
① 終わる時刻を決めた試合の列（いちばん遅い試合から、始まりを決めた試合へさかのぼる）で、休みが何回入ったか、休みなしのときと同じ試合の列かを数える。
② 休みを「2回戦の前だけ」「3回戦から後の前だけ」に置いて流す。
確かめ：休み10・30分、台4・16、回ごとにそろえる進め方で休み15分、場の作り直し（seed 2750×100＋1〜5）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, durations, run_ko, finish, round_ends, ko_structure, field_check, FIELD_EXPECTED, q_inv,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, LIGHT)

NO = 2750
REST = 15.0
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画163の共通の場、乱数 seed 2745"
R4 = lambda x, nd=4: round_half_up(x, nd)
EPS = 1e-9


def stats(x):
    return {"mean": R4(x.mean()), "sd": R4(x.std()), "min": R4(x.min()), "q10": R4(q_inv(x, .1)), "q50": R4(q_inv(x, .5)),
            "q90": R4(q_inv(x, .9)), "max": R4(x.max())}


def last_chain(R, rest):
    """終わる時刻を決めた試合の列（早い順）と、その中で休みが始まりを決めた試合の回（1〜6）のリスト。
    始まり＝前の2試合の遅い方の終わり＋休み なら、その前の試合へ（休み1回）。そうでなければ同じ台の前の試合へ（休み0回）。
    どの大会でも、列の試合の長さの合計＋休み×回数＝終わる時刻 になる。"""
    S, E, B, st = R["start"], R["end"], R["board"], R["st"]
    paths, rests = [], []
    for t in range(S.shape[0]):
        m = int(E[t].argmax()); p = [m]; q = []
        while S[t, m] > EPS:
            a, b = (int(v) for v in st["feed"][m])
            if a >= 0 and abs(max(E[t, a], E[t, b]) + rest - S[t, m]) < EPS:
                q.append(int(st["rnd"][m]) + 1)
                m = a if E[t, a] >= E[t, b] else b
            else:
                m = int(np.where((B[t] == B[t, m]) & (np.abs(E[t] - S[t, m]) < EPS))[0][0])
            p.append(m)
        paths.append(p[::-1]); rests.append(q[::-1])
    return paths, rests


def run_free_rest_by_round(D, rest_by_round, boards=8):
    """空いた台から始める進め方（common.run_ko の mode="free" と同じ決まり）で、休みの長さを回ごとに変えられるようにしたもの。
    rest_by_round[r]：回 r（0から）の試合の前に置く休み（分）。返り値：試合の終わり（大会×試合）"""
    st = ko_structure(); feed = st["feed"].tolist(); rnd = st["rnd"].tolist(); M = st["M"]
    E = np.zeros((len(D), M))
    for t in range(len(D)):
        d = D[t].tolist(); free = [0.0] * boards; end = [None] * M; left = list(range(M))
        while left:
            tb = min(free); b = free.index(tb); best, br = -1, np.inf
            for m in left:
                a, c = feed[m]
                if a >= 0 and (end[a] is None or end[c] is None):
                    continue
                ready = 0.0 if a < 0 else max(end[a], end[c]) + rest_by_round[rnd[m]]
                if ready < br - 1e-12:
                    best, br = m, ready
            end[best] = free[b] = max(tb, br) + d[best]; left.remove(best)
        E[t] = end
    return E


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def compare(d, rest, boards=8):
    """休みなし・休みありを流し、延びと、休みありの列の休みの回数・列が同じかを返す"""
    A, B = run_ko(d, mode="free", boards=boards), run_ko(d, mode="free", boards=boards, rest=rest)
    pa, _ = last_chain(A, 0.0); pb, qb = last_chain(B, rest)
    k = np.array([len(q) for q in qb]); same = np.array([x == y for x, y in zip(pa, pb)])
    err = max(abs(d[t, p].sum() + rest * k[t] - finish(B)[t]) for t, p in enumerate(pb))
    return A, B, finish(B) - finish(A), k, same, qb, err


def case_row(nm, ext, k, same, rest):
    r = {"case": nm, "rest_min": rest, "extension": R4(ext.mean()), "q10": R4(q_inv(ext, .1)), "q90": R4(q_inv(ext, .9))}
    for n in (2, 3, 4, 5):
        r[f"exact_{n}rests_tours"] = int((np.abs(ext - n * rest) < EPS).sum())
    for n in (2, 3, 4, 5):
        r[f"chain_{n}rests_tours"] = int((k == n).sum())
    r["same_chain_tours"] = int(same.sum())
    return r


def main():
    t0 = time.time()
    F = make_field(); D = durations(F)
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    A, B, ext, k, same, qb, err = compare(D, REST)
    is60 = np.abs(ext - 60) < EPS
    byk = []
    for n in sorted(set(k.tolist())):
        for s in (True, False):
            ix = (k == n) & (same == s)
            if ix.any():
                byk.append({"rests_in_chain": n, "same_chain_as_no_rest": s, "tours": int(ix.sum()), "ext_mean": R4(ext[ix].mean()),
                            "ext_min": R4(ext[ix].min()), "ext_max": R4(ext[ix].max()), "exact_60_tours": int((ix & is60).sum())})
    where = [{"round": r, "tours_with_rest_in_chain": int(sum(r in q for q in qb))} for r in range(2, 7)]
    re_ = (round_ends(B) - round_ends(A)).mean(0)

    # ② 休みを置く所を分ける
    fa = finish(A)
    e_all = run_free_rest_by_round(D, [0, 15, 15, 15, 15, 15]).max(1)
    split = []
    for nm, rr in (("before_round2_only", [0, 15, 0, 0, 0, 0]), ("before_round3on_only", [0, 0, 15, 15, 15, 15])):
        x = run_free_rest_by_round(D, rr).max(1) - fa
        split.append({"rest_at": nm, "extension": R4(x.mean()), "q10": R4(q_inv(x, .1)), "q90": R4(q_inv(x, .9)), "max": R4(x.max()),
                      "zero_tours": int((np.abs(x) < EPS).sum()), "exact_60_tours": int((np.abs(x - 60) < EPS).sum()), "shorter_tours": int((x < -EPS).sum()),
                      "over_60_tours": int((x > 60 + EPS).sum())})
    out["main"] = {"free_rest0": stats(fa), "free_rest15": stats(finish(B)), "extension": stats(ext), "exact_60_tours": int(is60.sum()),
                   "exact_60_pct": R4(is60.mean() * 100), "over_60_tours": int((ext > 60 + EPS).sum()), "under_60_tours": int((ext < 60 - EPS).sum()),
                   "exact_45_tours": int((np.abs(ext - 45) < EPS).sum()), "exact_75_tours": int((np.abs(ext - 75) < EPS).sum()),
                   "upper_guide_15x5": 75, "by_rests_in_chain": byk, "rest_rounds_in_chain": where, "chain_identity_ok": bool(err < 1e-6),
                   "ext_by_round_end": [R4(v) for v in re_], "split_rest": split,
                   "own_scheduler_equals_common": bool(np.abs(e_all - finish(B)).max() < 1e-9)}

    # 確かめ
    rows = [case_row("main", ext, k, same, 15)]
    for nm, d, rest, bd in [("rest10", D, 10, 8), ("rest30", D, 30, 8), ("boards4", D, 15, 4), ("boards16", D, 15, 16)] + \
            [(f"seed{NO * 100 + j}", durations(make_field(seed=NO * 100 + j)), 15, 8) for j in range(1, 6)]:
        _, _, x, kk, sm, _, _ = compare(d, float(rest), bd)
        rows.append(case_row(nm, x, kk, sm, rest))
    out["robust"] = rows
    x = finish(run_ko(D, mode="round", rest=REST)) - finish(run_ko(D, mode="round"))
    out["round_sync_rest15"] = {**stats(x), "exact_60_tours": int((np.abs(x - 60) < EPS).sum())}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_rests_in_chain.csv", byk); wcsv(RES / "robust.csv", rows)
    wcsv(DATA / "extension_per_tournament.csv", [dict(tournament=t + 1, rest0=R4(fa[t]), rest15=R4(finish(B)[t]), extension=R4(ext[t]),
         rests_in_chain=int(k[t]), same_chain=bool(same[t])) for t in range(len(D))])

    # 図1：延びの散らばり
    fig, ax = plt.subplots(figsize=(8, 4.2))
    edges = np.arange(44.5, 76.5, 1)
    h, _ = np.histogram(ext, edges); c = (edges[:-1] + edges[1:]) / 2
    n60 = int(is60.sum())
    ax.bar(c, h - np.where(np.abs(c - 60) < .1, n60, 0), width=.9, color=BLUE)
    ax.bar([60], [n60], bottom=[h[np.abs(c - 60) < .1][0] - n60], width=.9, color=ORANGE)
    ax.annotate(f"ちょうど60分：{n60}大会（オレンジ）", (60.6, h.max() * .93), (63, h.max() * .93), va="center", fontsize=10.5,
                arrowprops=dict(arrowstyle="-", color=GRAY))
    ax.set_xticks(range(45, 76, 5)); ax.set_xlabel("15分の休みで終わる時刻が延びた分（分、1分きざみ）"); ax.set_ylabel("大会の数（1,000大会のうち）")
    ax.set_title("延びはちょうど60分に集まり、75分に届く大会は少ない")
    save(fig, f"a{NO}_extension_hist.png", SRC)

    # 図2：終わる時刻を決めた列に入った休みの回数
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ks = [3, 4, 5]
    s1 = [int(((k == n) & same).sum()) for n in ks]; s0 = [int(((k == n) & ~same).sum()) for n in ks]
    ax.bar(range(3), s1, color=ORANGE, width=.55, label="休みなしと同じ試合の列（延び＝15分×回数）")
    ax.bar(range(3), s0, bottom=s1, color=LIGHT, width=.55, label="休みで別の試合の列に入れかわった")
    for i, (u, v) in enumerate(zip(s1, s0)):
        if u > 100: ax.text(i, u / 2, f"{u}", ha="center", va="center", color="white", fontsize=11)
        if v > 100: ax.text(i, u + v / 2, f"{v}", ha="center", va="center", fontsize=11)
        ax.text(i, u + v + 12, f"計{u + v}大会" + (f"\n同じ列{u}・別の列{v}" if u + v < 200 else ""), ha="center", fontsize=9.5)
    ax.set_xticks(range(3), [f"{n}回（{15 * n}分）" for n in ks]); ax.set_ylim(0, 1150); ax.set_yticks(range(0, 1001, 200))
    ax.set_xlabel("終わる時刻を決めた試合の列に入った休みの回数"); ax.set_ylabel("大会の数（1,000大会のうち）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(0, 1.0)); ax.set_title("ほとんどの大会で、効いた休みは4回")
    save(fig, f"a{NO}_rests_in_chain.png", SRC)

    # 図3：台の数で効く休みの回数が変わる
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sel = [next(r for r in rows if r["case"] == c) for c in ("boards4", "main", "boards16")]
    cols = {2: GRAY, 3: LIGHT, 4: ORANGE, 5: BLUE}; left = np.zeros(3)
    for n in (2, 3, 4, 5):
        v = np.array([r[f"chain_{n}rests_tours"] for r in sel])
        ax.barh(range(3), v, left=left, color=cols[n], height=.55, label=f"{n}回")
        for i in range(3):
            if v[i] >= 60: ax.text(left[i] + v[i] / 2, i, str(v[i]), ha="center", va="center", color="white" if n >= 4 else "black", fontsize=10)
        left += v
    ax.set_yticks(range(3), [f"{l}\n延び {R4(r['extension'], 2):.2f}分" for l, r in zip(("台4", "台8（既定）", "台16"), sel)]); ax.invert_yaxis()
    ax.set_xlim(0, 1000); ax.set_xlabel("大会の数（1,000大会）")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.16), title="列に入った休みの回数")
    ax.set_title("台が多いほど、早い回の休みまで終わる時刻に効く")
    save(fig, f"a{NO}_boards.png", SRC, y=-0.16)
    print(json.dumps({a: b for a, b in out.items() if a not in ("field_check", "robust")}, ensure_ascii=False)); print(*rows, sep="\n")
    print(out["field_check"]["all_equal"], left, "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
