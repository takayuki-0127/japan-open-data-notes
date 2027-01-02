"""3956 向きが少しずつ回る風を3時間おきに読むと、1日の回りの向きを左右逆に取り違える日は、10分に15度ずつでたらめに動く風と25度ずつ動く風とで何%ずつなのか？

主な向きは置かない。10分ごとの動きは左右対称の山の形（標準偏差15度・25度）で、0:00から24:00まで144回動く。
両端を入れて9回読み、となりの読みを近い側の回りと見て足す。その左右が、作った動きの合計の左右と逆なら取り違えとする。
"""
import csv, json, math, time
import numpy as np
import matplotlib.pyplot as plt
from common import (field, looks, gap, wave, mean_ci, field_check, rounded, round_half_up, FIELD_EXPECTED,
                    RES, DATA, save, BROWN, GRAY, INK, LIGHT)

NO = 3956
DAYS = 100000
SRC = "出典：作成者が置いた架空の場（乱数の種 3956）。記事3956"
REDO = [NO * 100 + j for j in range(1, 6)]
MORE = [NO * 100 + j for j in range(11, 16)]
EVERY = ((6, 1), (12, 2), (18, 3), (24, 4), (36, 6))        # 何回ぶんの動きごとに読むか・何時間おきか
r4 = lambda v: round_half_up(v, 4)


def av(x, times=100.0):
    m, e = mean_ci(np.asarray(x, dtype=float) * times)
    return {"mean": r4(m), "pm": r4(e)}


def turn(s, seed=NO, keep=None, days=DAYS):
    """0:00 からの回りの合計（度。時計回りが正）。日×145。keep は同じ側への動きが続く分"""
    d = np.random.default_rng([seed, s]).normal(0, s, (days, 144))
    if keep: d = wave(d / s, 10, keep) * s
    return np.c_[np.zeros(days), d.cumsum(1)]


def judge(p, every):
    """逆に取り違えた日・回った角度が違って出た日"""
    e = gap(np.diff(p[:, ::every], axis=1)).sum(1); t = p[:, -1]
    return np.sign(np.round(e, 6)) != np.sign(np.round(t, 6)), np.abs(e - t) > 1


def three_hour_sd(s, keep=None, k=18):
    """3時間の動きの標準偏差（式）。となりの動きとの似方は exp(-10÷keep)"""
    r = math.exp(-10 / keep) if keep else 0
    return s * math.sqrt(k + 2 * sum((k - j) * r ** j for j in range(1, k)))


def formula_off(s, k=18):
    """動きが前と関わりないとき、回った角度が違って出る日の割合（式、%）。
    読む間ごとに何回り見落とすかの分布を重ね、合計が0回りでない割合を出す"""
    sd = s * math.sqrt(k); Phi = lambda x: .5 * math.erfc(-x / math.sqrt(2))
    one = np.array([Phi((360 * j + 180) / sd) - Phi((360 * j - 180) / sd) for j in range(-6, 7)])
    p = np.array([1.0])
    for _ in range(144 // k): p = np.convolve(p, one)
    return 100 * (1 - p[len(p) // 2])


def by_hand(p, every):
    """1日・1回ずつ、向き（0〜360度）だけを見て足す別の作り（照らし合わせ用）"""
    out = []
    for row in p.tolist():
        s = 0.0; now = row[0] % 360
        for i in range(every, 145, every):
            nx = row[i] % 360; right = (nx - now) % 360; s += right if right < 180 else right - 360; now = nx
        out.append((s > 0) != (row[-1] > 0))
    return np.array(out)


def main():
    t0 = time.time()
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 主な値と、動きの大きさ・読む間 ----
    out["main"] = []; hand = 0
    for s in (10, 15, 20, 25, 30, 35):
        p = turn(s); r = {"move": s, "three_hour_sd_formula": r4(three_hour_sd(s)), "off_3h_formula": r4(formula_off(s))}
        for e, h in EVERY:
            w, m = judge(p, e); r[f"reverse_{h}h"] = av(w); r[f"off_{h}h"] = av(m)
        w = judge(p, 18)[0]; t = np.abs(p[:, -1]); big = t >= 360
        r["over_one_turn_days_pct"] = av(big); r["reverse_3h_over_one_turn"] = av(w[big]); r["reverse_3h_others"] = av(w[~big])
        r["off_10min"] = av(judge(p, 1)[1])
        if s in (15, 25): hand += int((by_hand(p[:3000], 18) != w[:3000]).sum())
        if s == 25: ex = p[:2000].copy(), w[:2000].copy()
        out["main"].append(r); del p
    out["check_by_hand_days_different"] = hand
    print("main", round(time.time() - t0, 1), flush=True)

    # ---- 作り直し5通りと、別の種の50万日（どちらも、動きが続かない風と30分続く風） ----
    out["remake5"], out["days_500000"] = [], []
    for keep in (None, 30):
        for s in (15, 25):
            R = [100 * judge(turn(s, z, keep), 18)[0].mean() for z in REDO]
            out["remake5"].append({"move": s, "lasting_min": keep or 0, "min": r4(min(R)), "max": r4(max(R))})
            B = np.concatenate([judge(turn(s, z, keep), 18)[0] for z in MORE])
            out["days_500000"].append({"move": s, "lasting_min": keep or 0, "reverse_3h": av(B)})
    print("remake", round(time.time() - t0, 1), flush=True)

    # ---- 動きが続く時間（いちばん効く決まり） ----
    out["lasting"] = []
    for keep in (0, 10, 20, 30, 60):
        for s in (15, 25):
            p = turn(s, keep=keep or None)
            r = {"lasting_min": keep, "move": s, "three_hour_sd_formula": r4(three_hour_sd(s, keep or None))}
            for e, h in EVERY: r[f"reverse_{h}h"] = av(judge(p, e)[0])
            r["off_10min"] = av(judge(p, 1)[1]); out["lasting"].append(r)
    # 30分続く風の10分の動きを小さくして、3時間の動きの大きさを、続かない風とそろえる
    out["same_three_hour"] = []
    for s in (15, 25):
        c = three_hour_sd(s) / three_hour_sd(s, 30); p = turn(s, keep=30) * c
        out["same_three_hour"].append({"move": s, "move_made": r4(s * c), "three_hour_sd_formula": r4(three_hour_sd(s)), "reverse_3h": av(judge(p, 18)[0])})
    # 5分ごとに動かす（10分の動きの標準偏差は同じ）
    out["five_minutes"] = []
    for keep in (0, 30):
        for s in (15, 25):
            r5 = math.exp(-5 / keep) if keep else 0; s5 = s / math.sqrt(2 * (1 + r5)); W = []
            for part in range(5):
                d = np.random.default_rng([NO, 6, s, keep, part]).standard_normal((20000, 288))
                if keep: d = wave(d, 5, keep)
                W.append(judge(np.c_[np.zeros(20000), (s5 * d).cumsum(1)], 36)[0])
            out["five_minutes"].append({"move": s, "lasting_min": keep, "reverse_3h": av(np.concatenate(W))})
    print("lasting", round(time.time() - t0, 1), flush=True)

    # ---- 1割の回だけ大きく動く風（標準偏差は同じ） ----
    out["seldom"] = []; g = np.random.default_rng([NO, 5])
    for s in (15, 25):
        d = np.where(g.random((DAYS, 144)) < .1, 1, 0) * g.normal(0, s * np.sqrt(10), (DAYS, 144)); p = np.c_[np.zeros(DAYS), d.cumsum(1)]
        r = {"move": s, "off_10min": av(judge(p, 1)[1])}
        for e, h in EVERY: r[f"reverse_{h}h"] = av(judge(p, e)[0])
        out["seldom"].append(r); del d, p
    # ---- 主な向きのまわりを行き来する共通の場の風 ----
    f = field(); out["around_main"] = []
    for s in (40, 60):
        x = (s * f["wobble"])[:, looks(8)]; e = gap(np.diff(x, axis=1)).sum(1)
        out["around_main"].append({"wobble": s, "days": 20000, "reverse": av(np.sign(e) != np.sign(x[:, -1] - x[:, 0]))})
    del f

    # ---- 図1の日：25度の風で逆に取り違えた日のうち、見落としが1回だけで、回りの大きさが真ん中の日 ----
    p, w = ex; steps = np.diff(p[:, ::18], axis=1); miss = (np.abs(gap(steps) - steps) > 1).sum(1)
    c = np.where(w & (miss == 1))[0]; day = int(c[np.argsort(np.abs(p[c, -1]), kind="stable")[len(c) // 2]])
    line = p[day]; read = np.r_[0, gap(steps[day]).cumsum()]
    out["day_in_figure"] = {"day": day + 1, "true_turn": r4(line[-1]), "read_turn": r4(read[-1])}
    (RES / "a3956_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    def wcsv(path, rows):
        def one(r):
            d = {}
            for k, v in r.items():
                if isinstance(v, dict): d[k + "_pct"] = v["mean"]; d[k + "_pm"] = v["pm"]
                else: d[k] = v
            return d
        rows = [one(r) for r in rows]
        with open(path, "w", encoding="utf-8", newline="") as fp:
            q = csv.DictWriter(fp, list(rows[0]), lineterminator="\n"); q.writeheader(); q.writerows(rows)
    wcsv(RES / "by_move.csv", out["main"]); wcsv(RES / "lasting.csv", out["lasting"]); wcsv(RES / "seldom.csv", out["seldom"])
    with open(DATA / "day_in_figure.csv", "w", encoding="utf-8") as fp:
        fp.write("minute,true_turn_deg,read_turn_deg\n")
        for i in range(145): fp.write(f"{i * 10},{line[i]:.4f},{f'{read[i // 18]:.4f}' if i % 18 == 0 else ''}\n")

    # ---- 図1：1日の例 ----
    side = lambda x: f"{'時計回り' if x > 0 else '反時計回り'}に{round_half_up(abs(x), 0):.0f}度"
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); h = np.arange(145) / 6
    ax.plot(h, line, color=BROWN, lw=1.8, label=f"本当の回り（終わりは{side(line[-1])}）")
    ax.plot(np.arange(9) * 3, read, "o--", color=GRAY, clip_on=False, zorder=4, label=f"3時間おきの読みを足した回り（終わりは{side(read[-1])}）")
    ax.axhline(0, color=INK, lw=.8); lo, hi = min(line.min(), read.min()), max(line.max(), read.max()); d = hi - lo
    ax.set_ylim(lo - .06 * d, hi + .3 * d); ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 3)); ax.set_xlabel("時刻（時）"); ax.set_ylabel("0:00からの回り（度。上が時計回り）")
    ax.legend(frameon=False, loc="upper left"); ax.set_title("180度を超えて回った間を1つ読み違えると、左右が逆になる日がある")
    save(fig, "a3956_one_day.png", SRC + "。10分に25度ずつ動く風で、逆に取り違えた日の例（見落としが1回だけの日から、回りの大きさが真ん中の日を選んだ）")

    # ---- 図2：動きが続くか ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); K = (0, 10, 20, 30, 60); q = np.arange(5)
    for s, ls, mk, dy in ((15, "-", "o", -4.2), (25, "--", "s", 2)):
        y = [next(r for r in out["lasting"] if r["lasting_min"] == k and r["move"] == s)["reverse_3h"]["mean"] for k in K]
        ax.plot(q, y, ls=ls, marker=mk, color=BROWN, label=f"10分に{s}度ずつ動く風")
        for i, t in enumerate(y):
            ax.text(i, t + 2 if i == 0 else (52 if s == 25 and i > 1 else t + dy), f"{round_half_up(t, 1)}%", ha="center", fontsize=9.5)
    ax.axhline(50, color=INK, ls=":", lw=1, label="左右をでたらめに言うのと同じ（50%）")
    ax.set_xticks(q); ax.set_xticklabels(["続かない\n（主な置き方）", "10分", "20分", "30分", "60分"]); ax.set_ylim(0, 60); ax.set_xlabel("同じ側への動きが続く時間"); ax.set_ylabel("左右を逆に取り違える日（%）")
    ax.legend(frameon=False, loc="lower right"); ax.set_title("10分の動きの大きさが同じでも、動きが続く風では取り違えが急に増える")
    save(fig, "a3956_lasting.png", SRC + "。3時間おきに読む。10万日", y=-.07)

    # ---- 図3：読む間 ----
    fig, ax = plt.subplots(figsize=(8, 4.5)); M = {r["move"]: r for r in out["main"]}; H = [h for _, h in EVERY]
    for s, ls, mk, dy in ((15, "-", "o", 1.6), (25, "--", "s", 1.6)):
        y = [M[s][f"reverse_{h}h"]["mean"] for h in H]; ax.plot(H, y, ls=ls, marker=mk, color=BROWN, label=f"10分に{s}度ずつ動く風")
        for x, t in zip(H, y):
            if s == 15 and x == 1: ax.text(1.12, .7, f"{round_half_up(t, 3)}%", fontsize=9.5)
            else: ax.text(x - (.12 if s == 25 and x < 3 else 0), t + dy, f"{round_half_up(t, 1)}%", ha="center", fontsize=9.5)
    ax.axhline(50, color=INK, ls=":", lw=1, label="左右をでたらめに言うのと同じ（50%）")
    ax.set_xticks(H); ax.set_xticklabels([f"{h}時間" for h in H]); ax.set_xlim(.5, 6.5); ax.set_ylim(0, 60); ax.set_xlabel("読む間隔"); ax.set_ylabel("左右を逆に取り違える日（%）")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, .82)); ax.set_title("動きが前と関わりない風：読む間が空くほど取り違える")
    save(fig, "a3956_by_interval.png", SRC + "。10万日")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
