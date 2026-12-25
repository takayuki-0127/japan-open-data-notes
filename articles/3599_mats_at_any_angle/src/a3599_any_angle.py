"""3599 敷物の向きをそろえず、組ごとにでたらめな向きで敷くと、入る枚数は向きをそろえたときより何%減るのか？（敷物の場所取り）

共通の場（場の種3597）の芝生1,000枚で、向きを0〜80度の10度刻み9通りにし、入る（位置・向き）の全部から同じ確率で1つ選んで満員まで敷く。
確かめ：向きの刻み、芝生の形、何か所か試して帰る決まり（乱数 [3599, 1, 試す所]・[3599, 2, 試す所]）とそのときの置ける割合、場の作り直し5通り。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3599）"
REMAKE = [359701, 359702, 359703, 359704, 359705]
TRIES = (100, 1000, 20000)
HALF, REACH = MAT / 2, 29        # 敷物の1辺の半分、真ん中どうしがこれより離れれば向きによらず重ならない幅（マス）


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for v in r] for r in rows])


def cut(n, n0):
    r, lo, hi = ratio_band(n, n0)
    return 100 * (1 - r), 100 * (1 - hi), 100 * (1 - lo)


class AnyAngle:
    """向き（0〜90度を step 度刻み）と真ん中の位置（10cm刻み。fine=2 なら5cm刻み）の、置ける組み合わせの表"""

    def __init__(self, step=10, width=WIDTH, depth=DEPTH, fine=1):
        half, self.reach = HALF * fine, int(np.ceil(MAT * fine * 2 ** .5))
        self.ang = ang = np.deg2rad(np.arange(0, 90, step)); self.width, self.depth = width, depth
        c, s = np.cos(ang), np.sin(ang); cx, cy = np.arange(width + 1), np.arange(depth + 1)
        self.ok = np.stack([(cy[:, None] >= e - 1e-9) & (cy[:, None] <= depth - e + 1e-9) & (cx >= e - 1e-9) & (cx <= width - e + 1e-9) for e in half * (c + s)])
        d = np.arange(-self.reach, self.reach + 1); dy, dx = np.meshgrid(d, d, indexing="ij"); A = len(ang)
        self.hit = np.zeros((A, A) + dx.shape, bool)
        for i in range(A):
            for j in range(A):
                t = ang[j] - ang[i]; lim = half * (1 + abs(np.cos(t)) + abs(np.sin(t))) - 1e-9; o = np.ones(dx.shape, bool)
                for q in (i, j):           # 2枚の辺の向き4つのどれでも重なって見えるときだけ、重なっている
                    o &= (abs(dx * c[q] + dy * s[q]) < lim) & (abs(-dx * s[q] + dy * c[q]) < lim)
                self.hit[i, j] = o

    def fill(self, r, tries=0, rng=None):
        """満員まで（tries>0 なら、試して敷けない組が初めて出るまで）敷く。返り値：敷物（向きの番号・縦・横）と、敷く前ごとの置ける割合"""
        m = self.ok.copy(); total = m.sum(); mats, share = [], []; R = self.reach
        for v in r:
            f = np.flatnonzero(m); share.append(len(f) / total)
            if len(f) == 0 or (tries and rng.random() < (1 - share[-1]) ** tries):
                return mats, share
            a, y, x = (int(i) for i in np.unravel_index(f[int(v * len(f))], m.shape))
            y0, y1, x0, x1 = max(0, y - R), min(self.depth, y + R) + 1, max(0, x - R), min(self.width, x + R) + 1
            m[:, y0:y1, x0:x1] &= ~self.hit[a][:, y0 - y + R:y1 - y + R, x0 - x + R:x1 - x + R]; mats.append((a, y, x))
        raise RuntimeError("乱数が足りない")


def same_angle(r, tries=0, rng=None):
    """向きをそろえた側。返り値は AnyAngle.fill と同じ形（敷物は左下の角）"""
    lawn = Lawn(); total = lawn.cover[0].size; share = []
    for v in r:
        s = lawn.free(); share.append(len(s) / total)
        if (tries and rng.random() < (1 - share[-1]) ** tries) or len(s) == 0:
            return lawn.mats, share
        lawn.pick(s, v)
    raise RuntimeError("乱数が足りない")


def corners(a, y, x, ang):
    """真ん中 (x, y)、向き ang[a] の敷物の4つの角"""
    c, s = np.cos(ang[a]) * HALF, np.sin(ang[a]) * HALF
    return np.array([[x + c - s, y + s + c], [x - c - s, y - s + c], [x - c + s, y - s - c], [x + c + s, y + s - c]], float)


def deepest(P, Q):
    """4つの角 P［数×4×2］と Q［4×2］の、いちばん浅い向きで見た食い込みの深さ（マス）。0以下なら重ならない"""
    out = np.full(len(P), np.inf)
    for S in (P, np.broadcast_to(Q, P.shape)):
        for e in (0, 1):
            d = S[:, e + 1] - S[:, e]; d = d / np.linalg.norm(d, axis=1)[:, None]
            p, q = np.einsum("nij,nj->ni", P, d), np.einsum("ij,nj->ni", Q, d)
            out = np.minimum(out, np.minimum(p.max(1), q.max(1)) - np.maximum(p.min(1), q.min(1)))
    return out


def by_hand(lawn, mats, look_all):
    """角の座標から重なりを出す別の作り。返り値：いちばん深い食い込み、角のはみ出しのいちばん大きい値、まだ敷ける（位置・向き）の数"""
    C = np.array([corners(*m, lawn.ang) for m in mats]); deep = max(float(deepest(C[i + 1:], C[i]).max()) for i in range(len(C) - 1))
    over = float(max(-C.min(), (C[..., 0] - lawn.width).max(), (C[..., 1] - lawn.depth).max())); left = -1
    if look_all:
        a, y, x = np.nonzero(lawn.ok); base = np.array([corners(i, 0, 0, lawn.ang) for i in range(len(lawn.ang))]); P = base[a] + np.stack([x, y], 1)[:, None, :]; free = np.ones(len(a), bool)
        for (_, my, mx), q in zip(mats, C):
            near = np.flatnonzero(free & (abs(x - mx) <= REACH) & (abs(y - my) <= REACH)); free[near[deepest(P[near], q) > 1e-6]] = False
        left = int(free.sum())
    return deep, over, left


def main():
    t0 = time.time(); got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    u = draw_field(); any10 = AnyAngle()
    A = [same_angle(r) for r in u]; B = [any10.fill(r) for r in u]; n0, n = (np.array([len(m) for m, _ in v]) for v in (A, B))
    out["main"] = {"same": mean_band(n0), "any": mean_band(n), "cut_pct": cut(n, n0), "cut_mats": mean_band(n0 - n), "sd_same": float(n0.std(ddof=1)), "sd_any": float(n.std(ddof=1)),
                   "min_any": int(n.min()), "max_any": int(n.max()), "runs_any_not_fewer": int((n >= n0).sum()), "runs_equal": int((n == n0).sum()),
                   "spots_same": Lawn().cover[0].size, "spots_any": int(any10.ok.sum())}
    chk = [by_hand(any10, m, i < 3) for i, (m, _) in enumerate(B[:100])]
    out["by_hand"] = {"runs": 100, "deepest_overlap_cells": max(c[0] for c in chk), "largest_stick_out_cells": max(c[1] for c in chk), "free_left_runs_1_to_3": [c[2] for c in chk[:3]]}
    ang = np.bincount([a for m, _ in B for a, _, _ in m], minlength=9); out["angles_pct"] = {f"{10 * i}": 100 * float(v) / int(ang.sum()) for i, v in enumerate(ang)}
    print("main", round(time.time() - t0, 1), flush=True)

    # 置ける割合：同じ枚数を敷いた時点（先に満員なら0）と、満員まであと何枚の時点
    def at(v, k):
        return np.array([100 * s[k] if k < len(s) else 0. for _, s in v])

    sh = [(k, *mean_band(at(A, k)), *mean_band(at(B, k)), at(B, k).mean() / at(A, k).mean()) for k in (10, 20, 30, 40, 50, 60, 70)]
    be = [(j, *(float(np.mean([100 * s[-1 - j] for _, s in v])) for v in (A, B)), *(float(q_inv([100 * s[-1 - j] for _, s in v], .5)) for v in (A, B))) for j in (20, 10, 5, 3, 2, 1)]
    keys = ("mats", "same_pct", "same_low", "same_high", "any_pct", "any_low", "any_high", "ratio"); out["open_share"] = [dict(zip(keys, map(float, r))) for r in sh]
    bk = ("mats_before_full", "same_mean_pct", "any_mean_pct", "same_median_pct", "any_median_pct"); out["open_share_before_full"] = [dict(zip(bk, map(float, r))) for r in be]
    # 1組が t か所試して敷ける確率が半分を切る割合と、そこから満員までに残る枚数
    late = []
    for t in TRIES:
        p = 1 - .5 ** (1 / t); a, b = (np.array([sum(q < p for q in s[:-1]) for _, s in v]) for v in (A, B)); late.append((t, 100 * p, *mean_band(a), *mean_band(b)))
    lk = ("tries", "half_chance_open_pct", "same_mats_after", "same_low", "same_high", "any_mats_after", "any_low", "any_high"); out["mats_put_when_hard_to_hit"] = [dict(zip(lk, map(float, r))) for r in late]

    tr = []
    for t in TRIES:
        g1, g2 = np.random.default_rng([3599, 1, t]), np.random.default_rng([3599, 2, t])
        a = [same_angle(r, t, g1) for r in u]; b = [any10.fill(r, t, g2) for r in u]; x, y = (np.array([len(m) for m, _ in v]) for v in (a, b))
        tr.append((t, *mean_band(x), *mean_band(y), *cut(y, x), *(100 * float(np.mean([s[-1] for _, s in v])) for v in (a, b)), (n0 - x).mean(), (n - y).mean()))
        print(t, round(time.time() - t0, 1), flush=True)
    tr.append(("all", *mean_band(n0), *mean_band(n), *cut(n, n0), 0., 0., 0., 0.))
    tk = ("tries", "same", "same_low", "same_high", "any", "any_low", "any_high", "cut_pct", "cut_low", "cut_high", "same_open_pct_at_stop", "any_open_pct_at_stop", "same_short_of_full", "any_short_of_full"); out["tries"] = [dict(zip(tk, r)) for r in tr]

    ca = []
    for st in (45, 30, 15, 10, 5):
        l = AnyAngle(st); x = np.array([len(l.fill(r)[0]) for r in u[:100]]); ca.append((f"向き{st}度刻み（{90 // st}通り）", 100, *mean_band(n0[:100]), *mean_band(x), *cut(x, n0[:100])))
    for nm, w, d in (("芝生40m×15m", 400, 150), ("芝生20m×30m", 200, 300)):
        l = AnyAngle(10, w, d); x = np.array([len(l.fill(r)[0]) for r in u[:300]]); y = full_counts(u[:300], width=w, depth=d); ca.append((nm, 300, *mean_band(y), *mean_band(x), *cut(x, y)))
    l = AnyAngle(10, 2 * WIDTH, 2 * DEPTH, 2); x = np.array([len(l.fill(r)[0]) for r in u[:200]]); y = full_counts(u[:200], sizes=((2 * MAT, 2 * MAT),), width=2 * WIDTH, depth=2 * DEPTH); ca.append(("位置の刻み5cm", 200, *mean_band(y), *mean_band(x), *cut(x, y)))
    l = AnyAngle(90); out["one_angle_equals_same_100runs"] = bool(all(len(l.fill(r)[0]) == k for r, k in zip(u[:100], n0)))
    ck = ("case", "runs", "same", "same_low", "same_high", "any", "any_low", "any_high", "cut_pct", "cut_low", "cut_high"); out["cases"] = [dict(zip(ck, r)) for r in ca]
    print("cases", round(time.time() - t0, 1), flush=True)
    re = []
    for s in REMAKE:
        uu = draw_field(s); x = full_counts(uu); y = np.array([len(any10.fill(r)[0]) for r in uu]); re.append((s, x.mean(), y.mean(), *cut(y, x), int((y >= x).sum())))
    rk = ("seed", "same", "any", "cut_pct", "cut_low", "cut_high", "runs_any_not_fewer"); out["remake"] = {"rows": [dict(zip(rk, map(float, r))) for r in re], "cut_min": float(min(r[3] for r in re)), "cut_max": float(max(r[3] for r in re))}

    with open(RES / "a3599_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "tries.csv", tk, tr); wcsv(RES / "cases.csv", ck, ca); wcsv(RES / "remake.csv", rk, re); wcsv(RES / "open_share.csv", keys, sh); wcsv(RES / "open_share_before_full.csv", bk, be)
    wcsv(DATA / "full_per_run.csv", ["run", "same_angle", "any_angle"], [(i + 1, int(n0[i]), int(n[i])) for i in range(RUNS)])
    wcsv(DATA / "run1_mats.csv", ["order", "center_x_10cm", "center_y_10cm", "angle_deg"], [(i + 1, x, y, 10 * a) for i, (a, y, x) in enumerate(B[0][0])])
    curve = [(k, at(A, k).mean(), at(B, k).mean()) for k in range(0, 93)]; wcsv(DATA / "open_share_by_mats.csv", ["mats", "same_pct", "any_pct"], curve)

    # 図1：1回目の芝生2枚
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    for x, y, _ in A[0][0]:
        axes[0].add_patch(Rectangle((x / 10, y / 10), 2, 2, fc=BLUE, ec=INK, lw=.6))
    for m in B[0][0]:
        axes[1].add_patch(Polygon(corners(*m, any10.ang) / 10, fc=ORANGE, ec=INK, lw=.6))
    for ax, t, k in zip(axes, ("向きをそろえる", "でたらめな向き"), (n0[0], n[0])):
        ax.add_patch(Rectangle((0, 0), 30, 20, fill=False, ec=INK, lw=1.4)); ax.set_xlim(-.3, 30.3); ax.set_ylim(-.3, 20.3); ax.set_aspect("equal"); ax.set_title(f"{t}：{k}枚で満員"); ax.set_xlabel("横（m）")
    axes[0].set_ylabel("縦（m）"); fig.legend(handles=[Rectangle((0, 0), 1, 1, fc=q, ec=INK, lw=.6, label=l) for q, l in ((BLUE, "向きをそろえた敷物"), (ORANGE, "でたらめな向きの敷物"))], ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(.5, -.05))
    save(fig, "a3599_run1.png", SRC + "。1回目の芝生が満員になったところ。敷物はどちらも2m角", y=-.06)

    # 図2：1回ずつの枚数の分布
    fig, ax = plt.subplots(figsize=(8.5, 4.4)); k = np.arange(min(n.min(), n0.min()), max(n.max(), n0.max()) + 1)
    for v, q, l, dx in ((n0, BLUE, "向きをそろえる", .21), (n, ORANGE, "でたらめな向き", -.21)):
        ax.bar(k + dx, [(v == i).sum() for i in k], color=q, width=.42, label=f"{l}（平均 {round_half_up(v.mean(), 2)}枚）")
    ax.set_xlabel("満員になったときの枚数"); ax.set_ylabel("回の数（1,000回のうち）"); ax.set_ylim(0, 215); ax.legend(frameon=False, loc="upper right"); ax.set_title("でたらめな向きのほうが、平均で約9枚少ない")
    save(fig, "a3599_hist.png", SRC + "。向きは0〜80度の10度刻み9通り")

    # 図3：試す所の数と枚数
    fig, ax = plt.subplots(figsize=(8.5, 4.8)); x = np.arange(4)
    for c0, q, l, dy, va in ((1, BLUE, "向きをそろえる", 2.5, "bottom"), (4, ORANGE, "でたらめな向き", -3, "top")):
        y = [r[c0] for r in tr]; ax.plot(x[:3], y[:3], "o-", color=q, mfc="white", ms=8, label=l + "（試して入らなければ帰る）"); ax.plot(x[3:], y[3:], "o", color=q, ms=9, label=l + "（入る所が全部分かる）")
        for a, b in zip(x, y):
            ax.text(a, b + dy, f"{round_half_up(b, 1)}枚", ha="center", va=va, fontsize=9.5)
    for a, r in zip(x, tr):
        ax.text(a, 95, f"{round_half_up(r[7], 1)}%減", ha="center", fontsize=11, bbox=dict(fc="white", ec=INK, lw=.7, pad=3))
    ax.set_xticks(x); ax.set_xticklabels(["100か所", "1,000か所", "2万か所", "全部"]); ax.set_ylim(0, 104); ax.set_xlim(-.4, 3.4); ax.set_xlabel("1組が試す（位置・向き）の数"); ax.set_ylabel("敷いてある枚数（平均）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right", ncol=2)
    ax.set_title("何か所か試して帰る決まりだと、減りは大きく見える")
    save(fig, "a3599_tries.png", SRC + "。1,000回。初めて敷けない組が出たときの枚数")

    # 図4：置ける割合
    fig, ax = plt.subplots(figsize=(8.5, 4.8)); c = np.array(curve)
    ax.plot(c[:81, 0], c[:81, 1], color=BLUE, lw=2, label="向きをそろえる"); ax.plot(c[:76, 0], c[:76, 2], color=ORANGE, lw=2, label="でたらめな向き")
    for t in TRIES:
        ax.axhline(100 / t, color=INK, ls=":", lw=1); ax.text(.5, 100 / t * 1.1, {100: "100か所に1つ", 1000: "1,000か所に1つ", 20000: "2万か所に1つ"}[t], fontsize=9)
    ax.set_yscale("log"); ax.set_yticks([100, 10, 1, .1, .01]); ax.set_yticklabels(["100%", "10%", "1%", "0.1%", "0.01%"]); ax.set_ylim(.002, 130); ax.set_xlim(0, 82); ax.set_xlabel("敷いてある枚数"); ax.set_ylabel("でたらめな1か所に敷ける割合（平均）"); ax.legend(frameon=False, loc="upper right")
    ax.set_title("同じ枚数なら、でたらめな向きのほうが敷ける所に当たりにくい")
    save(fig, "a3599_open_share.png", SRC + "。先に満員になった回は0%として入れた。縦の目盛りは1つ進むと10分の1")
    print("done", round(time.time() - t0, 1), "CPU", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
