"""空との境の線を、いちばん広く占める1つの山と上から3つの山が、ひとまわりの何%を持つかを数える。

向き0.5度おきに、いちばん高く見える地面を持つ山を1つ決める。割る数はひとまわり360度（平らな地平のままの向きも入れる）。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

ART = 4049
SEEDS = [ART * 100 + j for j in range(1, 6)]
SRC = f"出典：作成者が置いた架空の原と山（記事{ART}、乱数の種 4041）"
MIDS, WIDES = (400.0, 700.0, 1000.0), (2.0, 2.5, 3.5)        # 高さの真ん中の値と、広がり（どちらも変えて並べる）


def clean(x):
    """小数を四捨五入で4桁にそろえる"""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (float, np.floating)):
        return round_half_up(x, 4)
    if isinstance(x, np.integer):
        return int(x)
    return x


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows([clean(r) for r in rows])
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1, path


def write_json(out):
    with open(RES / f"a{ART}_main.json", "w", encoding="utf-8") as f:
        json.dump(clean(out), f, ensure_ascii=False, indent=1)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def mean_ci(v):
    """平均と、その幅（1.96×標準誤差。原を1つの単位にする）"""
    v = np.asarray(v, float)
    return {"value": float(v.mean()), "ci": float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))}


def ratio(a, b, k=1.0):
    """平均どうしの比（k倍）と、その幅"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    q = a.sum() / b.sum(); e = a - q * b
    return {"value": float(k * q), "ci": float(k * 1.96 * np.sqrt((e ** 2).sum()) / b.sum())}


def span(vals):
    return [float(min(vals)), float(max(vals))]


def fix(v, nd=1):
    """図の中の数字。小数の桁をそろえる"""
    return f"{round_half_up(v, nd):.{nd}f}"


RUNS, REDO, MORE, VARS, SLOW = 500, 300, 2000, 400, 100      # 主な値、作り直し1通り、回数を増やした値、決まりを変えた確かめ、山の形を変えた確かめ
TURN = 0.5                                                   # 向きの刻み（度）
KEYS = ("top1", "top3", "flat", "owners", "top1_no_flat", "top3_no_flat", "near_rank", "high_rank", "is_looking_highest", "is_highest", "below_middle", "dist_km")


def skyline_owner(eye, x, h, w, turn=TURN, step=STEP):
    """向きごとに、いちばん高く見える地面を持つ山の番号（平らな地平のままなら−1）。
    common.py の skyline と同じ決まりを、山ごとに高さ1m以上の所だけ計算して速くしたもの（丸い山だけ）。同じになることは check_owner で確かめる"""
    a = np.deg2rad(np.arange(round(360 / turn)) * turn); K = len(np.arange(step, 65_000.0, step))
    s = np.arange(1, K + 1) * step; flat = tilt(0.0, s, eye).max()
    t = np.c_[np.cos(a), np.sin(a)] @ x.T; p2 = np.maximum((x ** 2).sum(1) - t ** 2, 0.0); best = h * fall(p2, w)
    d, m = np.nonzero(best > 1.0); t, best = t[d, m], best[d, m]; half = w[m] * np.sqrt(np.log2(best))
    lo = np.maximum(np.ceil((t - half) / step), 1).astype(int); hi = np.minimum(np.floor((t + half) / step), K).astype(int)
    ok = hi >= lo; d, m, t, best, lo, hi = d[ok], m[ok], t[ok], best[ok], lo[ok], hi[ok]
    size = hi - lo + 1; first = np.r_[0, np.cumsum(size)[:-1]]; pair = np.repeat(np.arange(len(m)), size)
    g = (np.arange(size.sum()) - first[pair] + lo[pair]) * step
    ang = np.maximum.reduceat(tilt(best[pair] * np.exp(-LN2 * (g - t[pair]) ** 2 / w[m][pair] ** 2), g, eye), first)
    who = np.full(len(a), -1); q = np.lexsort((ang, d)); last = np.r_[d[q][1:] != d[q][:-1], True]; q = q[last]
    q = q[ang[q] > flat + 0.02]; who[d[q]] = m[q]
    return who


def check_owner(runs=20):
    """common.py の skyline と、向きごとの山の番号が違う向きの数"""
    bad = 0
    for r in range(runs):
        x, h, w, _ = make_field(r); eye = stand(x, h, w)
        bad += int((skyline(eye, x, h, w, TURN)[2] != skyline_owner(eye, x, h, w)).sum())
    return {"fields": runs, "directions": runs * round(360 / TURN), "different": bad}


def one(r, seed=FIELD_SEED, up=EYE, turn=TURN, step=STEP, **k):
    """1つの原。KEYS の順の値と、広い順の持ち分（%）"""
    sh = k.get("shape", "round"); x, h, w, _ = make_field(r, seed=seed, **k); eye = stand(x, h, w, up=up, shape=sh)
    who = skyline_owner(eye, x, h, w, turn, step) if sh == "round" else skyline(eye, x, h, w, turn, step, sh)[2]
    seen, ang, D, bur = look((0, 0), eye, x, h, w, sh)
    c = 100 * np.bincount(who[who >= 0], minlength=len(h)) / len(who); o = np.argsort(-c, kind="stable"); i = o[0]; flat = 100 * float((who < 0).mean())
    top3 = c[o[:3]].sum(); land = 100 - flat
    return (c[i], top3, flat, int((c > 0).sum()), 100 * c[i] / land, 100 * top3 / land, int((D < D[i]).sum()) + 1, int((h > h[i]).sum()) + 1,
            100.0 * (i == np.where(seen, ang, -99).argmax()), 100.0 * (i == h.argmax()), 100.0 * (h[i] < np.median(h)), D[i] / 1000), c[o]


def gather(runs, **k):
    rows = [one(r, **k) for r in range(runs)]
    return {q: np.array([a[0][j] for a in rows], float) for j, q in enumerate(KEYS)}, np.array([a[1][:10] for a in rows])


def short(g):
    return {q: mean_ci(g[q]) for q in ("top1", "top3", "flat", "owners", "top1_no_flat", "top3_no_flat")}


def row(name, runs, g, **more):
    return {**more, "setting": name, "fields": runs, "widest1_pct": g["top1"].mean(), "widest1_half_width": mean_ci(g["top1"])["ci"],
            "widest3_pct": g["top3"].mean(), "widest3_half_width": mean_ci(g["top3"])["ci"], "flat_pct": g["flat"].mean(), "owners": g["owners"].mean(),
            "widest1_without_flat_pct": g["top1_no_flat"].mean(), "widest3_without_flat_pct": g["top3_no_flat"].mean()}


def full(g):
    return {**short(g), **{q + "_pct": mean_ci(g[q]) for q in ("is_looking_highest", "is_highest", "below_middle")},
            "near_rank_middle": q_inv(g["near_rank"], 0.5), "high_rank_middle": q_inv(g["high_rank"], 0.5), "dist_km_middle": q_inv(g["dist_km"], 0.5),
            "even_share_pct": 100 / g["owners"].mean(), "top1_q10_q50_q90": [q_inv(g["top1"], q) for q in (0.1, 0.5, 0.9)],
            "top3_over_half_pct": 100 * float((g["top3"] > 50).mean())}


def main():
    out = {"field_check": checked(), "owner_check": check_owner()}
    g, shares = gather(RUNS); out["main"] = full(g); out["share_by_order"] = shares.mean(0)
    redo = [gather(REDO, seed=s)[0] for s in SEEDS]
    out["remake"] = {"seeds": SEEDS, "fields_each": REDO, **{q: [a[q].mean() for a in redo] for q in KEYS[:6]}}
    out["remake_range"] = {q: span(out["remake"][q]) for q in KEYS[:6]}
    big = gather(MORE, seed=ART * 100 + 91)[0]; out["more_fields"] = {"seed": ART * 100 + 91, "fields": MORE, **full(big)}

    grid = []
    for mid in MIDS:
        for wide in WIDES:
            grid.append(row(f"高さ{int(mid)}m・広がり{wide}倍", VARS, gather(VARS, mid=mid, wide=wide)[0], middle_height_m=int(mid), width_times=wide))
    write_csv(RES / "height_and_width.csv", grid)
    other = []
    for name, runs, k in (("高さのばらつき0.25", VARS, dict(sd=0.25)), ("高さのばらつき0.6", VARS, dict(sd=0.6)), ("山30", VARS, dict(n=30)), ("山120", VARS, dict(n=120)),
                          ("目の高さ20m", VARS, dict(up=20.0)), ("目の高さ300m", VARS, dict(up=300.0)), ("まっすぐな斜面", SLOW, dict(shape="cone")),
                          ("頂がとがり裾が長い", SLOW, dict(shape="point")), ("頂は丸く裾がとても長い", SLOW, dict(shape="tail"))):
        other.append(row(name, runs, gather(runs, **k)[0]))
    write_csv(RES / "other_rules.csv", other)
    steps = [row(f"向き{t}度・刻み{s:g}m", 200, gather(200, turn=t, step=s)[0]) for t, s in ((1.0, 150.0), (0.5, 150.0), (0.25, 150.0), (0.125, 150.0), (0.5, 75.0), (0.5, 37.5))]
    write_csv(RES / "steps.csv", steps)
    out["height_and_width"], out["other_rules"], out["steps"] = grid, other, steps
    write_csv(DATA / "share_per_field.csv", [{"field": r, **{q: g[q][r] for q in KEYS}} for r in range(RUNS)])

    # 図1：1つの原の境の線
    pick = int((abs(g["top1"][:100] - g["top1"].mean()) + abs(g["top3"][:100] - g["top3"].mean())).argmin()); out["figure_field"] = pick
    x, h, w, _ = make_field(pick); eye = stand(x, h, w); a, top, who = skyline(eye, x, h, w, TURN)
    c = np.bincount(who[who >= 0], minlength=N); o = np.argsort(-c, kind="stable")
    out["figure_field_values"] = {"top1": g["top1"][pick], "top3": g["top3"][pick], "owners": int(g["owners"][pick])}
    fig, ax = plt.subplots(figsize=(10, 4.2)); low = np.floor(top.min() * 2) / 2 - 0.2; wd = TURN
    for sel, col, lab in ((who == o[0], GREEN, "いちばん広く占める山"), (np.isin(who, o[1:3]), BLUE, "2番目と3番目の山"),
                          ((who >= 0) & ~np.isin(who, o[:3]), LIGHT, "ほかの山"), (who < 0, GRAY, "平らな地平のまま")):
        ax.bar(a[sel], top[sel] - low, bottom=low, width=wd, color=col, label=lab, linewidth=0)
    ax.plot(a, top, color=INK, lw=0.8); ax.set_xlim(0, 360); ax.set_ylim(low, top.max() * 1.42); ax.set_xticks(range(0, 361, 45))
    ax.set_xlabel("見る向き（度、ひとまわり）"); ax.set_ylabel("境の線の見上げる角度（度）"); ax.legend(fontsize=9, ncol=4, loc="upper center", frameon=False)
    ax.set_title(f"いちばん広い山が{fix(g['top1'][pick])}%、上から3つで{fix(g['top3'][pick])}%を占める原"); ax.spines["bottom"].set_visible(False)
    save(fig, f"a{ART}_one_skyline.png", SRC + f"。始めの100の原のうち、2つの割合が平均にいちばん近い原（番号{pick}）。縦は横よりずっと引きのばした", y=-0.04)

    # 図2：広い順の持ち分
    fig, ax = plt.subplots(figsize=(8, 4.2)); v = shares.mean(0); ax.bar(range(1, 11), v, color=[GREEN] + [BLUE] * 2 + [LIGHT] * 7, width=0.7)
    for i, u in enumerate(v):
        ax.text(i + 1, u + 0.3, fix(u), ha="center", fontsize=9)
    even = 100 / g["owners"].mean(); ax.axhline(even, color=INK, ls="--", lw=1); ax.text(10.45, 8.6, f"点線：山どうしで均しければ{fix(even)}%", ha="right", fontsize=10)
    ax.set_xticks(range(1, 11)); ax.set_xlabel("境の線を広く占める順"); ax.set_ylabel("ひとまわりに占める割合（%）"); ax.set_ylim(0, v[0] * 1.15)
    ax.set_title("境の線の持ち分は、広い順にどう減るか（500の原の平均）"); save(fig, f"a{ART}_share_by_order.png", SRC)

    # 図3：高さと広がり
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
    for ax, q, tt in ((axes[0], "widest1", "いちばん広く占める1つの山"), (axes[1], "widest3", "上から3つの山")):
        for mid, mk, ls in zip(MIDS, ("o", "s", "^"), (":", "-", "--")):
            z = [e for e in grid if e["middle_height_m"] == mid]
            ax.errorbar([e["width_times"] for e in z], [e[q + "_pct"] for e in z], [e[q + "_half_width"] for e in z], color=BLUE, marker=mk, ls=ls, capsize=3,
                        mfc=BLUE if mid == MID_H else "white", label=f"高さの真ん中の値{int(mid):,}m")
        ax.set_xticks(WIDES); ax.set_xlabel("山の広がり（半値の幅÷高さ、倍）"); ax.set_title(tt); ax.set_ylim(0, 50)
    axes[0].set_ylabel("ひとまわりに占める割合（%）"); axes[0].legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, f"a{ART}_height_and_width.png", SRC + "。それぞれ400の原。縦の線は95%の幅")
    write_json(out)


if __name__ == "__main__":
    main()
