"""4043 見た目でとなり合う2つの頂が、地面の上で何km離れているかを数える。

見える頂を見える向きの順に並べ、となりどうしを組にする。ひとまわりなので、組の数は見える頂の数と同じ。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, stand, look, by_direction, field_check, rounded, round_half_up, q_inv, FIELD_EXPECTED, FIELD_SEED, EYE, STEP, N, save, DATA, RES,
                    BLUE, GRAY, INK, LIGHT)

ART = 4043
SEEDS = [ART * 100 + j for j in range(1, 6)]
GAPS = ((0, 2), (2, 5), (5, 10), (10, 20), (20, 30), (30, 360))
SRC = "出典：作成者が置いた架空の原と山（記事4043、乱数の種 4041）"

MIDS, WIDES = (400.0, 700.0, 1000.0), (2.0, 2.5, 3.5)        # 高さの真ん中の値と、広がり（どちらも変えて並べる）
OTHERS = (("高さのばらつき0.25", dict(sd=0.25)), ("高さのばらつき0.6", dict(sd=0.6)), ("山30", dict(n=30)), ("山120", dict(n=120)),
          ("まっすぐな斜面", dict(shape="cone")), ("頂がとがり裾が長い", dict(shape="point")), ("頂は丸く裾がとても長い", dict(shape="tail")),
          ("遠い所の沈みなし", dict(sink=False)), ("目の高さ20m", dict(up=20.0)), ("目の高さ300m", dict(up=300.0)))


def r4(v):
    return round_half_up(v, 4)


def clean(x):
    """小数を四捨五入で4桁にそろえる"""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (float, np.floating)):
        return r4(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows([clean(r) for r in rows])
    with open(path, encoding="utf-8", newline="") as f:
        n = {len(r) for r in csv.reader(f)}
    assert len(n) == 1, path


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def mean_ci(v):
    """平均と、その幅（1.96×標準誤差。原を1つの単位にする）"""
    v = np.asarray(v, float)
    return {"value": float(v.mean()), "ci": float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))}


def ratio(a, b, k=100.0):
    """全部の原を合わせた割合（和÷和、k倍）と、その幅、原ごとの割合の平均"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    q = a.sum() / b.sum()
    e, ok = a - q * b, b > 0
    return {"value": float(k * q), "ci": float(k * 1.96 * np.sqrt((e ** 2).sum()) / b.sum()),
            "mean_by_field": float(k * (a[ok] / b[ok]).mean())}


def see(r, seed=FIELD_SEED, up=EYE, sink=True, step=STEP, **k):
    """r 番目の原を作り、真ん中から見る。場所・高さ・見える・見上げる角度・距離・埋もれている"""
    sh = k.get("shape", "round")
    x, h, w, _ = make_field(r, seed=seed, **k)
    return (x, h) + look((0, 0), stand(x, h, w, up=up, shape=sh), x, h, w, sh, step, sink)


def pairs(runs, **k):
    """組ごとの（原の番号、離れkm、見た目の間の角度、奥行きの差km、でたらめに並べたときのとなりの離れkm）と、
    原ごとの（いちばん近い見える頂が、見た目でもとなりにある割合%）"""
    out, near = [], []
    for r in range(runs):
        x, h, seen, ang, D, bur = see(r, **k)
        q = by_direction(x, seen)
        nx = np.roll(q, -1)
        d = np.hypot(*(x[q] - x[nx]).T) / 1e3
        a = np.rad2deg(np.arctan2(x[q, 1], x[q, 0]))
        g = (np.roll(a, -1) - a) % 360
        s = np.random.default_rng([ART * 100 + 90, k.get("seed", FIELD_SEED), r]).permutation(q)
        z = np.hypot(*(x[s] - x[np.roll(s, -1)]).T) / 1e3
        out.append(np.c_[np.full(len(q), r), d, g, np.abs(D[q] - D[nx]) / 1e3, z])
        e = np.hypot(*(x[q][:, None] - x[q][None]).transpose(2, 0, 1))
        np.fill_diagonal(e, np.inf)
        i, n = e.argmin(1), len(q)
        near.append(100 * np.mean((i == (np.arange(n) + 1) % n) | (i == (np.arange(n) - 1) % n)))
    return np.concatenate(out), np.array(near)


def over(P, col=1, line=10.0):
    """離れが line km より大きい組の割合（合わせた割合・幅・原ごとの平均）"""
    r = P[:, 0].astype(int)
    m = np.bincount(r)
    s = np.bincount(r, P[:, col] > line, len(m))
    return ratio(s[m > 0], m[m > 0])


def main():
    out = {"field_check": checked()}
    P, near = pairs(2000)
    redo = [pairs(1000, seed=s) for s in SEEDS]
    o = over(P)
    mid = [q_inv(q[0][:, 1], 0.5) for q in redo]
    far = [over(q[0]) for q in redo]
    out["main"] = {"fields": 2000, "pairs": len(P), "distance_mid_km": q_inv(P[:, 1], 0.5), "distance_q10_km": q_inv(P[:, 1], 0.1), "distance_q90_km": q_inv(P[:, 1], 0.9),
                   "over10km": o, "over20km": over(P, line=20.0), "redo_mid_km": [min(mid), max(mid)], "redo_over10km_pct": [min(q["value"] for q in far), max(q["value"] for q in far)],
                   "redo_over10km_by_field_pct": [min(q["mean_by_field"] for q in far), max(q["mean_by_field"] for q in far)],
                   "nearest_is_neighbour_pct": mean_ci(near), "redo_nearest_pct": [min(q[1].mean() for q in redo), max(q[1].mean() for q in redo)],
                   "by_field_ci": mean_ci([100 * (P[P[:, 0] == r, 1] > 10).mean() for r in range(2000)])["ci"],
                   "gap_mid_deg": q_inv(P[:, 2], 0.5), "depth_mid_km": q_inv(P[:, 3], 0.5)}
    out["shuffled"] = {"distance_mid_km": q_inv(P[:, 4], 0.5), "over10km": over(P, col=4)}
    write_csv(RES / "remade_fields.csv", [{"seed": s, "fields": n, "distance_mid_km": q_inv(q[0][:, 1], 0.5), "over10km_pct": over(q[0])["value"], "over10km_pct_mean_by_field": over(q[0])["mean_by_field"],
                                           "nearest_is_neighbour_pct": q[1].mean()} for s, n, q in zip((FIELD_SEED, *SEEDS), (2000, *[1000] * 5), ((P, near), *redo))])

    # ---- 見た目の間の角度で分ける ----
    rows = []
    for lo, hi in GAPS:
        m = (P[:, 2] >= lo) & (P[:, 2] < hi)
        rows.append({"gap_deg": f"{lo}-{hi}" if hi < 360 else f"{lo}-", "pairs_pct": 100 * m.mean(), "distance_mid_km": q_inv(P[m, 1], 0.5), "distance_q10_km": q_inv(P[m, 1], 0.1),
                     "distance_q90_km": q_inv(P[m, 1], 0.9), "over10km_pct": 100 * (P[m, 1] > 10).mean(), "depth_mid_km": q_inv(P[m, 3], 0.5)})
    write_csv(RES / "by_gap.csv", rows)
    out["by_gap"] = rows

    pick = lambda P, near: {"distance_mid_km": q_inv(P[:, 1], 0.5), "over10km_pct": over(P)["value"], "over10km_ci": over(P)["ci"], "seen_peaks": len(P) / (P[-1, 0] + 1)}
    var = [{"rule": f"真ん中{int(m)}m・広がり{w}倍", "mid_m": m, "wide": w, **pick(*pairs(400, mid=m, wide=w))} for m in MIDS for w in WIDES]
    oth = [{"rule": n, **pick(*pairs(400, **k))} for n, k in OTHERS]
    write_csv(RES / "height_and_width.csv", var)
    write_csv(RES / "other_rules.csv", oth)
    out["height_and_width"], out["other_rules"] = var, oth
    out["steps"] = {f"{s}m": pick(*pairs(200, step=s)) for s in (300.0, 150.0, 75.0)}
    edge = np.arange(0, 101, 2.0)
    c, z = np.histogram(P[:, 1], edge)[0], np.histogram(P[:, 4], edge)[0]
    write_csv(DATA / "distance_counts.csv", [{"from_km": edge[i], "to_km": edge[i + 1], "neighbour_pairs": int(c[i]), "shuffled_pairs": int(z[i])} for i in range(len(c))])

    # ---- 図1：始めの200の原のうち、真ん中の値と10km超の割合が全体にいちばん近い原 ----
    w = [abs(q_inv(P[P[:, 0] == r, 1], 0.5) - out["main"]["distance_mid_km"]) / 1 + abs(100 * (P[P[:, 0] == r, 1] > 10).mean() - o["value"]) / 5 for r in range(200)]
    r = int(np.argmin(w))
    x, h, seen, ang, D, bur = see(r)
    q = by_direction(x, seen)
    X = x / 1e3
    B = P[P[:, 0] == r]
    out["picture_field"] = {"field": r, "seen": len(q), "distance_mid_km": q_inv(B[:, 1], 0.5), "pairs_over10km": int((B[:, 1] > 10).sum())}
    write_csv(DATA / "picture_field.csv", [{"order": i + 1, "east_km": X[j, 0], "north_km": X[j, 1], "to_next_km": B[i, 1], "gap_to_next_deg": B[i, 2]} for i, j in enumerate(q)])
    fig, ax = plt.subplots(figsize=(7.4, 7.2))
    for i, j in enumerate(q):
        k = q[(i + 1) % len(q)]
        f = B[i, 1] > 10
        ax.plot(*zip(X[j], X[k]), color=BLUE if f else INK, lw=2.0 if f else 1.6, ls="-" if f else ":", zorder=2)
    for c_ in (5, 50):
        ax.add_patch(plt.Circle((0, 0), c_, fill=False, color=GRAY, lw=0.8))
    ax.scatter(X[q, 0], X[q, 1], s=46, color=BLUE, marker="^", zorder=3)
    ax.plot(0, 0, "o", color=INK, ms=7)
    ax.text(1.2, 1.2, "人", fontsize=11)
    f = int((B[:, 1] > 10).sum())
    ax.plot([], [], color=BLUE, lw=2, label=f"10kmより離れたとなり（{f}組）")
    ax.plot([], [], color=INK, lw=1.6, ls=":", label=f"10km以内のとなり（{len(q) - f}組）")
    ax.set(xlim=(-52, 52), ylim=(-52, 52), aspect="equal", xlabel="東西（km）", ylabel="南北（km）")
    ax.legend(fontsize=9, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title(f"見た目のとなりを線で結ぶと、奥と手前を行き来する\n（番号{r}の原の見える頂{len(q)}。始めの200のうち、離れ方が全体の値にいちばん近い）", loc="left", fontsize=11)
    save(fig, "a4043_map.png", SRC)

    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.bar(edge[:-1] + 1, 100 * c / c.sum(), width=1.8, color=BLUE, label="見た目のとなり")
    ax.step(np.r_[edge[:-1], edge[-1]], np.r_[100 * z / z.sum(), 0], where="post", color=GRAY, lw=2, label="でたらめな順に並べたときのとなり")
    ax.axvline(10, color=INK, lw=1, ls="--")
    ax.text(10.6, 100 * c.max() / c.sum() * 1.05, "10km", fontsize=9.5)
    ax.set(xlim=(0, 100), ylim=(0, 100 * c.max() / c.sum() * 1.12), xlabel="2つの頂の離れ（km、2kmごと）", ylabel="組の割合（%）")
    ax.legend(fontsize=9.5, frameon=False)
    ax.set_title("見た目のとなりは、でたらめな組より近いが、10kmより先まで広がる", loc="left")
    save(fig, "a4043_distances.png", SRC + "。2,000の原")

    fig, ax = plt.subplots(figsize=(8, 4.4))
    lab = ["2度未満", "2〜5度", "5〜10度", "10〜20度", "20〜30度", "30度以上"]
    for i, q_ in enumerate(rows):
        ax.plot([i, i], [q_["distance_q10_km"], q_["distance_q90_km"]], color=LIGHT, lw=10, solid_capstyle="butt", zorder=1)
        ax.plot(i, q_["distance_mid_km"], "o", color=BLUE, ms=9, zorder=3)
        ax.text(i + 0.14, q_["distance_mid_km"], f"{round_half_up(q_['distance_mid_km'], 1)}", fontsize=10, va="center", bbox=dict(fc="white", ec="none", pad=0.8))
    ax.axhline(10, color=INK, lw=1, ls="--", zorder=2)
    ax.text(5.52, 10.5, "10km", fontsize=9, ha="right")
    ax.set(xticks=range(6), xticklabels=lab, xlim=(-0.5, 5.55), ylim=(0, max(q_["distance_q90_km"] for q_ in rows) * 1.08), xlabel="見た目の間の角度", ylabel="2つの頂の離れ（km）")
    ax.set_title(f"見た目の間が2度に満たない組でも、真ん中の値で約{round_half_up(rows[0]['distance_mid_km'], 1)}km離れている", loc="left")
    save(fig, "a4043_by_gap.png", SRC + "。点は真ん中の値、薄い帯は組の8割が入る範囲")
    with open(RES / "a4043_main.json", "w", encoding="utf-8") as f:
        json.dump(clean(out), f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
