"""4042 いちばん高く見える頂の、本当の高さの順を数える。

高く見えるかは見上げる角度で比べ、見える頂だけを使う。高さの順は、原の全部の山の中で数える。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, stand, look, field_check, rounded, round_half_up, q_inv, tilt, FIELD_EXPECTED, FIELD_SEED, EYE, STEP, N, ROUND_R, save, DATA, RES,
                    BLUE, ORANGE, GREEN, GRAY, INK, LIGHT)

ART = 4042
SEEDS = [ART * 100 + j for j in range(1, 6)]
BIG = (ART * 100 + 91, ART * 100 + 92)
BANDS = ((5, 15), (15, 25), (25, 35), (35, 50))
SRC = "出典：作成者が置いた架空の原と山（記事4042、乱数の種 4041）"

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


COLS = ("rank", "distance_km", "height_m", "angle_deg", "top_distance_km", "top_height_m", "top_seen", "rank_if_nothing_hides")


def looks(runs, **k):
    """原ごとに：いちばん高く見える頂の本当の高さの順・距離・高さ・角度、本当にいちばん高い山の距離・高さ・見えるか、
    どの頂も隠れないとしたときに、いちばん高く見える頂の本当の高さの順"""
    out = np.empty((runs, 8))
    for r in range(runs):
        x, h, seen, ang, D, bur = see(r, **k)
        i, t = int(np.where(seen, ang, -99.0).argmax()), int(h.argmax())
        j = int(np.where(bur, -99.0, ang).argmax())
        out[r] = (h > h[i]).sum() + 1, D[i] / 1e3, h[i], ang[i], D[t] / 1e3, h[t], seen[t], (h > h[j]).sum() + 1
    return out


def summary(T):
    k, top = T[:, 0], T[:, 6] == 1
    f = mean_ci(100.0 * (k == 1))
    g = mean_ci(100.0 * (k[top] == 1))
    return {"fields": len(T), "first_pct": f["value"], "first_ci": f["ci"], "rank_mid": int(q_inv(k, 0.5)), "rank_mean": k.mean(), "rank_90pct": int(q_inv(k, 0.9)),
            "within3_pct": 100 * (k <= 3).mean(), "below10_pct": 100 * (k > 10).mean(), "first_pct_when_top_seen": g["value"], "first_when_top_seen_ci": g["ci"],
            "distance_mid_km": q_inv(T[:, 1], 0.5), "top_distance_mid_km": q_inv(T[:, 4], 0.5), "height_mid_m": q_inv(T[:, 2], 0.5), "top_height_mid_m": q_inv(T[:, 5], 0.5)}


def by_top_distance(T):
    out = []
    for lo, hi in BANDS:
        m = (T[:, 4] >= lo) & (T[:, 4] < hi)
        s = mean_ci(100.0 * (T[m, 0] == 1))
        out.append({"top_distance_km": f"{lo}-{hi}", "fields_pct": 100 * m.mean(), "first_pct": s["value"], "first_ci": s["ci"]})
    return out


def main():
    out = {"field_check": checked()}
    T = looks(2000)
    redo = [looks(1000, seed=s) for s in SEEDS]
    big = [looks(5000, seed=s) for s in BIG]
    out["main"] = summary(T)
    out["redo"] = [{"seed": s, **summary(q)} for s, q in zip(SEEDS, redo)]
    out["fields5000"] = [{"seed": s, **summary(q)} for s, q in zip(BIG, big)]
    both = np.concatenate(big)
    out["fields10000"] = summary(both)
    out["redo_range"] = {k: [min(q[k] for q in out["redo"]), max(q[k] for q in out["redo"])] for k in ("first_pct", "rank_mid", "rank_mean", "within3_pct", "below10_pct")}
    write_csv(RES / "remade_fields.csv", [{"seed": s, **summary(q)} for s, q in zip((FIELD_SEED, *SEEDS, *BIG), (T, *redo, *big))])

    # ---- 本当にいちばん高い山までの距離で分ける ----
    a, b, c = by_top_distance(both), by_top_distance(big[0]), by_top_distance(big[1])
    rows = [{**p, "first_pct_seed_a": q["first_pct"], "first_pct_seed_b": s["first_pct"]} for p, q, s in zip(a, b, c)]
    write_csv(RES / "by_distance_of_highest.csv", rows)
    out["by_distance_of_highest"] = rows
    k0, k1 = both[:, 0], both[:, 7]
    m = both[:, 0] > 1                                           # 本当の1位でない山が、いちばん高く見えた原
    out["if_nothing_hides"] = {"first_pct": mean_ci(100.0 * (k1 == 1)), "rank_mid": int(q_inv(k1, 0.5)), "same_peak_pct": 100 * (k0 == k1).mean()}
    out["when_not_first"] = {"fields": int(m.sum()), "nearer_than_top_pct": 100 * (both[m, 1] < both[m, 4]).mean(), "height_ratio_mid": q_inv(both[m, 2] / both[m, 5], 0.5),
                             "distance_ratio_mid": q_inv(both[m, 1] / both[m, 4], 0.5)}

    # ---- 決まりを変える（1,000の原ずつ） ----
    pick = lambda T: {q: v for q, v in summary(T).items() if q in ("fields", "first_pct", "first_ci", "rank_mid", "rank_mean")}
    var = [{"rule": f"真ん中{int(m)}m・広がり{w}倍", "mid_m": m, "wide": w, **pick(looks(1000, mid=m, wide=w))} for m in MIDS for w in WIDES]
    oth = [{"rule": n, **pick(looks(1000, **k))} for n, k in OTHERS]
    write_csv(RES / "height_and_width.csv", var)
    write_csv(RES / "other_rules.csv", oth)
    out["height_and_width"], out["other_rules"] = var, oth
    out["steps"] = {f"{s}m": pick(looks(200, step=s)) for s in (300.0, 150.0, 75.0)}

    cnt = np.bincount(both[:, 0].astype(int), minlength=N + 1)
    write_csv(DATA / "rank_counts.csv", [{"true_rank": i, "fields": int(cnt[i]), "pct": 100 * cnt[i] / len(both)} for i in range(1, N + 1)])

    # ---- 図1：順が主な値と同じ原のうち、2つの山の距離が真ん中の値にいちばん近い原 ----
    s = out["main"]
    ok = np.flatnonzero((T[:200, 0] == s["rank_mid"]) & (T[:200, 6] == 1))
    r = int(ok[np.argmin(np.abs(T[ok, 1] - s["distance_mid_km"]) / 10 + np.abs(T[ok, 4] - s["top_distance_mid_km"]) / 36)])
    x, h, seen, ang, D, bur = see(r)
    i, t = int(np.where(seen, ang, -99.0).argmax()), int(h.argmax())
    out["picture_field"] = {"field": r, "looks_highest": {"rank": int((h > h[i]).sum() + 1), "height_m": h[i], "distance_km": D[i] / 1e3, "angle_deg": ang[i]},
                            "highest": {"height_m": h[t], "distance_km": D[t] / 1e3, "angle_deg": ang[t]}}
    write_csv(DATA / "picture_field.csv", [{"distance_km": D[j] / 1e3, "height_m": h[j], "angle_deg": ang[j], "seen": bool(seen[j]), "buried": bool(bur[j])} for j in range(N)])
    fig, ax = plt.subplots(figsize=(8.8, 5))
    d = np.linspace(500, 51000, 200)
    eye = EYE
    for a_ in (0.5, 1, 2, 3, 5):
        y = eye + d * np.tan(np.deg2rad(a_)) + d ** 2 / (2 * ROUND_R)
        q = y < 2350
        ax.plot(d[q] / 1e3, y[q], color=INK, lw=0.6, ls=":")
        ax.text(d[q][-1] / 1e3 + 0.3, min(y[q][-1], 2350), f"{a_}度", fontsize=8.5, color=INK, va="center")
    rest = seen & (np.arange(N) != i) & (np.arange(N) != t)
    ax.scatter(D[rest] / 1e3, h[rest], s=34, color=BLUE, label="見える頂", zorder=3)
    hid = ~seen & ~bur
    ax.scatter(D[hid] / 1e3, h[hid], s=34, color=GRAY, label="隠れた頂", zorder=3)
    ax.scatter(D[i] / 1e3, h[i], s=110, color=GREEN, marker="^", zorder=4, label=f"いちばん高く見える頂（{round_half_up(ang[i], 1)}度、本当は{int((h > h[i]).sum() + 1)}番目）")
    ax.scatter(D[t] / 1e3, h[t], s=110, color=ORANGE, marker="^", zorder=4, label=f"本当にいちばん高い山（{round_half_up(ang[t], 1)}度）")
    ax.set(xlim=(0, 54), ylim=(0, 2500), xlabel="人からの距離（km）", ylabel="山の本当の高さ（m）")
    ax.legend(fontsize=9, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title(f"点線は、同じ角度に見上げる高さ。近い山は低くても高く見える\n（番号{r}の原。始めの200のうち、順が{s['rank_mid']}番目で、2つの山の距離が真ん中の値に近い）", loc="left", fontsize=11)
    save(fig, "a4042_one_field.png", SRC + "。埋もれた山は描いていない")

    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    p = 100 * cnt[1:] / len(both)
    ax.bar(np.arange(1, N + 1), p, color=[ORANGE] + [GREEN] * (N - 1), width=0.8)
    ax.text(1.7, p[0], f"本当に1番高い山 {round_half_up(p[0], 1)}%", va="center", fontsize=10)
    q = out["fields10000"]["rank_mid"]
    ax.plot([q, q], [0, p[0] * 0.78], color=INK, lw=1, ls="--")
    ax.text(q + 0.6, p[0] * 0.72, "真ん中の値は7〜8番目", fontsize=10, va="center")
    ax.set(xlim=(0, N + 1), ylim=(0, p[0] * 1.12), xlabel="いちばん高く見えた山の、本当の高さの順（60の山の中）", ylabel="原の割合（%）")
    ax.set_title("いちばん高く見える山の本当の順は、下の方まで広がる（1万の原）", loc="left")
    save(fig, "a4042_true_rank.png", "出典：作成者が置いた架空の原と山（記事4042、乱数の種 404291・404292）")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(np.arange(4) - 0.2, [q["fields_pct"] for q in rows], 0.38, color=LIGHT, label="本当の1番がこの距離にある原")
    ax.bar(np.arange(4) + 0.2, [q["first_pct"] for q in rows], 0.38, color=ORANGE, label="その原で、本当の1番がいちばん高く見える割合", yerr=[q["first_ci"] for q in rows], ecolor=INK, capsize=2)
    for j, q in enumerate(rows):
        ax.text(j - 0.2, q["fields_pct"] + 1.5, f"{round_half_up(q['fields_pct'], 1)}", ha="center", fontsize=9)
        ax.text(j + 0.2, q["first_pct"] + q["first_ci"] + 1.5, f"{round_half_up(q['first_pct'], 1)}", ha="center", fontsize=9)
    ax.set(xticks=range(4), xticklabels=["5〜15km", "15〜25km", "25〜35km", "35〜50km"], ylim=(0, 100), xlabel="本当にいちばん高い山までの距離", ylabel="%")
    ax.legend(fontsize=9.5, frameon=False, loc="upper right")
    ax.set_title("本当の1番は、近ければ高く見えるが、遠くにある原の方が多い（1万の原）", loc="left")
    save(fig, "a4042_by_distance.png", "出典：作成者が置いた架空の原と山（記事4042、乱数の種 404291・404292）。縦の線は1.96×標準誤差")
    with open(RES / "a4042_main.json", "w", encoding="utf-8") as f:
        json.dump(clean(out), f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
