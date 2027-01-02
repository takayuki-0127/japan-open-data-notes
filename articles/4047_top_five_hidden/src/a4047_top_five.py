"""4047 本当に高い方から5つの山のうち、頂がほかの山に隠れて見えないのは平均いくつで、いちばん高い山が見えない原は何%あるのか？（山並みの見え方）

高い5つだけに線を引く軽い数え方（see_some）を使い、始めの2,000の原で、全部の頂へ線を引く共通の場の数え方と同じになるかを確かめる。
埋もれた山も「見えない」に入れる。見えない高い山を隠している山は、目と頂を結ぶ線の上でいちばん高く見える地面を持つ山とする。
"""
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, look, stand, ground, fall, tilt, field_check, rounded, FIELD_EXPECTED, STEP, ROUND_R,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, BROWN)

SRC = "出典：作成者が置いた架空の場（記事4047、乱数の種 4041）"
BANDS = ((5, 15), (15, 25), (25, 35), (35, 50))
TOP = 5


def ci(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "ci": float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def see_some(idx, eye, x, h, w):
    """idx の山だけを見る。返り値：見える、埋もれている、隠している（埋めている）山の番号（見えるなら −1）、隠す所までの距離"""
    D2 = (x ** 2).sum(1); out = []
    for i in idx:
        d = np.sqrt(D2[i]); e2 = ((x - x[i]) ** 2).sum(1); z = h * fall(e2, w); z[i] = 0.0
        if z.max() > h[i]:
            out.append((False, True, int(z.argmax()), d)); continue
        g = np.arange(STEP, d - 1, STEP); t = x @ (x[i] / d); p2 = np.maximum(D2 - t ** 2, 0.0); m = h * fall(p2, w) > 1.0; m[i] = False; m = np.flatnonzero(m)
        if len(m) == 0:
            out.append((True, False, -1, 0.0)); continue
        z = h[m, None] * fall(p2[m, None] + (g - t[m, None]) ** 2, w[m, None]); a = tilt(z.max(0), g, eye); j = int(a.argmax())
        out.append((False, False, int(m[z[:, j].argmax()]), g[j]) if a[j] > tilt(h[i], d, eye) else (True, False, -1, 0.0))
    return out


def run(K, check=False, **k):
    """1つの原・1つの高い山につき1行：原、高さの順、距離km、高さ、見える、埋もれている、隠す山の距離km・高さ・高さの順"""
    rows = []; diff = 0; rate = []
    for r in range(K):
        x, h, w, _ = make_field(r, **k); eye = stand(x, h, w); o = np.argsort(-h); D = np.hypot(x[:, 0], x[:, 1]); q = see_some(o[:TOP], eye, x, h, w)
        for j, (s, b, c, g) in enumerate(q):
            i = o[j]; rows.append((r, j + 1, D[i] / 1e3, h[i], s, b, D[c] / 1e3 if c >= 0 else 0, h[c] if c >= 0 else 0, int((h > h[c]).sum()) + 1 if c >= 0 else 0, g / 1e3))
        if check:
            s, a, d, b = look((0, 0), eye, x, h, w); diff += int((s[o[:TOP]] != np.array([v[0] for v in q])).sum()); rate.append((~s).sum())
    return np.array(rows, float), diff, rate


def summary(R):
    n = int(R[:, 0].max()) + 1; H = 1 - R[:, 4].reshape(n, TOP); one = R[:, 1] == 1
    return {"runs": n, "hidden_mean": ci(H.sum(1)), "top1_hidden_pct": ci(100 * H[:, 0]), "buried_mean": float(R[:, 5].sum() / n), "top1_buried_pct": float(100 * R[one, 5].mean()),
            "by_rank_hidden_pct": [float(100 * H[:, j].mean()) for j in range(TOP)], "count_share_pct": [float(100 * (H.sum(1) == v).mean()) for v in range(TOP + 1)],
            "none_hidden_pct": float(100 * (H.sum(1) == 0).mean())}


def by_distance(R):
    out = []; one = R[:, 1] == 1
    for lo, hi in BANDS:
        m = (R[:, 2] >= lo) & (R[:, 2] < hi)
        out.append({"band_km": f"{lo}〜{hi}", "top1_fields": int((m & one).sum()), "top1_share_pct": float(100 * (m & one).sum() / one.sum()), "top1_hidden_pct": float(100 * (1 - R[m & one, 4]).mean()), "top5_hidden_pct": float(100 * (1 - R[m, 4]).mean())})
    return out


def hiders(R):
    """見えない高い山（埋もれた山を除く）を隠している山"""
    v = R[(R[:, 4] == 0) & (R[:, 5] == 0)]; q = lambda c, p: float(np.quantile(v[:, c], p, method="inverted_cdf"))
    return {"cases": int(len(v)), "hider_distance_km_q25_50_75": [q(6, p) for p in (.25, .5, .75)], "hider_height_m_q25_50_75": [q(7, p) for p in (.25, .5, .75)], "hidden_distance_km_median": q(2, .5), "hidden_height_m_median": q(3, .5),
            "hider_lower_pct": float(100 * (v[:, 7] < v[:, 3]).mean()), "hider_also_top5_pct": float(100 * (v[:, 8] <= 5).mean()), "height_ratio_median": float(np.quantile(v[:, 7] / v[:, 3], .5, method="inverted_cdf")),
            "distance_ratio_median": float(np.quantile(v[:, 6] / v[:, 2], .5, method="inverted_cdf")), "hider_below_field_middle_pct": float(100 * (v[:, 8] > 30).mean()), "hider_within_15km_pct": float(100 * (v[:, 6] < 15).mean())}


def main():
    t0 = time.time()
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    R, diff, rate = run(2000, check=True); out["main"] = summary(R); out["main"]["differences_from_full_look"] = diff; out["main"]["all_mountains_unseen_pct"] = float(100 * np.mean(rate) / 60)
    print("main", round(time.time() - t0, 1), flush=True)
    redo = []
    for q in range(1, 6):
        s = summary(run(1000, seed=404700 + q)[0]); redo.append({"seed": 404700 + q, "runs": 1000, "hidden_mean": s["hidden_mean"]["mean"], "top1_hidden_pct": s["top1_hidden_pct"]["mean"]})
    big = [run(5000, seed=z)[0] for z in (404791, 404792)]; bs = [summary(b) for b in big]
    for z, s in zip((404791, 404792), bs):
        redo.append({"seed": z, "runs": 5000, "hidden_mean": s["hidden_mean"]["mean"], "top1_hidden_pct": s["top1_hidden_pct"]["mean"]})
    out["redo"] = redo; out["big"] = bs; out["big_by_distance"] = [by_distance(b) for b in big]; both = big[1].copy(); both[:, 0] += 5000; both = np.vstack([big[0], both]); out["big_together"] = summary(both); out["big_together_by_distance"] = by_distance(both); out["hiders"] = hiders(both)
    print("big", round(time.time() - t0, 1), flush=True)
    var = []
    todo = [(f"広がり{w}倍・真ん中の値{m}m", dict(wide=w, mid=float(m))) for m in (400, 700, 1000) for w in (2.0, 2.5, 3.5)] + [("山30", dict(n=30)), ("山120", dict(n=120)), ("高さのばらつき0.25", dict(sd=.25)), ("高さのばらつき0.6", dict(sd=.6))]
    for name, k in todo:
        s = summary(run(1000, **k)[0]); var.append({"variant": name, "runs": 1000, "hidden_mean": s["hidden_mean"]["mean"], "hidden_ci": s["hidden_mean"]["ci"], "top1_hidden_pct": s["top1_hidden_pct"]["mean"], "top1_ci": s["top1_hidden_pct"]["ci"]})
    out["variants"] = var; print("variants", round(time.time() - t0, 1), flush=True)
    wcsv(RES / "variants.csv", var); wcsv(RES / "redo.csv", redo); wcsv(RES / "by_distance.csv", out["big_together_by_distance"])
    wcsv(DATA / "top5_by_mountain.csv", [{"field": int(v[0]), "height_rank": int(v[1]), "distance_km": float(v[2]), "height_m": float(v[3]), "seen": int(v[4]), "buried": int(v[5]), "hider_distance_km": float(v[6]), "hider_height_m": float(v[7]), "hider_height_rank": int(v[8])} for v in R])

    # 図1：いちばん高い山が、近くの低い山に隠れる断面。高い5つのうち見えないのがこの1つだけの原から選ぶ
    n = (1 - R[:, 4]).reshape(-1, 5).sum(1); f1 = R[R[:, 1] == 1]; mid = np.array([out["hiders"]["hidden_distance_km_median"], out["hiders"]["hider_distance_km_q25_50_75"][1]])
    ok = np.flatnonzero((n == 1) & (f1[:, 4] == 0) & (f1[:, 5] == 0)); r = int(ok[np.argmin(np.abs(f1[ok][:, 2] - mid[0]) + np.abs(f1[ok][:, 6] - mid[1]))])
    x, h, w, _ = make_field(r); eye = stand(x, h, w); i = int(h.argmax()); d = np.hypot(*x[i]); g = np.arange(0, d + 5000, 50.); sink = g ** 2 / (2 * ROUND_R); z = ground(g[:, None] * x[i] / d, x, h, w) - sink; top = h[i] - d * d / (2 * ROUND_R)
    c = see_some([i], eye, x, h, w)[0][2]; hx = see_some([i], eye, x, h, w)[0][3]; hz = float(ground(hx * x[i] / d, x, h, w)) - hx ** 2 / (2 * ROUND_R)
    out["figure1"] = {"field": r, "distance_km": float(d / 1e3), "height_m": float(h[i]), "hider_height_m": float(h[c]), "hider_distance_km": float(np.hypot(*x[c]) / 1e3)}
    fig, ax = plt.subplots(figsize=(9.5, 4)); ax.fill_between(g / 1e3, -sink.max() - 60, z, color=LIGHT, lw=0); ax.plot([0, d / 1e3], [eye, top], color=INK, lw=1.1); ax.plot(0, eye, "o", color=INK, ms=5); ax.text(.4, eye + 45, "目", fontsize=10)
    ax.plot(d / 1e3, top, "^", color=ORANGE, ms=12); ax.annotate(f"いちばん高い山（{h[i]:,.0f}m）", (d / 1e3, top), xytext=(-12, 8), textcoords="offset points", ha="right", fontsize=10)
    ax.annotate(f"隠している山\n（頂は{h[c]:,.0f}m）", (hx / 1e3, hz), xytext=(0, 26), textcoords="offset points", ha="center", fontsize=10, arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    ax.set_ylim(-sink.max() - 60, max(top, z.max()) * 1.2); ax.set_xlim(-.5, g[-1] / 1e3); ax.set_xlabel("目からの距離（km）"); ax.set_ylabel("高さ（m）"); ax.set_title("いちばん高い山の頂が、手前の低い山に隠れる", fontsize=12)
    ratio = (g[-1] / 9.5) / ((max(top, z.max()) * 1.2 + sink.max() + 60) / 4)
    save(fig, "a4047_cross_section.png", SRC + f"。高い5つのうち見えないのがこの1つだけの原（番号{r}）。目と頂を結ぶ線にそった断面。縦は約{round(ratio)}倍に引きのばし、遠い所ほど丸みの分だけ下げて描いた", y=-.03)

    # 図2：見えない数の分布
    fig, ax = plt.subplots(figsize=(8, 4.2)); v = out["big_together"]["count_share_pct"]; ax.bar(range(6), v, color=[ORANGE] + [GRAY] * 5, width=.65)
    for a, p in enumerate(v):
        ax.text(a, p + .8, f"{p:.1f}%", ha="center", fontsize=10)
    ax.set_xlabel("高い方から5つの山のうち、見えない数"); ax.set_ylabel("原の割合（%）"); ax.set_ylim(0, max(v) * 1.18); ax.set_title("高い5つのうち、いくつ見えないか（10,000の原）", fontsize=12)
    save(fig, "a4047_number_hidden.png", SRC.replace("4041", "404791・404792") + "。橙は5つとも見える原", y=-.04)

    # 図3：距離と置き方
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3)); B = out["big_together_by_distance"]; y = [b["top1_hidden_pct"] for b in B]; axes[0].bar(range(4), y, color=GRAY, width=.6)
    for a, p in enumerate(y):
        axes[0].text(a, p + .5, f"{p:.1f}%", ha="center", fontsize=9.5)
    axes[0].set_xticks(range(4)); axes[0].set_xticklabels([b["band_km"] + "km" for b in B]); axes[0].set_ylim(0, 32); axes[0].set_xlabel("いちばん高い山までの距離"); axes[0].set_ylabel("頂が見えない原の割合（%）"); axes[0].set_title("いちばん高い山が見えない割合", fontsize=11.5)
    for j, (m, mk, ls) in enumerate(((400, "o", ":"), (700, "s", "-"), (1000, "^", "--"))):
        q = [p["hidden_mean"] for p in var[3 * j:3 * j + 3]]; axes[1].plot((2, 2.5, 3.5), q, mk + ls, color=ORANGE, mfc=ORANGE if m == 700 else "white", ms=8); axes[1].text(3.56, q[2], f"真ん中の値{m:,}m", va="center", fontsize=9)
    axes[1].set_xlim(1.85, 4.45); axes[1].set_xticks((2, 2.5, 3.5)); axes[1].set_xticklabels(["2倍", "2.5倍", "3.5倍"]); axes[1].set_ylim(0, None); axes[1].set_xlabel("山の広がり（半値の幅÷高さ）"); axes[1].set_ylabel("高い5つのうち見えない数の平均"); axes[1].set_title("高さと広がりを変えたとき", fontsize=11.5)
    fig.tight_layout(); save(fig, "a4047_distance_and_settings.png", "出典：作成者が置いた架空の場（記事4047。左は乱数の種 404791・404792 の10,000の原、右は種 4041 の1,000の原ずつ）")
    with open(RES / "a4047_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
