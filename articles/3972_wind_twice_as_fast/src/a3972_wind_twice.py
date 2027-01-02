"""3972 風が2倍の速さになると、風下10mと20mで香る時間は、それぞれ何割に減るのか？

共通の場の決まりのまま、風の速さの平均だけを秒速1mから2mにする。同じ200通りの風の引き方で、香る時間の平均どうしを割る。
"""
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3972
SRC = "出典：作成者が置いた架空の場（乱数の種 3972）。記事3972"
REDO = [NO * 100 + j for j in range(1, 6)]
P = downwind((10, 20))
CHANGES = [("向きのゆれ10度", {}, {"turn": 10.}, LINE), ("向きのゆれ35度", {}, {"turn": 35.}, LINE), ("横流れなし", {}, {"side": 0.}, LINE), ("横流れ秒速0.3m", {}, {"side": .3}, LINE),
           ("広がり0.08m", {}, {"spread": .08}, LINE), ("広がり0.16m", {}, {"spread": .16}, LINE), ("線0.01（花2倍と同じ）", {}, {}, .01), ("線0.04（花半分と同じ）", {}, {}, .04),
           ("放す間0.5秒", {"dt": .5, "every": .5}, {}, LINE), ("動かす刻み0.25秒", {"dt": .25}, {}, LINE)]
r4 = lambda v: round_half_up(v, 4)


def av(x):
    """通りごとの割合（0〜1）→ 平均% と ±1.96×標準誤差"""
    m, e = spread_of(100 * np.asarray(x, float))
    return {"mean": r4(m), "pm": r4(e)}


def wcsv(path, head, body):
    with open(path, "w", encoding="utf-8", newline="") as fp:
        q = csv.writer(fp, lineterminator="\n"); q.writerow(head); q.writerows(body)
    with open(path, encoding="utf-8", newline="") as fp:
        assert {len(r) for r in csv.reader(fp)} == {len(head)}, path


def by_hand(air, run, points, speed=SPEED, side=SIDE):
    """別の作り（照らし合わせ用）：かたまりを1つずつ持ち、1刻みずつ動かして、立つ所の濃さを足す"""
    dt, gap = air["dt"], int(round(air["every"] / air["dt"])); deg, v = wind(air, speed); out = []
    x = y = way = age = own = np.zeros(0); first = int(round(air["life"] / dt))
    for i in range(v.shape[1]):
        if i % gap == 0:
            x, y, way, age = (np.append(q, 0.0) for q in (x, y, way, age)); own = np.append(own, side * air["side"][0][run, i // gap])
        a = np.deg2rad(deg[run, i]); s = v[run, i]
        x = x + s * np.cos(a) * dt; y = y + (s * np.sin(a) + own) * dt; way = way + s * dt; age = age + dt
        keep = age <= air["life"] + 1e-9; x, y, way, age, own = (q[keep] for q in (x, y, way, age, own))
        if i >= first:
            z = START + SPREAD * way
            out.append([float(np.sum(2 * air["every"] / ((2 * np.pi) ** 1.5 * z ** 3) * np.exp(-((x - p) ** 2 + (y - q) ** 2) / (2 * z * z)))) for p, q in points])
    return np.array(out)


def each_run(air, line=LINE, pts=P, **kw):
    """通り×立つ所の、香る時間（0〜1）"""
    return (smell(air, pts, **kw) > line).mean(1)


def two(air, line=LINE, **kw):
    """もとの風と2倍の風の香る時間と、その比（平均どうしの割り算）"""
    a, b = each_run(air, line, **kw), each_run(air, line, **{**kw, "speed": 2.})
    return a, b, {"slow": [av(a[:, k]) for k in (0, 1)], "fast": [av(b[:, k]) for k in (0, 1)], "ratio": [r4(b[:, k].mean() / a[:, k].mean()) for k in (0, 1)]}


def main():
    t0 = time.time()
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    air = make_air(NO); a, b, out["main"] = two(air); rng = np.random.default_rng([NO, 1]); i = rng.integers(0, RUNS, (2000, RUNS)); z = b[i].mean(1) / a[i].mean(1)
    out["main"]["ratio_redraw_range"] = [[r4(np.quantile(z[:, k], q, method="inverted_cdf")) for q in (.025, .975)] for k in (0, 1)]
    out["main"]["runs_not_less"] = [int((b[:, k] >= a[:, k]).sum()) for k in (0, 1)]
    c = smell(air, P, speed=2.); out["check_by_hand_max_diff"] = float(max(np.abs(by_hand(air, r, P, speed=2.) - c[r]).max() for r in (0, 1, 2)))
    out["straight_smell"] = {"slow": [r4(straight_mean(d)) for d in (10, 20)], "fast": [r4(straight_mean(d, speed=2.)) for d in (10, 20)], "reach_slow": r4(straight_reach()), "reach_fast": r4(straight_reach(speed=2.))}
    R = [two(make_air(s))[2] for s in REDO]; out["remake5"] = {}
    for k, d in ((0, "10m"), (1, "20m")):
        out["remake5"][d] = {n: {"min": r4(min(x)), "max": r4(max(x)), "mean": r4(np.mean(x))} for n, x in (("slow", [r["slow"][k]["mean"] for r in R]), ("fast", [r["fast"][k]["mean"] for r in R]), ("ratio", [r["ratio"][k] for r in R]))}
    print("main", round(time.time() - t0, 1), flush=True)

    S = [{"setting": "もと", **{k: out["main"][k] for k in ("slow", "fast", "ratio")}}]
    for name, draw, kw, line in CHANGES: S.append({"setting": name, **two(make_air(NO, **draw) if draw else air, line, **kw)[2]})
    out["settings"] = S
    print("settings", round(time.time() - t0, 1), flush=True)

    # ---- 風の速さを0.5〜3倍に（遅い風は届くまでが長いので、240秒追った値も並べる） ----
    Q = downwind((10, 20, 30)); long_ = make_air(NO, life=240); V = []
    for name, A, v in [("0.5倍", air, .5), ("0.5倍・追う240秒", long_, .5), ("もと", air, 1.), ("もと・追う240秒", long_, 1.), ("1.5倍", air, 1.5), ("2倍", air, 2.), ("3倍", air, 3.)]:
        x = each_run(A, pts=Q, speed=v); V.append({"wind": name, "speed": v, "life": A["life"], "time": [av(x[:, k]) for k in range(3)]})
    out["speeds"] = V
    # ---- 花の量半分とのくらべ ----
    quick = make_air(NO, change=10.); rare = make_air(NO, every=2.); H = []
    for name, A, kw in [("もと", air, {}), ("風2倍", air, {"speed": 2.}), ("花の量半分", air, {"amount": .5}), ("風2倍・横流れなし", air, {"speed": 2., "side": 0.}), ("花の量半分・横流れなし", air, {"amount": .5, "side": 0.}),
                        ("風2倍・横流れも2倍", air, {"speed": 2., "side": 2 * SIDE}), ("風2倍・横流れも2倍・変わる速さ10秒", quick, {"speed": 2., "side": 2 * SIDE}), ("花の量半分を2秒に1つで放す", rare, {"amount": .5})]:
        x = each_run(A, **kw); H.append({"case": name, "time": [av(x[:, k]) for k in (0, 1)]})
    out["wind_or_half_flowers"] = H
    (RES / "a3972_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    wcsv(RES / "settings.csv", ["setting"] + [f"{d}m_{w}_{x}" for d in (10, 20) for w, x in (("slow", "pct"), ("slow", "pm"), ("fast", "pct"), ("fast", "pm"), ("fast_over_slow", "ratio"))],
         [[r["setting"]] + [y for k in (0, 1) for y in (r["slow"][k]["mean"], r["slow"][k]["pm"], r["fast"][k]["mean"], r["fast"][k]["pm"], r["ratio"][k])] for r in S])
    wcsv(RES / "speeds.csv", ["wind", "speed_m_per_s", "followed_s"] + [f"time_{d}m_{x}" for d in (10, 20, 30) for x in ("pct", "pm")], [[r["wind"], r["speed"], r["life"]] + [t[x] for t in r["time"] for x in ("mean", "pm")] for r in V])
    wcsv(RES / "wind_or_half_flowers.csv", ["case"] + [f"time_{d}m_{x}" for d in (10, 20) for x in ("pct", "pm")], [[r["case"]] + [t[x] for t in r["time"] for x in ("mean", "pm")] for r in H])
    wcsv(DATA / "runs.csv", ["run"] + [f"{d}m_seconds_wind_{w}x" for d in (10, 20) for w in (1, 2)], [[j + 1] + [int(round(1200 * q[j, k])) for k in (0, 1) for q in (a, b)] for j in range(RUNS)])

    # ---- 図1：もとの風と2倍の風 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.6)); q = np.arange(2); W = .36; M = out["main"]
    for dx, key, col, nm in ((-W / 2, "slow", BLUE, "もとの風（平均秒速1m）"), (W / 2, "fast", ORANGE, "2倍の風（平均秒速2m）")):
        y = [M[key][k]["mean"] for k in (0, 1)]; ax.bar(q + dx, y, W * .94, color=col, label=nm); ax.errorbar(q + dx, y, [M[key][k]["pm"] for k in (0, 1)], fmt="none", ecolor=INK, capsize=4, lw=1.2)
        for k in (0, 1): ax.text(k + dx, y[k] + 2, f"約{round_half_up(y[k], 0):.0f}%", ha="center", fontsize=11)
    ax.set_xticks(q); ax.set_xticklabels([f"風下{d}m\n（比 約{round_half_up(M['ratio'][k], 2):.2f}）" for k, d in enumerate((10, 20))]); ax.set_ylim(0, 92); ax.set_ylabel("香る時間（%）"); ax.legend(frameon=False, loc="upper right")
    ax.set_title("風が2倍になると、近い所より遠い所で大きく減る"); save(fig, "a3972_two_winds.png", SRC + "。200通りの平均。縦の線は平均の幅", y=-.04)

    # ---- 図2：比は置き方で動く ----
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 5), sharey=True); yy = np.arange(len(S))[::-1]
    for ax, k, d in zip(axs, (0, 1), (10, 20)):
        ax.barh(yy, [r["ratio"][k] for r in S], color=[ORANGE] + [GRAY] * (len(S) - 1), height=.68); ax.axvline(1, color=INK, lw=1, ls=":"); ax.set_xlim(0, 1.05); ax.set_title(f"風下{d}m"); ax.set_xlabel("2倍の風の香る時間 ÷ もとの風の香る時間")
        for y, r in zip(yy, S): ax.text(r["ratio"][k] + .015, y, f"{round_half_up(r['ratio'][k], 2):.2f}", va="center", fontsize=9.5)
    axs[0].set_yticks(yy); axs[0].set_yticklabels([r["setting"] for r in S], fontsize=9.5); fig.suptitle("20mのほうが大きく減る向きはどの置き方でも同じ、比の大きさは動く"); fig.tight_layout(); save(fig, "a3972_settings.png", SRC + "。200通りの平均どうしの比。橙がもとの置き方")

    # ---- 図3：花の量半分とのくらべ ----
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True); T = {r["case"]: r["time"] for r in H}
    for ax, k, d in zip(axs, (0, 1), (10, 20)):
        for g, (w, f) in enumerate((("風2倍", "花の量半分"), ("風2倍・横流れなし", "花の量半分・横流れなし"))):
            for dx, n, col, hatch in ((-.19, w, ORANGE, None), (.19, f, "white", "///")):
                y = T[n][k]["mean"]; ax.bar(g + dx, y, .35, color=col, edgecolor=ORANGE, hatch=hatch, label=("風2倍" if hatch is None else "花の量半分") if g == 0 else None); ax.text(g + dx, y + 1.5, f"{round_half_up(y, 0):.0f}%", ha="center", fontsize=10.5)
        ax.axhline(T["もと"][k]["mean"], color=BLUE, ls="--", lw=1.4, label="もとの風・もとの花の量"); ax.set_xticks((0, 1)); ax.set_xticklabels(["かたまりの横流れあり\n（もとの決まり）", "横流れなし"]); ax.set_ylim(0, 96); ax.set_title(f"風下{d}m")
    axs[0].set_ylabel("香る時間（%）"); axs[1].legend(frameon=False, loc="upper right"); fig.suptitle("ならした濃さは同じ半分でも、風2倍と花の量半分では香る時間が違う"); fig.tight_layout(); save(fig, "a3972_half_flowers.png", SRC + "。200通りの平均")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
