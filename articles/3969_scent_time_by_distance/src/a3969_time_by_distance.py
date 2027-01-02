"""3969 風下へ5m・10m・20m離れて立つと、香る時間は全体の何%ずつなのか？

共通の場（場の種3969）をそのまま使う。風下の真ん中に立ち、濃さが線（0.02）を超えた秒の割合を、200通り×20分で数える。
"""
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3969
SRC = "出典：作成者が置いた架空の場（乱数の種 3969）。記事3969"
REDO = [NO * 100 + j for j in range(1, 6)]
CHANGES = [("向きのゆれ10度", {}, {"turn": 10.}, LINE), ("向きのゆれ35度", {}, {"turn": 35.}, LINE), ("広がり0.08m", {}, {"spread": .08}, LINE),
           ("広がり0.16m", {}, {"spread": .16}, LINE), ("横流れなし", {}, {"side": 0.}, LINE), ("線0.01（花2倍と同じ）", {}, {}, .01), ("線0.04（花半分と同じ）", {}, {}, .04),
           ("動かす刻み0.5秒", {"dt": .5}, {}, LINE), ("動かす刻み0.25秒", {"dt": .25}, {}, LINE), ("放す間0.5秒", {"dt": .5, "every": .5}, {}, LINE)]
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


def main():
    t0 = time.time()
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    P = downwind(); K = range(len(DISTANCES))
    air = make_air(NO); c = smell(air, P); h = c > LINE; deg, v = wind_now(air)
    out["check_by_hand_max_diff"] = float(max(np.abs(by_hand(air, r, P) - c[r]).max() for r in (0, 1, 2)))
    each = h.mean(1)                                                 # 通りごとの香る時間
    q = lambda k, p: r4(100 * np.quantile(each[:, k], p, method="inverted_cdf"))
    F = straight_mean(DISTANCES)
    out["main"] = [{"distance": d, "time": av(each[:, k]), "run_q10": q(k, .1), "run_q90": q(k, .9), "run_min": q(k, 0), "run_max": q(k, 1),
                    "mean_smell": r4(c[:, :, k].mean()), "straight_smell": r4(F[k])} for k, d in enumerate(DISTANCES)]
    out["straight_reach_m"] = r4(straight_reach())
    R = [(smell(make_air(s), P) > LINE).mean(1) for s in REDO]; M = np.array([100 * r.mean(0) for r in R])
    out["remake5"] = [{"distance": d, "min": r4(M[:, k].min()), "max": r4(M[:, k].max()), "all_1000": av(np.concatenate([r[:, k] for r in R]))} for k, d in enumerate(DISTANCES)]
    print("main", round(time.time() - t0, 1), flush=True)

    # ---- 決まりを1つずつ変える（同じ種。刻み・放す間の行だけは乱数の並びが変わる） ----
    S = [{"setting": "もと", "time": [av(each[:, k]) for k in K]}]
    for name, draw, kw, line in CHANGES:
        x = c if not draw and not kw else smell(make_air(NO, **draw) if draw else air, P, **kw)
        S.append({"setting": name, "time": [av((x[:, :, k] > line).mean(1)) for k in K]})
    out["settings"] = S
    print("settings", round(time.time() - t0, 1), flush=True)

    # ---- その秒の風の向きが、真ん中から何度それているか ----
    off = np.abs(deg); edges = list(range(0, 60, 5)) + [200]; T = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (off >= a) & (off < b)
        T.append({"from": a, "to": None if b == 200 else b, "share_of_time": r4(pct(m)), "time": [r4(100 * h[:, :, k][m].mean()) for k in K]})
    out["by_wind_off"] = T
    out["wind_off_when"] = [{"distance": d, "scent": r4(off[h[:, :, k]].mean()), "no_scent": r4(off[~h[:, :, k]].mean()),
                             "no_scent_over20": r4(100 * (off[~h[:, :, k]] > 20).mean()), "within10": r4(100 * h[:, :, k][off < 10].mean())} for k, d in enumerate(DISTANCES)]

    # ---- 図1の通り：5・10・20mの香る時間が、どれも平均に近い通り ----
    run = int(np.argmin(sum(((each[:, k] - each[:, k].mean()) / each[:, k].std()) ** 2 for k in (0, 1, 3)))); g = h[run][:, [0, 1, 3]]
    on = int(np.flatnonzero(g.all(1) & (off[run] < 3))[0]); no = int(np.flatnonzero(~g.any(1) & (off[run] > 35))[0])
    out["picture"] = {"run": run + 1, "time_5_10_20": [r4(100 * each[run, k]) for k in (0, 1, 3)],
                      "seconds": [on + 1, no + 1], "deg": [r4(deg[run, i]) for i in (on, no)], "smell_5_10_20": [[r4(c[run, i, k]) for k in (0, 1, 3)] for i in (on, no)]}
    (RES / "a3969_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    wcsv(RES / "distance.csv", ["distance_m", "time_pct", "time_pm", "run_q10_pct", "run_q90_pct", "remake5_min_pct", "remake5_max_pct", "all1000_pct", "all1000_pm", "mean_smell", "straight_wind_smell"],
         [[a["distance"], a["time"]["mean"], a["time"]["pm"], a["run_q10"], a["run_q90"], b["min"], b["max"], b["all_1000"]["mean"], b["all_1000"]["pm"], a["mean_smell"], a["straight_smell"]] for a, b in zip(out["main"], out["remake5"])])
    wcsv(RES / "settings.csv", ["setting"] + [f"time_{d}m_{x}" for d in DISTANCES for x in ("pct", "pm")], [[r["setting"]] + [t[x] for t in r["time"] for x in ("mean", "pm")] for r in S])
    wcsv(RES / "by_wind_off.csv", ["wind_off_from_deg", "wind_off_to_deg", "share_of_time_pct"] + [f"time_{d}m_pct" for d in DISTANCES],
         [[r["from"], "" if r["to"] is None else r["to"], r["share_of_time"]] + r["time"] for r in T])
    wcsv(DATA / "runs.csv", ["run"] + [f"seconds_{d}m" for d in DISTANCES], [[i + 1] + [int(x) for x in h[i].sum(0)] for i in range(RUNS)])

    # ---- 図1：上から見た2つの秒 ----
    fig, axs = plt.subplots(2, 1, figsize=(9, 8.2))
    for ax, i, nm in zip(axs, (on, no), ("風が真ん中へ向いた秒", "風が真ん中からそれた秒")):
        for x, y, s in zip(*puffs_at(air, run, i + 1)):
            ax.add_patch(plt.Circle((x, y), s, color=LIGHT, alpha=.35, lw=0))
        ax.plot(0, 0, "^", color=GREEN, ms=12, label="香る木"); ax.axhline(0, color=GRAY, lw=.8, ls=":")
        for d, k in ((5, 0), (10, 1), (20, 3)):
            ok = h[run, i, k]; ax.plot(d, 0, "o", ms=9, mfc=INK if ok else "white", mec=INK, zorder=3)
            ax.text(d, 1.1, f"{d}m\n{'香る' if ok else '香らない'}", ha="center", fontsize=10, zorder=4)
        t = np.deg2rad(deg[run, i]); ax.annotate("", (-6 + 4 * np.cos(t), 6.5 + 4 * np.sin(t)) if t < 0 else (-6 + 4 * np.cos(t), 4 + 4 * np.sin(t)), (-6, 6.5) if t < 0 else (-6, 4), arrowprops=dict(arrowstyle="->", color=INK, lw=1.8))
        ax.text(-7, 9.3, "その秒の風", fontsize=10); ax.set_xlim(-8, 30); ax.set_ylim(-11, 11); ax.set_aspect("equal"); ax.set_ylabel("横（m）")
        ax.set_title(f"{nm}（{round_half_up(abs(deg[run, i]), 0):.0f}度のずれ）", fontsize=12)
    axs[1].set_xlabel("ならした風の風下へ（m）"); axs[0].legend(frameon=False, loc="lower left")
    fig.suptitle("香りのかたまりの列は、風の向きといっしょに振れる", y=.98); fig.tight_layout()
    save(fig, "a3969_from_above.png", SRC + "。青い丸の半径は、かたまりの大きさ（標準偏差）。5・10・20mの香る時間がどれも平均に近い通りから選んだ")

    # ---- 図2：距離と香る時間 ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); Y = [r["time"]["mean"] for r in out["main"]]
    ax.vlines(DISTANCES, [r["run_q10"] for r in out["main"]], [r["run_q90"] for r in out["main"]], color=LIGHT, lw=10, label="20分ごとの10%点〜90%点")
    ax.plot(DISTANCES, Y, "o-", color=BLUE, label="200通りの平均")
    for j, m in enumerate(M): ax.plot(DISTANCES, m, "x", color=GRAY, ms=5, zorder=4, label="作り直し5通り" if j == 0 else None)
    for d, y in zip(DISTANCES, Y): ax.text(d + (.7 if d < 30 else -1.3), y + (2.2 if d < 30 else 4), f"約{round_half_up(y, 0):.0f}%", fontsize=10.5)
    ax.axvline(straight_reach(), color=INK, ls=":", lw=1.2); ax.text(straight_reach() - .3, 60, "式：風がまっすぐなら、ここまで\nならした濃さが線より高い", ha="right", fontsize=9.5)
    ax.set_xlim(0, 34); ax.set_ylim(0, 103); ax.set_xlabel("風下の真ん中へ、木からの距離（m）"); ax.set_ylabel("香る時間（%）"); ax.legend(frameon=False, loc="lower left")
    ax.set_title("離れるほど香る時間は減り、20mを過ぎると急に減る"); save(fig, "a3969_by_distance.png", SRC)

    # ---- 図3：置き方を変える ----
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 5), sharey=True); names = [r["setting"] for r in S]; yy = np.arange(len(S))[::-1]
    for ax, d, k in zip(axs, (5, 10, 20), (0, 1, 3)):
        ax.barh(yy, [r["time"][k]["mean"] for r in S], color=[BLUE] + [GRAY] * (len(S) - 1), height=.68); ax.axvline(S[0]["time"][k]["mean"], color=BLUE, lw=1, ls=":")
        for y, r in zip(yy, S): ax.text(r["time"][k]["mean"] + 1.5, y, f"{round_half_up(r['time'][k]['mean'], 0):.0f}%", va="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.6))
        ax.set_xlim(0, 112); ax.set_xticks(range(0, 101, 25)); ax.set_title(f"風下{d}m"); ax.set_xlabel("香る時間（%）")
    axs[0].set_yticks(yy); axs[0].set_yticklabels(names, fontsize=9.5); fig.suptitle("5・10mは風の向きのゆれで、20mはかたまりの広がりと線でも大きく動く"); fig.tight_layout()
    save(fig, "a3969_settings.png", SRC + "。200通りの平均。青がもとの置き方")

    # ---- 図4：その秒の風のずれ ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); X = [r["from"] + 2.5 for r in T]
    for d, k, ls, mk in ((5, 0, "-", "o"), (10, 1, "--", "s"), (20, 3, "-.", "^")): ax.plot(X, [r["time"][k] for r in T], ls=ls, marker=mk, color=BLUE, label=f"風下{d}m")
    ax.set_xticks([r["from"] for r in T]); ax.set_xticklabels([str(r["from"]) for r in T]); ax.set_xlim(0, 60); ax.set_ylim(0, 103); ax.set_xlabel("その秒の風の、真ん中からのずれ（度。右の端の点は55度以上の秒の合計）")
    ax.set_ylabel("香っている割合（%）"); ax.legend(frameon=False); ax.set_title("近い所で香らないのは、おもに風が大きくそれた秒")
    save(fig, "a3969_by_wind_off.png", SRC + "。5度ずつに分けた")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
