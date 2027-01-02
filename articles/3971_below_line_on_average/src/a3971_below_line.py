"""3971 風下20mで20分ならした濃さが「香る線」より低いのに、実際に香っている時間は何%あるのか？

共通の場の決まりで、通りごとに風下20mの濃さを20分ならし、線（0.02）より低い通りだけを取り出して、線を超えた秒の割合を数える。
"""
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3971
SRC = "出典：作成者が置いた架空の場（乱数の種 3971）。記事3971"
REDO = [NO * 100 + j for j in range(1, 6)]
P = [(20., 0.)]
CHANGES = [("向きのゆれ10度", {}, {"turn": 10.}), ("向きのゆれ35度", {}, {"turn": 35.}), ("横流れなし", {}, {"side": 0.}), ("横流れ秒速0.3m", {}, {"side": .3}),
           ("広がり0.08m", {}, {"spread": .08}), ("広がり0.16m", {}, {"spread": .16}), ("風の変わる速さ60秒", {"change": 60.}, {}),
           ("放す間0.5秒", {"dt": .5, "every": .5}, {}), ("動かす刻み0.5秒", {"dt": .5}, {}), ("動かす刻み0.25秒", {"dt": .25}, {})]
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


def low_runs(c, line=LINE):
    """通りごとに20分ならして、線より低い通りだけの香る時間を出す。c は通り×刻み（20m）"""
    m, t = c.mean(1), (c > line).mean(1); low = m < line; n = int(low.sum())
    q = lambda p: r4(100 * np.quantile(t[low], p, method="inverted_cdf")) if n else None
    return {"mean_smell_x100": r4(100 * m.mean()), "low_runs": n, "low_pct": r4(pct(low)), "time_low": av(t[low]) if n > 1 else None, "low_q10": q(.1), "low_q90": q(.9),
            "low_min": q(0), "low_max": q(1), "time_all": av(t), "time_high": av(t[~low]) if (~low).sum() > 1 else None}


def main():
    t0 = time.time()
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    air = make_air(NO); c = smell(air, P)[:, :, 0]; out["main"] = low_runs(c); out["straight_smell_20m"] = r4(straight_mean(20))
    out["check_by_hand_max_diff"] = float(max(np.abs(by_hand(air, r, P)[:, 0] - c[r]).max() for r in (0, 1, 2)))
    R = [low_runs(smell(make_air(s), P)[:, :, 0]) for s in REDO]; out["remake5"] = {}
    for k, f in (("low_pct", lambda r: r["low_pct"]), ("time_low", lambda r: r["time_low"]["mean"]), ("time_all", lambda r: r["time_all"]["mean"])):
        x = [f(r) for r in R]; out["remake5"][k] = {"min": r4(min(x)), "max": r4(max(x)), "mean": r4(np.mean(x))}
    print("main", round(time.time() - t0, 1), flush=True)

    out["lines"] = [{"line": L, **low_runs(c, L)} for L in (.01, .015, .018, .02, .025, .03, .04)]
    S = [{"setting": "もと", **out["main"]}]
    for name, draw, kw in CHANGES: S.append({"setting": name, **low_runs(smell(make_air(NO, **draw) if draw else air, P, **kw)[:, :, 0])})
    out["settings"] = S
    print("settings", round(time.time() - t0, 1), flush=True)

    # ---- ならす長さを変える：ならした濃さが線より低い区切りの中で、香った秒と、1秒でも香った区切り ----
    W = []
    for m in (1, 2, 5, 10, 20):
        x = c.reshape(RUNS, -1, m * 60); low = x.mean(2) < LINE; h = x > LINE; any_ = h.any(2)
        W.append({"minutes": m, "windows": int(low.size), "low_pct": r4(pct(low)), "time_in_low": r4(100 * h[low].mean()), "low_but_scent": r4(100 * any_[low].mean()),
                  "scent_time_missed": r4(100 * h[low].sum() / h.sum()), "time_in_high": r4(100 * h[~low].mean())})
    out["windows"] = W

    # ---- 距離ごと：ならした濃さが線と並ぶ所で、香る時間は何%か ----
    D = np.arange(10, 31); x = smell(air, downwind(D)); out["by_distance"] = [{"distance": int(d), "mean_smell": r4(x[:, :, i].mean()), "time": r4(pct(x[:, :, i] > LINE))} for i, d in enumerate(D)]
    # ---- 香った秒と香らない秒の濃さ ----
    h = c > LINE; out["smell_when"] = {"scent": r4(c[h].mean()), "no_scent": r4(c[~h].mean()), "no_scent_below_tenth_pct": r4(100 * (c[~h] < LINE / 10).mean())}

    # ---- 図1の通り ----
    t = h.mean(1); m = c.mean(1); low = np.flatnonzero(m < LINE); run = int(low[np.argmin(((t[low] - t[low].mean()) / t[low].std()) ** 2 + ((m[low] - m[low].mean()) / m[low].std()) ** 2)])
    out["picture"] = {"run": run + 1, "mean_smell": r4(m[run]), "time": r4(100 * t[run])}
    (RES / "a3971_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    g = lambda r, k, z: "" if r[k] is None else r[k][z]
    head = ["mean_smell_x100", "low_pct", "time_low_pct", "time_low_pm", "time_all_pct", "time_all_pm"]; body = lambda r: [r["mean_smell_x100"], r["low_pct"], g(r, "time_low", "mean"), g(r, "time_low", "pm"), g(r, "time_all", "mean"), g(r, "time_all", "pm")]
    wcsv(RES / "settings.csv", ["setting"] + head, [[r["setting"]] + body(r) for r in S]); wcsv(RES / "lines.csv", ["line"] + head, [[r["line"]] + body(r) for r in out["lines"]])
    wcsv(RES / "windows.csv", list(W[0]), [list(r.values()) for r in W]); wcsv(RES / "by_distance.csv", ["distance_m", "mean_smell", "time_pct"], [list(r.values()) for r in out["by_distance"]])
    wcsv(DATA / "runs.csv", ["run", "mean_smell_20m", "scent_seconds"], [[i + 1, f"{m[i]:.6f}", int(h[i].sum())] for i in range(RUNS)])
    wcsv(DATA / "run_in_figure.csv", ["second", "smell_20m"], [[i + 1, f"{y:.6f}"] for i, y in enumerate(c[run])])

    # ---- 図1：1つの通りの20分 ----
    fig, ax = plt.subplots(figsize=(9.5, 4.5)); x = np.arange(1, 1201) / 60; top = float(c[run].max()) * 1.32
    ax.fill_between(x, 0, top, where=h[run], step="mid", color=LIGHT, alpha=.55, lw=0, label="香る秒"); ax.plot(x, c[run], color=INK, lw=.9, label="1秒ごとの濃さ")
    ax.axhline(LINE, color=BROWN, ls=":", lw=1.8, label="香ると書く線（0.02）"); ax.axhline(m[run], color=BLUE, lw=1.8, label=f"20分ならした濃さ（{m[run]:.4f}）")
    ax.set_xlim(0, 20); ax.set_xticks(range(0, 21, 2)); ax.set_ylim(0, top); ax.set_xlabel("数え始めてからの分"); ax.set_ylabel("風下20mの濃さ"); ax.legend(frameon=True, framealpha=.92, edgecolor="none", loc="upper center", ncol=4, fontsize=9)
    ax.set_title(f"ならした濃さは線より低くても、20分の約{round_half_up(100 * t[run], 0):.0f}%は香っている"); save(fig, "a3971_one_run.png", SRC + "。線より低い通りのうち、ならした濃さと香る時間がどちらも平均に近い通りを選んだ")

    # ---- 図2：200通りの、ならした濃さと香る時間 ----
    fig, ax = plt.subplots(figsize=(7.8, 4.8)); L = m < LINE
    ax.plot(m[L], 100 * t[L], "o", color=BLUE, ms=5, alpha=.65, label=f"ならした濃さが線より低い（{L.sum()}通り）"); ax.plot(m[~L], 100 * t[~L], "o", mfc="white", mec=BLUE, ms=5, label=f"線より高い（{(~L).sum()}通り）")
    ax.axvline(LINE, color=BROWN, ls=":", lw=1.8); ax.text(LINE + .0001, 3, "香ると書く線", fontsize=9.5, color=BROWN); ax.set_ylim(0, 80); ax.set_xlabel("20分ならした濃さ（風下20m）"); ax.set_ylabel("その20分の香る時間（%）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("線より低い通りでも、香る時間は0%の近くにはない"); save(fig, "a3971_runs.png", SRC + "。点1つが20分1通り")

    # ---- 図3：線の置き方 ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); X = [r["line"] for r in out["lines"]]
    ax.plot(X, [r["low_pct"] for r in out["lines"]], "s--", color=GRAY, label="ならした濃さが線より低い通り"); z = [r for r in out["lines"] if r["time_low"]]
    ax.plot([r["line"] for r in z], [r["time_low"]["mean"] for r in z], "o-", color=BLUE, label="その通りの香る時間")
    for r in z: ax.text(r["line"], r["time_low"]["mean"] + (-8.5 if r["line"] < .025 else 3.5), f"{round_half_up(r['time_low']['mean'], 0):.0f}%", ha="center", fontsize=9.5, color=BLUE, bbox=dict(fc="white", ec="none", pad=.6))
    ax.axvline(LINE, color=BROWN, ls=":", lw=1.5); ax.set_ylim(-4, 106); ax.set_xlim(.007, .043); ax.set_xlabel("香ると書く線（濃さ）。茶の点線が、もとの0.02"); ax.set_ylabel("%"); ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1, .72))
    ax.set_title("線の置き方で、低い通りの割合も、その香る時間も大きく動く"); save(fig, "a3971_lines.png", SRC + "。風下20m、200通り。線0.01では、低い通りが1つもない")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
