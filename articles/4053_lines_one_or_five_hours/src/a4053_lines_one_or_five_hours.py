"""4053 潮が止まった浜に残る線は、1時間たったときと5時間たったときとで、平均何本ずつなのか？（波の跡の線）

共通の場（場の種4053）の波を5時間（2,250波）まで続け、1〜5時間後に残る線の数を4,000回数える。
ばらばらに来る波は式（1＋1/2＋…＋1/波の数）と並べ、かたまって来る波は数えた値だけで見る。
"""
import csv, json, time
from common import *

NO = 4053
SRC = "出典：作成者が置いた架空の砂の浜（記事4053。乱数の種 4053）"
HOURS = (1, 2, 3, 4, 5)


SHAPE_LABEL = [("long", "右に長い形"), ("sym", "左右対称の形"), ("longer", "とくに右に長い形")]


def gen(seed=None, sub=1):
    """乱数。主な値は [記事番号, 1]、作り直しは [記事番号×100＋1〜5, 1]"""
    return np.random.default_rng([NO if seed is None else NO * 100 + seed, sub])


def split(runs, size=1000):
    return [size] * (runs // size) + ([runs % size] if runs % size else [])


def tidy(v, nd=4):
    """書き出す前に、小数4桁に四捨五入する"""
    if isinstance(v, dict):
        return {k: tidy(x, nd) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [tidy(x, nd) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else round_half_up(v, nd)
    return v


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for r in rows:
            w.writerow(tidy(list(r)))


def one_by_one(z):
    """照らし合わせ用の別の作り：波を1つずつ来させ、届いた線を一覧から消す。残った波の番号（0から）と、波ごとの線の数"""
    left, count = [], []
    for i, h in enumerate(z):
        while left and z[left[-1]] <= h:
            left.pop()
        left.append(i); count.append(len(left))
    return left, count


def cross_check(falls, runs=300):
    """別の作りと、残る波の番号が食い違った回の数（形3つ×潮）"""
    e = base_waves(gen(None, 9), runs, 900); bad = 0
    for s in SHAPES:
        for v in falls:
            z = reached(e, v, s); K = remains(z)
            bad += sum(one_by_one(z[i].tolist())[0] != np.flatnonzero(K[i]).tolist() for i in range(runs))
    return {"cases": len(SHAPES) * len(falls) * runs, "mismatch": bad}


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(tidy(out), f, ensure_ascii=False, indent=1)


def run(fn, waves, runs=RUNS, seed=None, sub=1, keep=0.0, **kw):
    """回ごとの値の表。決まりを変えても、同じ種の始めから引き直す"""
    r = gen(seed, sub)
    return np.concatenate([fn(base_waves(r, m, waves, keep), **kw) for m in split(runs)])


def summary(a):
    ok = [a[~np.isnan(a[:, j]), j] for j in range(a.shape[1])]
    return {"mean": [x.mean() for x in ok], "half_width": [half_width(x) for x in ok]}


def remake(fn, waves, **kw):
    s = np.array([summary(run(fn, waves, seed=q, **kw))["mean"] for q in range(1, 6)])
    return {"low": s.min(0), "high": s.max(0)}


def lines(e, per_hour=450, **k):
    """1〜5時間後に残る線の数"""
    return np.stack([remains(reached(e[:, :h * per_hour], per_hour=per_hour, **k)).sum(1) for h in HOURS], 1).astype(float)


def spread(a):
    q = lambda x: [float(v) for v in np.quantile(x, [.1, .5, .9], method="inverted_cdf")]
    one, five = a[:, 0], a[:, 4]
    return {"q10_q50_q90_1h": q(one), "q10_q50_q90_5h": q(five),
            "pct_5h_fewer": 100 * (five < one).mean(), "pct_5h_same": 100 * (five == one).mean(),
            "pct_5h_more": 100 * (five > one).mean(), "pct_5h_same_or_fewer": 100 * (five <= one).mean(),
            "pct_5h_five_times_or_more": 100 * (five >= 5 * one).mean()}


def main():
    t0 = time.time()
    out = {"field_check": check_field(), "hours": HOURS}
    n = [450 * h for h in HOURS]
    out["formula"] = [line_count_by_formula(v) for v in n]
    out["formula_ratio_5h_over_1h"] = out["formula"][4] / out["formula"][0]
    out["formula_gain_1h_to_5h"] = out["formula"][4] - out["formula"][0]
    a = run(lines, 2250)
    out["still"] = {**summary(a), "remake": remake(lines, 2250), **spread(a)}
    out["still"]["ratio_5h_over_1h"] = a[:, 4].mean() / a[:, 0].mean()
    out["shape_different_runs"] = {s: int((run(lines, 2250, shape=s) != a).any(1).sum()) for s in ("sym", "longer")}
    v = {}
    for name, w, kw in [("前の波に似る強さ0.7", 2250, dict(keep=.7)), ("前の波に似る強さ0.9", 2250, dict(keep=.9)),
                        ("16秒に1つの波", 1125, dict(per_hour=225)), ("4秒に1つの波", 4500, dict(per_hour=900))]:
        b = run(lines, w, **kw)
        v[name] = {**summary(b), **spread(b), "ratio_5h_over_1h": b[:, 4].mean() / b[:, 0].mean()}
        if "keep" in kw:
            v[name]["remake"] = remake(lines, w, **kw)
            v[name]["other_seed_20000"] = summary(run(lines, w, 20000, sub=2, **kw))
        else:
            v[name]["formula"] = [line_count_by_formula(kw["per_hour"] * h) for h in HOURS]
        if kw.get("keep") == .9:
            c = b
    # かたまって来る波でも、3つの形で線の数が同じかを確かめる
    out["clump_shape_mean"] = {s: summary(run(lines, 2250, keep=.9, shape=s))["mean"] for s in SHAPES}
    out["variants"] = v
    out["cross_check"] = cross_check((0.0,))

    # 1回の浜：1時間後7本・5時間後8本（平均を丸めた数）になった最初の回
    e = base_waves(gen(), 1000, 2250); z = reached(e)
    pick = int(np.flatnonzero((a[:1000, 0] == 7) & (a[:1000, 4] == 8))[0])
    tracks = [one_by_one(z[i].tolist())[1] for i in range(300)]
    count = np.array(tracks[pick] if pick < 300 else one_by_one(z[pick].tolist())[1]); step = np.diff(count)
    out["one_run"] = {"run": pick + 1, "lines_1h": count[449], "lines_5h": count[-1], "max_lines": count.max(), "min_lines_after_1h": count[449:].min(),
                      "max_wave": int(count.argmax()) + 1, "biggest_drop": -step.min(), "biggest_drop_wave": int(step.argmin()) + 2,
                      "biggest_drop_from": count[step.argmin()], "biggest_drop_to": count[step.argmin() + 1]}
    T = np.array(tracks, float)
    out["tracks_300"] = {"lowest_after_1h_mean": T[:, 449:].min(1).mean(), "highest_after_1h_mean": T[:, 449:].max(1).mean()}
    dump(out)

    rows = [["ばらばら 式"] + out["formula"], ["ばらばら 数えた値"] + out["still"]["mean"], ["ばらばら ±"] + out["still"]["half_width"],
            ["ばらばら 作り直し 小"] + list(out["still"]["remake"]["low"]), ["ばらばら 作り直し 大"] + list(out["still"]["remake"]["high"])]
    for k, x in v.items():
        rows += [[k] + x["mean"], [k + " ±"] + x["half_width"]]
        rows += [[k + " 式"] + x["formula"]] if "formula" in x else [[k + " 作り直し 小"] + list(x["remake"]["low"]), [k + " 作り直し 大"] + list(x["remake"]["high"])]
    wcsv(RES / "lines_by_hour.csv", ["置き方"] + [f"{h}時間後の線の数" for h in HOURS], rows)
    wcsv(DATA / "lines_per_run.csv", ["回"] + [f"ばらばら_{h}時間後" for h in HOURS] + [f"かたまり0.9_{h}時間後" for h in HOURS],
         [[i + 1] + [int(x) for x in a[i]] + [int(x) for x in c[i]] for i in range(len(a))])
    K1 = np.zeros(2250, bool); K1[:450] = remains(z[pick:pick + 1, :450])[0]; K5 = remains(z[pick:pick + 1])[0]
    wcsv(DATA / "one_run.csv", ["波の番号", "時刻_時間", "波の先_cm", "その波のあとの線の数", "1時間後に残る", "5時間後に残る"],
         [[i + 1, (i + 1) / 450, z[pick, i], count[i], int(K1[i]), int(K5[i])] for i in range(2250)])

    t = np.arange(1, 2251) / 450
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(t, z[pick], ".", color=LIGHT, ms=2.5, label="波の先")
    for i in np.flatnonzero(K5):
        ax.plot([t[i], 5.12], [z[pick, i]] * 2, color=BLUE, lw=1.6, label="5時間後に残っている線" if i == np.flatnonzero(K5)[0] else None)
    ax.set_xlim(0, 5.15); ax.set_ylim(0, None); ax.set_xlabel("見始めてからの時刻（時間）"); ax.set_ylabel("高さ（cm、見始めの水面が0）")
    ax.set_title(f"5時間に2,250の波が来て、残った線は{int(K5.sum())}本（止まった潮）")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2)
    save(fig, "a4053_one_run_map.png", SRC + f"。1時間後が7本・5時間後が8本になった最初の回（{pick + 1:,}回目）", y=-0.08)

    fig, ax = plt.subplots(figsize=(8, 4.6)); x = np.array(HOURS)
    g = v["前の波に似る強さ0.9"]
    ax.errorbar(x, out["still"]["mean"], out["still"]["half_width"], fmt="o-", color=BLUE, capsize=3, label="ばらばらに来る波（数えた値）")
    ax.errorbar(x, g["mean"], g["half_width"], fmt="s-", color=GREEN, capsize=3, label="かたまって来る波（似る強さ0.9）")
    ax.plot(x, out["formula"], ":", color=INK, lw=1.8, label="式：1＋1/2＋…＋1/波の数")
    for i in (0, 4):
        ax.text(x[i], out["still"]["mean"][i] - .55, f"{round_half_up(out['formula'][i], 1)}本", ha="center", va="top", color=BLUE, fontsize=10)
        ax.text(x[i], g["mean"][i] + .4, f"{round_half_up(g['mean'][i], 1)}本", ha="center", color=GREEN, fontsize=10)
    ax.set_xticks(x); ax.set_xlim(.7, 5.3); ax.set_ylim(0, 16); ax.set_xlabel("見始めてからの時間"); ax.set_ylabel("残っている線の数の平均（本）")
    ax.set_title("5倍待っても、線の数は5倍にならない（4,000回の平均）"); ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "a4053_mean_by_hour.png", SRC + "。縦の線は±1.96×標準誤差")

    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.step(t, count, where="post", color=BLUE, lw=.9); ax.plot(np.arange(1, 6), out["formula"], "o", color=INK, ms=5, label="平均（式）")
    ax.set_xlim(0, 5.1); ax.set_ylim(0, None); ax.set_xlabel("見始めてからの時刻（時間）"); ax.set_ylabel("残っている線の数（本）")
    ax.set_title("1回の浜では、線の数は増えたり減ったりする"); ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "a4053_count_over_time.png", SRC + f"。線の図と同じ、{pick + 1:,}回目の浜")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
