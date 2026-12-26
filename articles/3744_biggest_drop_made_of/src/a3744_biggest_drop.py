"""3744 40分後のいちばん大きいしずくは、始めのしずくが何個分合わさったもので、一度も合わさっていないしずくは全体の何%残るのか？

共通の場の400枚で、しずくごとに「始めのしずく何個分か」を持たせて進め、40分後のいちばん大きいしずくと、1個分のままのしずくを数える。
場面だけの乱数は使わない（しずくの並びは共通の場の種3741から引く）。
"""
import csv, json
from matplotlib.patches import Circle
from common import *

NO = 3744
SRC = "出典：作成者が置いた架空のデータ（記事3744。架空の窓のしずく、乱数の種 3741）"
SEEDS = [FIELD_SEED * 100 + k for k in range(1, 6)]          # 場の作り直し5通り
SQUARE = dict(law="square", grow=SQUARE_GROW)                  # 大きいしずくほど半径の伸びが遅い育ち方


def still(watch, times, runs, seed=FIELD_SEED, drops=DROPS, **kw):
    """合わさるだけの窓を runs 枚進める。返り値は［窓, 時刻, 値］"""
    end = max(times)
    return np.array([grow_window(*first_drops(k, seed, drops), end, watch, times, **kw)[0] for k in range(runs)], float)


def picture(ax, x, y, r, color, title, fill=None, edge=INK):
    """窓の絵。円は半径どおり、縦横は1対1。fill は塗るしずく（None なら全部）"""
    fill = np.ones(len(r), bool) if fill is None else fill
    for a, b, c, f in zip(x, y, r, fill):
        ax.add_patch(Circle((a, b), c, fc=color if f else "white", ec=edge if f else color, lw=.3 if f else .7))
    ax.set_xlim(0, WIDTH); ax.set_ylim(0, HEIGHT); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(INK)
    ax.set_title(title, fontsize=10.5)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for q in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in q.values()])
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(q) for q in csv.reader(f)}) == 1


def checked():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_json(out):
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

T = (20, 40, 60, 80)
RULES = [("大きいしずくの組から合わせる", dict(first="largest")),
         ("合わさる場所を大きい方の場所にする", dict(place="larger")),
         ("大きいしずくほど半径の伸びが遅い", SQUARE),
         ("時間を0.5分刻みで進める", dict(step=.5)),
         ("時間を0.25分刻みで進める", dict(step=.25)),
         ("時間を0.125分刻みで進める", dict(step=.125))]


def made_of(t, x, y, r, joined):
    """数、いちばん大きいしずくの何個分か・半径、一度も合わさっていない数、いちばん多い何個分か、その2つが同じしずくか"""
    big = r.argmax()
    return len(r), joined[big], r[big], (joined == 1).sum(), joined.max(), joined[big] == joined.max(), r[joined == joined.max()].max()


def summary(a, times=T, drops=DROPS):
    out = {"windows": len(a)}
    for i, t in enumerate(times):
        n, big, rad, alone, most, same, most_r = a[:, i].T
        p = float(same.mean()); z = 1.96; w = len(a); mid = (p + z * z / 2 / w) / (1 + z * z / w)
        h = z * np.sqrt(p * (1 - p) / w + z * z / 4 / w / w) / (1 + z * z / w)
        out[str(t)] = {"joined_in_largest": mean_band(big), "joined_q10_q50_q90": [float(q_inv(big, q)) for q in (.1, .5, .9)],
                       "joined_min_max": [float(big.min()), float(big.max())], "largest_radius_mm": mean_band(rad), "count": mean_band(n),
                       "never_merged": mean_band(alone), "never_merged_pct_of_present": [100 * v for v in ratio_band(alone, n)],
                       "never_merged_pct_of_first": [100 * v / drops for v in mean_band(alone)],
                       "first_per_drop": ratio_band(np.full(w, float(drops)), n), "most_joined": mean_band(most),
                       "largest_is_most_joined_pct": [100 * p, 100 * float(mid - h), 100 * float(mid + h)],
                       "largest_share_of_first_pct": float(100 * big.mean() / drops)}
    return out


def main():
    out = {"field_check": checked()}
    a = still(made_of, T, RUNS)
    out["main"] = summary(a)
    d = a[a[:, 1, 5] == 0][:, 1]
    out["when_not_the_same_40min"] = {"windows": len(d), "largest_joined": float(d[:, 1].mean()), "largest_radius_mm": float(d[:, 2].mean()),
                                      "most_joined": float(d[:, 4].mean()), "most_joined_radius_mm": float(d[:, 6].mean())}
    out["remake"] = {str(s): summary(still(made_of, T, 200, s)) for s in SEEDS}
    out["remake_range_40min"] = {k: [min(v["40"][k][0] for v in out["remake"].values()), max(v["40"][k][0] for v in out["remake"].values())]
                                 for k in ("joined_in_largest", "never_merged_pct_of_present", "never_merged_pct_of_first", "largest_is_most_joined_pct")}
    out["rules"] = {m: summary(still(made_of, T, 100, **kw)) for m, kw in RULES}
    out["first_drops"] = {str(n): summary(still(made_of, (20, 40), 100, drops=n), (20, 40), n) for n in (400, 1600, 3200)}
    write_json(out)

    # ---- 書き出し ----
    write_csv(DATA / "largest_by_window.csv", [{"window": k + 1, "count_40min": int(q[0]), "joined_in_largest": int(q[1]), "largest_radius_mm": float(q[2]),
                                               "never_merged": int(q[3]), "most_joined": int(q[4])} for k, q in enumerate(a[:, 1])])
    rows = [("主な場（400枚）", out["main"])] + [(f"場の作り直し {s}", v) for s, v in out["remake"].items()] + list(out["rules"].items()) \
        + [(f"始め{int(n):,}個", v) for n, v in out["first_drops"].items()]
    write_csv(RES / "variants.csv", [{"variant": m, "minute": int(t), "joined_in_largest": q["joined_in_largest"][0], "never_merged_pct_of_present": q["never_merged_pct_of_present"][0],
                                      "never_merged_pct_of_first": q["never_merged_pct_of_first"][0], "largest_is_most_joined_pct": q["largest_is_most_joined_pct"][0]}
                                     for m, v in rows for t, q in v.items() if t != "windows"])

    # ---- 図1：40分後の窓 ----
    m = out["main"]["40"]; near = np.abs(a[:, 1, 1] - m["joined_in_largest"][0]) < 1
    k = int(np.flatnonzero(near)[0]); out["picture_window"] = k + 1; write_json(out)
    _, x, y, r, j = grow_window(*first_drops(k), 40, lambda *q: q, (40,))[0][0]
    big = int(r.argmax())
    fig, ax = plt.subplots(figsize=(6.4, 6.8))
    picture(ax, x, y, r, BLUE, f"40分後：{len(r)}個。いちばん大きいしずくは{int(j[big])}個分で、\n一度も合わさっていないのは{int((j == 1).sum())}個", fill=j > 1, edge="white")
    ax.add_patch(Circle((x[big], y[big]), r[big], fc="none", ec=INK, lw=2.2))
    fig.text(.5, .08, "黒い太枠：いちばん大きいしずく　　塗り：合わさったしずく　　白抜き：一度も合わさっていないしずく", ha="center", fontsize=9.5)
    save(fig, "a3744_window_40min.png", SRC + f"。何個分かが平均に近い（差が1個分未満の）最初の窓（{k + 1}枚目）", y=.05)

    # ---- 図2：窓ごとの散らばり ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2)); v = a[:, 1, 1].astype(int)
    ax.bar(*np.unique(v, return_counts=True), color=LIGHT, width=.85, label="窓1枚ずつ（400枚）")
    ax.axvline(v.mean(), color=BLUE, lw=2.4, label=f"平均 {round_half_up(v.mean(), 1)}個分")
    ax.set_xlabel("40分後のいちばん大きいしずくは、始めのしずく何個分か"); ax.set_ylabel("窓の枚数"); ax.set_xlim(v.min() - 1, v.max() + 1); ax.legend(frameon=False)
    ax.set_title("いちばん大きいしずくの中身は、窓ごとに大きく違う")
    save(fig, "a3744_joined_hist.png", SRC)

    # ---- 図3：時刻と割る数 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2)); p = np.arange(len(T)); o = out["main"]
    b = [o[str(t)]["joined_in_largest"][0] for t in T]
    axes[0].bar(p, b, color=BLUE, width=.55); axes[0].set_ylim(0, max(b) * 1.15); axes[0].set_ylabel("始めのしずく何個分か"); axes[0].set_title("いちばん大きいしずく")
    for q, w in zip(p, b):
        axes[0].text(q, w + max(b) * .015, f"{round_half_up(w, 1)}", ha="center", fontsize=10)
    for s, key, fc, name in ((-.2, "never_merged_pct_of_present", BLUE, "その時に窓にあるしずくの数で割る"), (.2, "never_merged_pct_of_first", "white", "始めの800個で割る")):
        b = [o[str(t)][key][0] for t in T]
        axes[1].bar(p + s, b, color=fc, ec=BLUE, width=.38, label=name)
        for q, w in zip(p + s, b):
            axes[1].text(q, w + 1, f"{round_half_up(w, 1)}%", ha="center", fontsize=9)
    axes[1].set_ylim(0, 80); axes[1].set_ylabel("割合（%）"); axes[1].set_title("一度も合わさっていないしずく"); axes[1].legend(frameon=False, fontsize=9.5)
    for ax in axes:
        ax.set_xticks(p); ax.set_xticklabels([f"{t}分後" for t in T])
    fig.tight_layout()
    save(fig, "a3744_by_minute.png", SRC + "。400枚の平均", y=.0)


if __name__ == "__main__":
    main()
