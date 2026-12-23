"""3392 場面の数を20から40に倍にすると、待つ回の合計は2倍になるのか、でたらめな順と入れかえで決めた順とでそれぞれ何倍なのか？（撮影の順番）

共通の場（場の種3381）の20場面の表1,000通りと、同じ決め方で新しく作った40場面の表500通りを比べる。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import *

SRC = "出典：作成者が置いた架空の出番の表（乱数の種 3381）"
REMAKES = (338101, 338102, 338103, 338104, 338105)


def g(*s): return np.random.default_rng(list(s))


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def band(v): return list(mean_band(v))


def span(v): return [float(min(v)), float(max(v))]


def t(v, nd=4): return f"{round_half_up(v, nd):.{nd}f}".rstrip("0").rstrip(".")


def whisk(ax, x, b): ax.vlines(x, b[1], b[2], color=INK, lw=1.3, zorder=5)


WHISK = Line2D([], [], color=INK, lw=1.3, label="95%の幅")

TRIES40 = 12000                          # 40場面の入れかえの回数（20場面は3,000回）


def times(a, b):
    """別々の表の値 a・b の平均の比 b÷a と幅（散らばりを別々に見る）"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = b.mean() / a.mean(); se = lambda v: v.std(ddof=1) / v.mean() / len(v) ** .5
    h = 1.96 * r * np.hypot(se(a), se(b)); return [float(r), float(r - h), float(r + h)]


def formula(X, people=PEOPLE): return random_wait(counts(X, people), len(X)).sum(0)


def main():
    out = checked(); M = make_field(); w = base_orders(M)[1]; f = formula(M)
    X = make_field(tables=500, scenes=40); h = formula(X); u = swap_search(X, g(3392, FIELD_SEED, 1), tries=TRIES40)[1]; cut = lambda a, b: list(boot_band(lambda x, y: 100 * (1 - y / x), a, b))
    rt, rs = times(f, h), times(w, u); q = 1.96 * np.hypot((rt[2] - rt[0]) / 1.96, (rs[2] - rs[0]) / 1.96)
    out["main"] = {"random_formula": {"20": band(f), "40": band(h), "times": rt}, "swap": {"20": band(w), "40": band(u), "times": rs}, "times_gap_swap_minus_random": [rs[0] - rt[0], rs[0] - rt[0] - float(q), rs[0] - rt[0] + float(q)],
                   "cut_pct": {"20": cut(f, w), "40": cut(h, u)}, "appearances": {"20": float(counts(M).sum(0).mean()), "40": float(counts(X).sum(0).mean())}, "per_scene_swap": {"20": float(w.mean() / 20), "40": float(u.mean() / 40)}}
    kk = [(5, 10), (7, 14), (10, 20), (14, 28)]; out["one_person_formula"] = [{"turns20": a, "turns40": b, "wait20": float(random_wait(a, 20)), "wait40": float(random_wait(b, 40)), "times": float(random_wait(b, 40) / random_wait(a, 20))} for a, b in kk]
    out["by_scenes"] = [{"scenes": 20, "tables": 1000, "random_formula": band(f), "swap": band(w)}, {"scenes": 40, "tables": 500, "random_formula": band(h), "swap": band(u)}]; small = {}
    for n in (10, 30):
        Y = make_field(tables=300, scenes=n); a, b = formula(Y), swap_search(Y, g(3392, 3), tries=6000)[1]; small[n] = (a, b); out["by_scenes"].append({"scenes": n, "tables": 300, "random_formula": band(a), "swap": band(b)})
    out["by_scenes"].sort(key=lambda r: r["scenes"]); out["from_10_to_20"] = {"random_formula": times(small[10][0], f), "swap": times(small[10][1], w)}
    out["settings"] = []
    for nm, kw in (("引きつぎ0", dict(carry=0)), ("引きつぎ60%", dict(carry=.6)), ("出番の割合20%", dict(rate=.2)), ("出番の割合70%", dict(rate=.7)), ("4人", dict(people=4)), ("12人", dict(people=12))):
        A, B = make_field(tables=300, **kw), make_field(tables=300, scenes=40, **kw); p = kw.get("people", PEOPLE); a, b = swap_search(A, g(3392, 4))[1], swap_search(B, g(3392, 5), tries=TRIES40, starts=10)[1]
        out["settings"].append({"setting": nm, "tables": 300, "random_formula": times(formula(A, p), formula(B, p)), "swap": times(a, b), "swap20": band(a), "swap40": band(b)})
    out["more_tries_40_scenes_200_tables"] = {str(n): float(swap_search(X[:, :200], g(3392, 2), tries=n)[1].mean()) for n in (3000, 12000, 24000)}
    re = []
    for sd in REMAKES:
        A, B = make_field(sd), make_field(sd, 500, scenes=40); a, b = base_orders(A, sd)[1], swap_search(B, g(3392, sd, 1), tries=TRIES40)[1]; re.append({"seed": sd, "random_formula": times(formula(A), formula(B))[0], "swap": times(a, b)[0], "swap20": float(a.mean()), "swap40": float(b.mean())})
    out["remake"] = {"rows": re, "range": {z: span([x[z] for x in re]) for z in ("random_formula", "swap", "swap20", "swap40")}}
    dump(out, "a3392_main.json")
    write(RES / "settings.csv", [{"setting": x["setting"], "tables": x["tables"], "random_times": x["random_formula"][0], "swap_times": x["swap"][0], "swap_low": x["swap"][1], "swap_high": x["swap"][2]} for x in out["settings"]])
    write(DATA / "waits_by_scenes.csv", [{"scenes": x["scenes"], "tables": x["tables"], "random_formula": x["random_formula"][0], "swap": x["swap"][0]} for x in out["by_scenes"]])
    write(DATA / "waits_20_scenes.csv", [{"table": i + 1, "random_formula": float(f[i]), "swap": int(w[i])} for i in range(len(w))]); write(DATA / "waits_40_scenes.csv", [{"table": i + 1, "random_formula": float(h[i]), "swap": int(u[i])} for i in range(len(u))])

    # 図1：20場面と40場面
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, key, col, ti in ((axes[0], "random_formula", ORANGE, "でたらめな順（式）"), (axes[1], "swap", BLUE, "入れかえで決めた順")):
        d = out["main"][key]
        for i, n in enumerate(("20", "40")): ax.bar(i, d[n][0], color=col, width=.55); whisk(ax, i, d[n]); ax.text(i, d[n][2] + d["40"][0] * .02, t(d[n][0]) + "回", ha="center")
        y = 2 * d["20"][0]; ax.hlines(y, .6, 1.4, color=INK, ls=":", lw=1.6); ax.text(.56, y, f"2倍なら\n{t(y)}回", ha="right", va="center", fontsize=9.5)
        ax.set_xlim(-.5, 1.5); ax.set_ylim(0, d["40"][0] * 1.2); ax.set_xticks((0, 1)); ax.set_xticklabels(("20場面", "40場面")); ax.set_title(f"{ti}：{t(d['times'][0])}倍")
    axes[0].set_ylabel("待つ回の合計（8人の合計、回。左右で目もりが違う）"); axes[0].legend(handles=[WHISK], frameon=False, loc="upper left"); fig.tight_layout(); save(fig, "a3392_twenty_and_forty.png", SRC)

    # 図2：場面の数
    fig, ax = plt.subplots(figsize=(8.4, 4.8)); x = [r["scenes"] for r in out["by_scenes"]]
    for key, col, st, nm, dy in (("random_formula", ORANGE, "^", "でたらめな順（式）", 7), ("swap", BLUE, "o", "入れかえで決めた順", 7)):
        v = [r[key][0] for r in out["by_scenes"]]; ax.plot(x, v, "-" + st if key == "swap" else ":" + st, color=col, label=nm, ms=7); ax.plot((0, 40), (0, 2 * v[1]), color=INK, ls=(0, (1, 3)), lw=1.1)
        for a, b in zip(x, v):
            if a == 10: ax.text(*((10.7, b - 5) if key != "swap" else (9.2, b - 3.5)), t(b, 1), ha="left" if key != "swap" else "right", fontsize=9.5)
            else: ax.text(a - .5, b + dy, t(b, 1), ha="right", fontsize=9.5)
    ax.plot([], [], color=INK, ls=(0, (1, 3)), lw=1.1, label="20場面の値から場面の数に比例させた線"); ax.set_xticks((0, 10, 20, 30, 40)); ax.set_xlim(0, 42); ax.set_ylim(0, 200); ax.set_xlabel("場面の数"); ax.set_ylabel("待つ回の合計（回）"); ax.set_title("待つ回は、場面の数より速く増える"); ax.legend(frameon=False, loc="upper left"); save(fig, "a3392_by_scenes.png", SRC)

    # 図3：置き方を変える
    fig, ax = plt.subplots(figsize=(9, 5)); al = [{"setting": "主な場", "random_formula": rt, "swap": rs}] + out["settings"]
    for y, r in enumerate(al):
        for key, col, mk, dy in (("random_formula", ORANGE, "^", -.17), ("swap", BLUE, "o", .17)): ax.plot(r[key][0], y + dy, mk, color=col, ms=8, zorder=4); ax.hlines(y + dy, r[key][1], r[key][2], color=INK, lw=1.3, zorder=5); ax.text(r[key][2] + .06, y + dy, t(r[key][0]), va="center", fontsize=9)
    ax.axvline(2, color=INK, ls=":", lw=1.5); top = max(r["swap"][2] for r in al); ax.set_xlim(0, top + 2.4); ax.set_yticks(range(len(al))); ax.set_yticklabels([r["setting"] for r in al]); ax.invert_yaxis(); ax.set_xlabel("20場面から40場面にしたときの、待つ回の合計の倍"); ax.set_title("置き方を変えたときの倍（点線が2倍）")
    ax.legend(handles=[Line2D([], [], color=ORANGE, marker="^", lw=0, ms=8, label="でたらめな順（式）"), Line2D([], [], color=BLUE, marker="o", lw=0, ms=8, label="入れかえで決めた順"), WHISK], frameon=False, loc="center right", fontsize=9.5); save(fig, "a3392_settings.png", SRC)


if __name__ == "__main__":
    main()
