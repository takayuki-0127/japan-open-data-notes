"""3734 大きな欠けで1割減らしてから小さな欠けに替えて、当たる回数を36%減らすと、2割軽くなったときの円に足りない分は、始めから小さな欠けだけのときの何倍になるのか？（石の角の取れ方）

でたらめな形の石の断面10,000個に、0.8%の欠けを12回、0.2%の欠けを52回当て、0.2%を100回当てた石と比べる。順を逆にした場、替える所を変えた場も数える。乱数の種は、形と当たる向きが 3729。
"""
import csv, json, math, time
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import *

NO = 3734
SRC = "出典：作成者が置いた架空のデータ（記事3734。架空の石の断面、乱数の種 3729）"
N = BASKETS * STONES
REMAKE = [1, 2, 3, 4, 5]                                       # 作り直し5通り（場の種 372901〜372905）
RULES = [("①欠け0.1%", dict(scale=.5)), ("②欠け0.4%", dict(scale=2)), ("③面が5つ", dict(faces=5)), ("④面が9つ", dict(faces=9)),
         ("⑤2割の回は面ごと欠ける", dict(flat=.2)), ("⑥そのときの広さの0.2%", dict(rest=True))]
FINER = [("0.2%（主な場）", {}), ("0.1%", dict(scale=.5)), ("0.05%", dict(scale=.25))]   # 欠けを細かくした場


def check_field():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED, "共通の場の確かめの値が合わない"
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def clean(x):
    """json に書ける形にする（小数は小数10桁で切りそろえる）"""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return round(float(x), 10)
    return x


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(clean(out), f, ensure_ascii=False, indent=1)


def wcsv(path, head, rows):
    """小数4桁で書き、読み直して全部の行の列の数が同じことを確かめる"""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for r in rows:
            w.writerow([round_half_up(v, 4) if isinstance(v, (float, np.floating)) else v for v in r])
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)} and len(set(head)) == len(head)


def fix(v, nd=1):
    """図の中の数字。小数の桁をそろえる"""
    return f"{round_half_up(v, nd):.{nd}f}"


def seed_of(k):
    """場の種。k＝0 は主な場、1〜5 は作り直し"""
    return FIELD_SEED * 100 + k if k else FIELD_SEED


def own_seed(k):
    """この場面だけで使う乱数の種"""
    return NO * 100 + k if k else NO


def world(k=0, faces=FACES, **_):
    return random_stones(N, seed=seed_of(k), faces=faces)


def lack(p):
    """円に足りない分（100−丸さ）の、かごごとの平均"""
    return basket_mean(100 - roundness(*p))


def span(vs):
    return [min(vs), max(vs)]


# ---- 照らし合わせ用の素朴な作り：1個ずつ、線の深さを二分法で探して切る ----
def _clip(p, c, s, t):
    o = []
    for i in range(len(p)):
        a, b = p[i], p[(i + 1) % len(p)]; ha = a[0] * c + a[1] * s - t; hb = b[0] * c + b[1] * s - t
        if ha <= 0:
            o.append(a)
        if ha < 0 < hb or hb < 0 < ha:
            q = ha / (ha - hb); o.append((a[0] + q * (b[0] - a[0]), a[1] + q * (b[1] - a[1])))
    return o


def _area(p):
    return sum(p[i][0] * p[(i + 1) % len(p)][1] - p[i][1] * p[(i + 1) % len(p)][0] for i in range(len(p))) / 2


def _around(p):
    return sum(math.dist(p[i], p[(i + 1) % len(p)]) for i in range(len(p)))


def _round(p):
    return 400 * math.pi * _area(p) / _around(p) ** 2


def _cut(p, angle, cut):
    c, s = math.cos(angle), math.sin(angle); a0 = _area(p); hs = [x * c + y * s for x, y in p]; lo, hi = min(hs), max(hs)
    for _ in range(60):
        m = (lo + hi) / 2
        if a0 - _area(_clip(p, c, s, m)) > cut:
            lo = m
        else:
            hi = m
    return _clip(p, c, s, (lo + hi) / 2)


BIG, SMALL = .008, .002                                         # 大きな欠けと小さな欠け（始めの広さに対する割合）
PLANS = {                                                       # 名前：（欠け, 回数）を当てる順に並べる。どれも合計はちょうど2割
    "small": [(SMALL, 100)], "half": [(BIG, 12), (SMALL, 52)], "reverse": [(SMALL, 52), (BIG, 12)], "all_big": [(BIG, 25)]}
SWITCH = {4.8: (6, 76), 9.6: (12, 52), 15.2: (19, 24), 17.6: (22, 12)}   # 大きな欠けで減らす分（%）：（大きな欠けの回数, 小さな欠けの回数）
SIZES = {.4: (25, 50), .8: (12, 52), 1.6: (6, 52), 2.0: (5, 50), 4.0: (2, 60)}   # 大きな欠けの大きさ（%）：（その回数, 小さな欠けの回数）


def go(plan, k=0, scale=1, s=None, flat=0.0, rest=False, faces=FACES, each=None):
    chips = [c * scale for c, h in plan for _ in range(round(h / scale))]
    end, _ = tumble(s or world(k, faces), chips, seed=seed_of(k), flat=flat, rest=rest, each=each)
    return end, len(chips)


def compare(plans, k=0, **kw):
    """並べた当て方ごとの、円に足りない分と、小さな欠けだけのときの何倍か"""
    s = world(k, kw.get("faces", FACES)); v, o = {}, {}
    for n, p in plans.items():
        e, h = go(p, k, s=s, **kw); v[n] = lack(e); o[n] = {"hits": h, "loss_pct": float(100 - 100 * area(*e).mean()), "lack": mean_band(v[n]), "ratio": ratio_band(v[n], v["small"]), "diff": mean_band(v[n] - v["small"]),
                                                          "worse_stones_pct": None}
    return o, v


def naive_check(n=8):
    s = random_stones(); e, _ = go(PLANS["half"], s=s); fast = roundness(*e)[:n]; rng = np.random.default_rng([FIELD_SEED, 1]); chips = [c for c, h in PLANS["half"] for _ in range(h)]
    ang = [rng.random(N)[:n] * 2 * np.pi for _ in chips]; gap = 0
    for i in range(n):
        p = [tuple(q) for q in s[0][i]]
        for a, c in zip(ang, chips):
            p = _cut(p, a[i], c)
        gap = max(gap, abs(_round(p) - fast[i]))
    return {"stones": n, "max_gap_round": gap, "all_below_1e-6": gap < 1e-6}


def main():
    out = {"field_check": check_field(), "naive_check": naive_check()}; assert out["naive_check"]["all_below_1e-6"], out
    s = world(); curves = {n: [(0.0, float(100 - roundness(*s).mean()))] for n in PLANS}; ends = {}; out["main"] = {}; v = {}
    for n, p in PLANS.items():
        e, h = go(p, s=s, each=lambda t, a, b, n=n: curves[n].append((float(100 - 100 * area(a, b).mean()), float(100 - roundness(a, b).mean())))); ends[n] = roundness(*e); v[n] = lack(e)
        out["main"][n] = {"hits": h, "loss_pct": float(100 - 100 * area(*e).mean()), "lack": mean_band(v[n]), "round": float(ends[n].mean())}
    for n in PLANS:
        out["main"][n] |= {"ratio": ratio_band(v[n], v["small"]), "diff": mean_band(v[n] - v["small"]), "less_round_stones_pct": float((ends[n] < ends["small"]).mean() * 100)}
    out["main"]["reverse_vs_half"] = ratio_band(v["reverse"], v["half"])
    out["at_switch"] = {"loss_pct": curves["half"][12][0], "half": curves["half"][12][1], "small_near": [list(curves["small"][48])]}          # 替えるとき（9.6%減）の足りない分
    out["at_switch"]["ratio"] = out["at_switch"]["half"] / curves["small"][48][1]
    # 替える所を変える（両方の順）
    sw = {}
    for q, (b, m) in SWITCH.items():
        o, _ = compare({"small": PLANS["small"], "big_first": [(BIG, b), (SMALL, m)], "small_first": [(SMALL, m), (BIG, b)]}); sw[q] = {i: o[i] for i in ("big_first", "small_first")}
    out["switch"] = sw
    o, _ = compare({"small": PLANS["small"]} | {str(c): [(c / 100, b), (SMALL, m)] for c, (b, m) in SIZES.items()}); out["sizes"] = {c: o[str(c)] | {"big_part_pct": c * SIZES[c][0]} for c in SIZES}
    three = {i: PLANS[i] for i in ("small", "half", "reverse")}
    out["finer"] = {n: compare(three, **kw)[0] for n, kw in FINER}; out["rules"] = {n: compare(three, **kw)[0] for n, kw in RULES}; out["remake"] = [compare(three, k)[0] for k in REMAKE]
    R = out["remake"]; out["remake_range"] = {"small_lack": span([r["small"]["lack"][0] for r in R]), "half_lack": span([r["half"]["lack"][0] for r in R]), "half_ratio": span([r["half"]["ratio"][0] for r in R]), "half_diff": span([r["half"]["diff"][0] for r in R]), "reverse_ratio": span([r["reverse"]["ratio"][0] for r in R])}
    for g in [*out["finer"].values(), *out["rules"].values(), *R, *sw.values(), out["sizes"]]:
        for i in g.values():
            i.pop("worse_stones_pct", None)
    dump(f"a{NO}_main.json", out)

    wcsv(RES / "plans.csv", ["plan", "hits", "loss_pct", "lack_pt", "lack_low", "lack_high", "ratio", "ratio_low", "ratio_high", "less_round_stones_pct"],
         [[n, out["main"][i]["hits"], out["main"][i]["loss_pct"], *out["main"][i]["lack"], *out["main"][i]["ratio"], out["main"][i]["less_round_stones_pct"]] for i, n in (("small", "小さな欠けだけ"), ("half", "大きな欠けが先"), ("reverse", "小さな欠けが先"), ("all_big", "大きな欠けだけ"))])
    wcsv(RES / "switch.csv", ["big_part_pct", "hits", "big_first_lack", "big_first_ratio", "big_first_ratio_low", "big_first_ratio_high", "small_first_lack", "small_first_ratio", "small_first_ratio_low", "small_first_ratio_high"],
         [[q, g["big_first"]["hits"], g["big_first"]["lack"][0], *g["big_first"]["ratio"], g["small_first"]["lack"][0], *g["small_first"]["ratio"]] for q, g in sw.items()])
    wcsv(RES / "sizes.csv", ["big_chip_pct", "big_part_pct", "hits", "lack_pt", "ratio", "ratio_low", "ratio_high"], [[c, g["big_part_pct"], g["hits"], g["lack"][0], *g["ratio"]] for c, g in out["sizes"].items()])
    wcsv(RES / "checks.csv", ["kind", "case", "hits_big_first", "small_lack", "big_first_lack", "big_first_ratio", "big_first_ratio_low", "big_first_ratio_high", "small_first_ratio"],
         [[k, n, g["half"]["hits"], g["small"]["lack"][0], g["half"]["lack"][0], *g["half"]["ratio"], g["reverse"]["ratio"][0]] for k, w in (("欠けの大きさ", out["finer"].items()), ("決まり", out["rules"].items()), ("作り直し", [(str(seed_of(j)), r) for j, r in zip(REMAKE, R)])) for n, g in w])
    wcsv(DATA / "path.csv", ["plan", "hit", "loss_pct", "lack_pt"], [[{"small": "小さな欠けだけ", "half": "大きな欠けが先", "reverse": "小さな欠けが先", "all_big": "大きな欠けだけ"}[n], t, *p] for n, c in curves.items() for t, p in enumerate(c)])

    M = out["main"]; fig, ax = plt.subplots(figsize=(7.4, 4.3)); order = ("small", "half", "reverse", "all_big")
    for x, n in enumerate(order):
        c = M[n]["lack"]; ax.bar(x, c[0], .6, color=BLUE if n == "small" else "white" if n == "reverse" else ORANGE, ec=BLUE if n == "small" else ORANGE, hatch="//" if n == "reverse" else None, lw=1.5)
        ax.errorbar(x, c[0], [[c[0] - c[1]], [c[2] - c[0]]], color=INK, capsize=4, lw=1.1); ax.text(x, c[2] + .12, f"{fix(c[0], 2)}ポイント\n（{fix(M[n]['ratio'][0], 2)}倍）", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(range(4)); ax.set_xticklabels(["小さな欠けだけ\n100回", "大きな欠けが先\n64回", "小さな欠けが先\n64回", "大きな欠けだけ\n25回"]); ax.set_ylim(0, 8.2); ax.set_ylabel("2割軽くなったときの\n円に足りない分（ポイント）")
    ax.set_title("同じ64回でも、大きな欠けを先にするか後にするかで変わる", loc="left", fontsize=12.5)
    ax.legend(handles=[Patch(color=BLUE, label="0.2%だけ"), Patch(color=ORANGE, label="0.8%が先・0.8%だけ"), Patch(fc="white", ec=ORANGE, hatch="//", label="0.8%が後"), Line2D([], [], color=INK, label="平均の幅")], loc="upper left", frameon=False, fontsize=9)
    save(fig, f"a{NO}_answer.png", SRC)

    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    for n, c, ls, t in (("small", BLUE, "-", "小さな欠け（0.2%）だけ"), ("half", ORANGE, "-", "大きな欠け（0.8%）が先、9.6%で替える"), ("reverse", ORANGE, "--", "小さな欠けが先、10.4%で替える")):
        ax.plot(*zip(*curves[n]), color=c, ls=ls, lw=2, label=t)
    ax.axvline(curves["half"][12][0], color=INK, ls=":", lw=1); ax.axvline(curves["reverse"][52][0], color=INK, ls=":", lw=1); ax.set_xlim(0, 20.5); ax.set_ylim(0, 13.5)
    ax.set_xlabel("軽くなった割合（%）"); ax.set_ylabel("円に足りない分（ポイント）"); ax.set_title("替えたあと、足りない分は小さな欠けだけの線に近づく", loc="left", fontsize=12.5); ax.legend(handles=[*ax.get_legend_handles_labels()[0], Line2D([], [], color=INK, ls=":", lw=1, label="替える所")], frameon=False, fontsize=9.5)
    save(fig, f"a{NO}_path.png", SRC)

    fig, ax = plt.subplots(figsize=(7.4, 4.3)); x = np.arange(4)
    for d, n, kw in ((-.19, "big_first", dict(color=ORANGE)), (.19, "small_first", dict(color="white", ec=ORANGE, hatch="//", lw=1.3))):
        h = [g[n]["ratio"][0] for g in sw.values()]; ax.bar(x + d, h, .36, **kw)
        for a, b in zip(x + d, h):
            ax.text(a, b + .02, fix(b, 2), ha="center", va="bottom", fontsize=10)
    ax.axhline(1, color=BLUE, lw=1.5); ax.set_xticks(x); ax.set_xticklabels([f"{q}%\n計{g['big_first']['hits']}回" for q, g in sw.items()]); ax.set_ylim(0, 2.05); ax.set_xlabel("2割のうち、大きな欠けで減らす分と、当たる回数"); ax.set_ylabel("円に足りない分\n（小さな欠けだけの何倍か）")
    ax.set_title("大きな欠けの分が多いほど、足りない分は多く残る", loc="left", fontsize=12.5); ax.legend(handles=[Patch(color=ORANGE, label="大きな欠けが先"), Patch(fc="white", ec=ORANGE, hatch="//", label="小さな欠けが先"), Line2D([], [], color=BLUE, label="小さな欠けだけ（1倍）")], frameon=False, fontsize=9.5, loc="upper left", ncol=3)
    save(fig, f"a{NO}_switch.png", SRC, y=-.06)


if __name__ == "__main__":
    main()
