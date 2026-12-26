"""3735 欠けの大きさと当たる回数が同じなら、重さが2倍・4倍の石は、100回当たったあと、円に足りない分が何倍ずつ残るのか？（石の角の取れ方）

形の同じ、重さだけ違う石の断面10,000個ずつに、同じ大きさの欠けを同じ回数当てる。乱数の種は、形と当たる向きが 3729。
"""
import csv, json, math, time
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import *

NO = 3735
SRC = "出典：作成者が置いた架空のデータ（記事3735。架空の石の断面、乱数の種 3729）"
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


WEIGHTS = (.5, 1, 2, 4, 8)                                      # 石の重さ（共通の場の石の何倍か）
LONG = {.5: 100, 1: 100, 2: 200, 4: 400, 8: 100}                # 主な場で当てる回数


def go(w, hits, k=0, scale=1, s=None, flat=0.0, rest=False, faces=FACES, marks=(), each=None):
    """重さ w 倍の石。石を同じ大きさ（広さ1）に縮めて見るので、同じ欠けは 0.2%÷w になる。回数は scale で割る"""
    m = {t: round(t / scale) for t in marks}
    _, kept = tumble(s or world(k, faces), [CHIP * scale / w] * round(hits / scale), seed=seed_of(k), flat=flat, rest=rest, marks=tuple(m.values()), each=each)
    return {t: kept[i] for t, i in m.items()}


def compare(k=0, **kw):
    s = world(k, kw.get("faces", FACES)); v = {w: lack(go(w, 100, k, s=s, marks=(100,), **kw)[100]) for w in (1, 2, 4)}
    return {w: {"lack": mean_band(v[w]), "ratio": ratio_band(v[w], v[1])} for w in v}


def naive_check(n=8):
    s = random_stones(); fast = roundness(*go(4, 100, s=s, marks=(100,))[100])[:n]; rng = np.random.default_rng([FIELD_SEED, 1]); ang = [rng.random(N)[:n] * 2 * np.pi for _ in range(100)]; gap = 0
    for i in range(n):
        p = [(2 * x, 2 * y) for x, y in s[0][i]]                              # 重さ4倍＝縦横2倍の石を、縮めずにそのまま 0.2% ずつ切る
        for a in ang:
            p = _cut(p, a[i], CHIP)
        gap = max(gap, abs(_round(p) - fast[i]))
    return {"stones": n, "max_gap_round": gap, "all_below_1e-6": gap < 1e-6}


def main():
    out = {"field_check": check_field(), "naive_check": naive_check()}; assert out["naive_check"]["all_below_1e-6"], out
    s = world(); start = float(100 - roundness(*s).mean()); curve = {w: [start] for w in WEIGHTS}; v, half, ends = {}, {}, {}
    keep = {}
    for w in WEIGHTS:
        T = LONG[w]; keep[w] = go(w, T, s=s, marks=tuple({50, 100, T}), each=lambda t, a, b, w=w: curve[w].append(float(100 - roundness(a, b).mean())))
        v[w] = lack(keep[w][100]); ends[w] = roundness(*keep[w][100])
    out["start_lack"] = start
    out["main"] = {w: {"loss_pct": 100 * CHIP * 100 / w, "lack": mean_band(v[w]), "ratio": ratio_band(v[w], v[1]), "round": float(ends[w].mean()), "less_round_stones_pct": float((ends[w] < ends[1]).mean() * 100), "lack50": float(lack(keep[w][50]).mean()), "ratio50": ratio_band(lack(keep[w][50]), lack(keep[1][50]))} for w in WEIGHTS}
    out["same_loss"] = {w: {"hits": LONG[w], "lack": mean_band(lack(keep[w][LONG[w]])), "ratio": ratio_band(lack(keep[w][LONG[w]]), v[1])} for w in (2, 4)}   # どちらも2割軽くなった所
    lim = curve[1][100]; out["catch_up"] = {w: {"first_hit": next(t for t, x in enumerate(curve[w]) if x <= lim), "loss_pct": None, "at": {t: curve[w][t] for t in ((125, 150, 175) if w == 2 else (200, 250, 300))}} for w in (2, 4)}
    for w, c in out["catch_up"].items():
        c["loss_pct"] = 100 * CHIP * c["first_hit"] / w; c["times_hits"] = c["first_hit"] / 100
    c = curve[1]; out["remove_vs_lack"] = {w: {"removed_vs_1": 1 / w, "gained_round": start - float(v[w].mean()), "gain_vs_1": (start - float(v[w].mean())) / (start - float(v[1].mean()))} for w in WEIGHTS}
    out["finer"] = {n: compare(**kw) for n, kw in FINER}; out["rules"] = {n: compare(**kw) for n, kw in RULES}; out["remake"] = [compare(k) for k in REMAKE]
    R = out["remake"]; out["remake_range"] = {"lack1": span([r[1]["lack"][0] for r in R]), "ratio2": span([r[2]["ratio"][0] for r in R]), "ratio4": span([r[4]["ratio"][0] for r in R])}
    half = []
    for k in REMAKE:                                                           # 重さ半分の石（逆の例）も作り直す
        z = world(k); half.append(ratio_band(lack(go(.5, 100, k, s=z, marks=(100,))[100]), lack(go(1, 100, k, s=z, marks=(100,))[100]))[0])
    out["remake_range"]["ratio_half"] = span(half)
    out["half_finer"] = {}
    for n, kw in FINER + RULES[1:2]:
        z = world(); out["half_finer"][n] = ratio_band(lack(go(.5, 100, s=z, marks=(100,), **kw)[100]), lack(go(1, 100, s=z, marks=(100,), **kw)[100]))
    # 1倍の石を100回で止めずに当て続ける（足りない分がいちばん少なくなる所を見る）
    long1 = [start]; go(1, 300, s=s, each=lambda t, a, b: long1.append(float(100 - roundness(a, b).mean()))); t = int(np.argmin(long1)); out["one_long"] = {"lowest_hit": t, "loss_pct": 100 * CHIP * t, "lack": long1[t], "at200": long1[200], "at300": long1[300]}
    dump(f"a{NO}_main.json", out)

    M = out["main"]
    wcsv(RES / "weights.csv", ["weight", "loss_pct", "lack_pt", "lack_low", "lack_high", "ratio", "ratio_low", "ratio_high", "lack_at_50_hits", "ratio_at_50_hits"], [[w, m["loss_pct"], *m["lack"], *m["ratio"], m["lack50"], m["ratio50"][0]] for w, m in M.items()])
    wcsv(RES / "checks.csv", ["kind", "case", "lack_1x", "lack_2x", "ratio_2x", "ratio_2x_low", "ratio_2x_high", "lack_4x", "ratio_4x", "ratio_4x_low", "ratio_4x_high"],
         [[k, n, g[1]["lack"][0], g[2]["lack"][0], *g[2]["ratio"], g[4]["lack"][0], *g[4]["ratio"]] for k, z in (("欠けの大きさ", out["finer"].items()), ("決まり", out["rules"].items()), ("作り直し", [(str(seed_of(j)), r) for j, r in zip(REMAKE, R)])) for n, g in z])
    wcsv(DATA / "path.csv", ["weight", "hit", "loss_pct", "lack_pt"], [[w, t, 100 * CHIP * t / w, x] for w, c in curve.items() for t, x in enumerate(c)])

    name = {.5: "半分", 1: "1倍", 2: "2倍", 4: "4倍", 8: "8倍"}; fig, ax = plt.subplots(figsize=(7.4, 4.3))
    for x, w in enumerate(WEIGHTS):
        c = M[w]["lack"]; ax.bar(x, c[0], .6, color=BLUE if w == 1 else ORANGE); ax.errorbar(x, c[0], [[c[0] - c[1]], [c[2] - c[0]]], color=INK, capsize=4, lw=1.1)
        ax.text(x, c[2] + .12, f"{fix(c[0], 2)}ポイント\n（{fix(M[w]['ratio'][0], 2)}倍）", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{name[w]}\n減り{M[w]['loss_pct']:g}%" for w in WEIGHTS]); ax.set_ylim(0, 9.6); ax.set_xlabel("石の重さと、100回で軽くなった割合"); ax.set_ylabel("100回当たったあとの\n円に足りない分（ポイント）")
    ax.set_title("1回に0.2%欠けるこの場では、重い石も、半分の重さの石も多く残る", loc="left", fontsize=12); ax.legend(handles=[Patch(color=BLUE, label="重さ1倍（欠けは重さの0.2%）"), Patch(color=ORANGE, label="重さを変えた石（欠けの大きさは同じ）"), Line2D([], [], color=INK, label="平均の幅")], frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_answer.png", SRC, y=-.06)

    LS = {1: "-", 2: "-", 4: "--"}
    for tag, xl, ti in (("hits", "当たった回数", "重さ1・2・4倍を同じ回数で比べると、軽い石のほうが足りない分は少ない"), ("loss", "軽くなった割合（%）", "同じ割合だけ軽くなった所で比べると、重い石のほうが丸い")):
        fig, ax = plt.subplots(figsize=(7.4, 4.3))
        for w in (1, 2, 4):
            y = np.array(curve[w]); x = np.arange(len(y)) if tag == "hits" else 100 * CHIP * np.arange(len(y)) / w; ax.plot(x, y, color=BLUE if w == 1 else ORANGE, ls=LS[w], lw=2, label=f"重さ{w}倍")
        ax.axhline(lim, color=INK, ls=":", lw=1.1, label=f"重さ1倍の100回後（{fix(lim, 2)}）")
        if tag == "hits":
            for w in (2, 4):
                t = out["catch_up"][w]["first_hit"]; ax.plot(t, curve[w][t], "o", color=ORANGE, ms=7); ax.annotate(f"{t}回", (t, curve[w][t]), xytext=(4, 9) if w == 4 else (-26, -19), textcoords="offset points", fontsize=10)
        ax.set_ylim(0, 13.5); ax.set_xlim(0); ax.set_xlabel(xl); ax.set_ylabel("円に足りない分（ポイント）"); ax.set_title(ti, loc="left", fontsize=12); ax.legend(frameon=False, fontsize=9.5); save(fig, f"a{NO}_{tag}.png", SRC)


if __name__ == "__main__":
    main()
