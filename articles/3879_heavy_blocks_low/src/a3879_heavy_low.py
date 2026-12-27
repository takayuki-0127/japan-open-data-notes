"""3879：重さの違う積み木を、でたらめな順・重い順・軽い順に積むと、崩れる割合はそろった塔の何倍か"""
import csv, json
from common import *

S = SPREAD
NO = int(Path(__file__).name[1:5])
REMAKE = [(i, FIELD_SEED * 100 + i, NO * 100 + i) for i in range(1, 6)]     # 作り直し5通りの種


def other_draws(kind, seed=FIELD_SEED):
    """ずれの形を変えたもと（標準偏差1）。flat：平らな散らばり、far：10段に1段ほどだけ3倍ずれる"""
    rng = np.random.default_rng([seed, 2 if kind == "flat" else 3])
    def f(shape):
        if kind == "flat":
            return rng.uniform(-3 ** .5, 3 ** .5, shape)
        g = rng.standard_normal(shape); far = rng.random(shape[:2] + (1,)) < 0.1
        return g * np.where(far, 3, 1) / 1.8 ** .5
    z = f((TOWERS, 19, 2)); return z, np.concatenate([z[:HIGH_TOWERS], f((HIGH_TOWERS, 130, 2))], 1)


def changed_fields(z, zh):
    """決まりを1つ変えた8通り：（名前、20段のもと、150段のもと、1辺の半分に掛ける前の引き分mm、積み終わりだけで見るか）"""
    up = lambda a: a * (0.8 + 0.02 * np.arange(2, a.shape[1] + 2))[None, :, None]
    hand = np.where(np.arange(TOWERS) % 2 == 0, 2 / 3, 4 / 3)[:, None, None]
    yield "ずれを全部0.8倍", z * .8, zh * .8, 0, False
    yield "ずれを全部1.25倍", z * 1.25, zh * 1.25, 0, False
    yield "平らな散らばり", *other_draws("flat"), 0, False
    yield "10段に1段ほどだけ3倍ずれる", *other_draws("far"), 0, False
    yield "上の段ほど大きくずれる", up(z), up(zh), 0, False
    yield "手元の確かさが塔で違う", z * hand, zh * hand[:HIGH_TOWERS], 0, False
    yield "ふちから1mmは支えない", z, zh, 1, False
    yield "積み終わった形だけで見る", z, zh, 0, True


def r4(v):
    """四捨五入で小数4桁（入れ子も）"""
    if isinstance(v, dict): return {str(k): r4(a) for k, a in v.items()}
    if isinstance(v, (list, tuple)): return [r4(a) for a in v]
    if isinstance(v, (bool, np.bool_)): return bool(v)
    if isinstance(v, (int, np.integer)): return int(v)
    if isinstance(v, (float, np.floating)): return round_half_up(v, 4)
    return v


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([r4(list(r)) for r in rows])


def low_high(main, vals):
    """作り直し5通りの最小〜最大と、主な値がその外に出るか"""
    a, b = r4(float(min(vals))), r4(float(max(vals))); return {"min": a, "max": b, "main_outside": not a <= r4(float(main)) <= b}


def check():
    got = rounded(field_check()); return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def finish(out):
    (RES / f"a{NO}_main.json").write_text(json.dumps(r4(out), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


JP = {"random": "でたらめな順", "heavy_low": "重い順に下から", "light_low": "軽い順に下から"}
RANGES = (("0.8〜1.2倍", "w12"), ("0.5〜1.5倍", "w15"), ("0.25倍と1.75倍の2種類", "two"))


def weights(seed):
    """場面の乱数：0.5〜1.5倍（どれも同じ出やすさ）を先に、2種類（0.25倍と1.75倍を半々）を次に引く。0.8〜1.2倍は、0.5〜1.5倍の1からの離れを0.4倍にしたもの"""
    r = np.random.default_rng([seed, 1]); a = r.uniform(.5, 1.5, (TOWERS, LEVELS)); b = np.where(r.random((TOWERS, LEVELS)) < .5, .25, 1.75)
    return {"w12": 1 + .4 * (a - 1), "w15": a, "two": b}


def orders(w):
    return {"random": w, "heavy_low": -np.sort(-w, 1), "light_low": np.sort(w, 1)}


def fall(p, w=None, half=HALF, end=False):
    return (room(p, w, half) < 0).any(1) if end else collapse(p, w, half)[0] <= p.shape[1]


def swing(w, joint):
    """式：下から joint か所目の境目で、上の重さの真ん中の振れ（1段のずれの何倍か）。塔ごとの式の値を2乗して平均し、平方根を取る"""
    t = np.cumsum(w[:, ::-1], 1)[:, ::-1][:, joint:]; return float(np.sqrt(((t / t[:, :1]) ** 2).sum(1).mean()))


def main():
    out = {"field_check": check()}
    z, zh = draws(); del zh
    p = place_on_last(S * z); base, wh0 = collapse(p); base = base <= LEVELS; W = weights(NO); out["towers"] = TOWERS
    out["even"] = {"share": share_band(base), "count": int(base.sum())}
    rows, main_ = [("重さがそろう", "", *share_band(base), 1, 1, 1)], {}
    for nm, k in RANGES:
        for o, v in orders(W[k]).items():
            a = fall(p, v); main_[f"{k}_{o}"] = {"share": share_band(a), "count": int(a.sum()), "ratio": ratio_band(a, base), "gap": gap_band(a, base),
                                                "fell_only_here": int((a & ~base).sum()), "fell_only_even": int((base & ~a).sum())}
            rows.append((nm, JP[o], *share_band(a), *ratio_band(a, base)))
    out["main"] = main_
    # 塔1本ずつの向き：置く途中も見るなら、重い順はそろった塔より先に崩れず、軽い順はそろった塔より後に崩れない（式どおり）。積み終わりだけで見ると、そうとは限らない
    e0 = fall(p, end=True); o15 = orders(W["w15"]); eh, el = fall(p, o15["heavy_low"], end=True), fall(p, o15["light_low"], end=True)
    out["one_by_one_w15"] = {"on_the_way_heavy_low_fell_but_even_stood": main_["w15_heavy_low"]["fell_only_here"], "on_the_way_light_low_stood_but_even_fell": main_["w15_light_low"]["fell_only_even"],
                             "end_only_heavy_low_fell_but_even_stood": int((eh & ~e0).sum()), "end_only_light_low_stood_but_even_fell": int((e0 & ~el).sum())}
    # 式：境目ごとの真ん中の振れ
    J = (1, 5, 10, 15); one = np.ones((1, LEVELS)); out["swing_formula"] = {"even": {str(j): swing(one, j) for j in J}}
    for nm, k in RANGES:
        for o, v in orders(W[k]).items(): out["swing_formula"][f"{k}_{o}"] = {str(j): swing(v, j) for j in J}
    cnt = {}
    for o, v in (("even", np.ones_like(W["w15"])), *orders(W["w15"]).items()):
        m = (p[:, 1:, 0] * v[:, 1:]).sum(1) / v[:, 1:].sum(1); cnt[o] = float(m.std() / S)
    out["swing_counted_joint1_w15"] = cnt
    write_csv(DATA / "swing_formula.csv", ["weights_order"] + [f"joint{j}_times_sd" for j in J], [(k, *[v[str(j)] for j in J]) for k, v in out["swing_formula"].items()])
    # ずれの大きさを変える（倍率）
    by = {}
    for s in (2.5, 3, 4, 5):
        q = place_on_last(s * z); b = fall(q); by[str(s)] = {"even": share_band(b), "even_count": int(b.sum())}
        for k in ("w15", "two"):
            for o, v in orders(W[k]).items(): a = fall(q, v); by[str(s)][f"{k}_{o}"] = {"share": share_band(a), "ratio": ratio_band(a, b)}
    out["by_sd"] = by
    write_csv(RES / "ratio_by_sd.csv", ["sd_mm", "weights", "order", "fallen_pct", "even_fallen_pct", "ratio", "ratio_low95", "ratio_high95"],
              [(float(s), dict((k, n) for n, k in RANGES)[k], JP[o], v[f"{k}_{o}"]["share"][0], v["even"][0], *v[f"{k}_{o}"]["ratio"]) for s, v in by.items() for k in ("w15", "two") for o in JP])
    # 作り直し
    re = {k: [] for k in main_}; rs = {k: [] for k in main_}; re0 = []
    for _, fs, ss in REMAKE:
        z2, _ = draws(fs, high=False); q = place_on_last(S * z2); b = fall(q); re0.append(float(b.mean() * 100)); w2 = weights(ss)
        for _, k in RANGES:
            for o, v in orders(w2[k]).items(): a = fall(q, v); re[f"{k}_{o}"].append(float(a.mean() / b.mean())); rs[f"{k}_{o}"].append(float(a.mean() * 100))
    out["remake_even"] = low_high(out["even"]["share"][0], re0)
    out["remake_ratio"] = {k: low_high(main_[k]["ratio"][0], v) for k, v in re.items()}; out["remake_share"] = {k: low_high(main_[k]["share"][0], v) for k, v in rs.items()}
    # 決まりを1つ変える
    ch = {}
    def one_(zz, half, end):
        q = place_on_last(S * zz); b = fall(q, None, half, end); r = {"even": share_band(b)}
        for k in ("w15", "two"):
            for o, v in orders(W[k]).items(): r[f"{k}_{o}_ratio"] = ratio_band(fall(q, v, half, end), b)
        return r
    ch["共通の場"] = one_(z, HALF, False)
    zh = draws()[1]
    for n_, zz, _, cut, end in changed_fields(z, zh): ch[n_] = one_(zz, HALF - cut, end)
    out["changed"] = ch
    write_csv(RES / "order_ratio.csv", ["weights", "order", "fallen_pct", "fallen_low95", "fallen_high95", "ratio_to_even", "ratio_low95", "ratio_high95"], rows)
    k = list(ch["共通の場"]); write_csv(RES / "changed_rules.csv", ["rule", "even_pct"] + k[1:], [(n_, *[v[a][0] for a in k]) for n_, v in ch.items()])
    finish(out); figures(out, W["w15"], p, base)


def figures(out, w, p, base):
    src = "出典：作成者が置いた架空の積み木の塔（乱数の種 3873、重さは3879、100,000本）"; lab = lambda v: round_half_up(r4(v), 2); m = out["main"]
    # 図1：倍率
    fig, ax = plt.subplots(figsize=(8.6, 4.7))
    for j, (nm, k) in enumerate(RANGES[1:]):
        v = [m[f"{k}_{o}"]["ratio"] for o in JP]; x = np.arange(3) + (j - .5) * .36
        ax.bar(x, [a[0] for a in v], .34, color=PURPLE if j == 0 else "white", ec=PURPLE, lw=1.6, label=f"重さ{nm}")
        ax.errorbar(x, [a[0] for a in v], yerr=[[a[0] - a[1] for a in v], [a[2] - a[0] for a in v]], fmt="none", ecolor=INK, lw=1.1, capsize=3)
        for a, b in zip(x, v): ax.text(a, b[2] + .05, f"{lab(b[0])}倍", ha="center")
    ax.axhline(1, color=BLUE, lw=1.8, label="重さがそろった塔（1倍）"); ax.set_xticks(range(3), list(JP.values())); ax.set_ylim(0, 3.6); ax.set_ylabel("20段までに崩れる割合が、そろった塔の何倍か")
    ax.set_title("積む順と、崩れる割合の倍率（ずれ3mm）", loc="left"); ax.legend(frameon=False, loc="upper left"); save(fig, "a3879_ratio.png", src)
    # 図2：ずれの大きさと倍率
    fig, ax = plt.subplots(figsize=(8.4, 4.7)); X = list(out["by_sd"])
    for o, mk in zip(JP, "osD"):
        v = [out["by_sd"][s][f"w15_{o}"]["ratio"] for s in X]; x = np.array([float(s) for s in X])
        ax.errorbar(x, [a[0] for a in v], yerr=[[a[0] - a[1] for a in v], [a[2] - a[0] for a in v]], color=PURPLE, marker=mk, lw=1.8, capsize=3); ax.text(5.08, v[-1][0], JP[o], va="center", fontsize=10.5)
    ax.plot([2.4, 5], [1, 1], color=BLUE, lw=1.8); ax.text(2.42, 1.09, "重さがそろった塔", color=BLUE, fontsize=9.5); ax.set_xlim(2.4, 5.75); ax.set_ylim(0, 2.6); ax.set_xticks([2.5, 3, 4, 5], ["2.5mm", "3mm", "4mm", "5mm"]); ax.set_xlabel("1段のずれ（標準偏差）"); ax.set_ylabel("そろった塔の何倍か")
    ax.set_title("ずれが大きいほど、倍率は1に近づく（重さ0.5〜1.5倍）", loc="left"); save(fig, "a3879_by_sd.png", src)
    # 図3：同じ20個・同じずれで、順だけを変えた塔（重い順なら立ち、軽い順なら崩れる塔のうち、番号がいちばん若いもの）
    od = orders(w); h, _ = collapse(p, od["heavy_low"]); l, _ = collapse(p, od["light_low"]); i = int(np.flatnonzero((h > LEVELS) & (l <= LEVELS) & ~base)[0])
    fig, axs = plt.subplots(1, 2, figsize=(8.8, 5.4), sharey=True)
    for ax, o, t in zip(axs, ("heavy_low", "light_low"), ("重い順に下から：20段まで立つ", f"軽い順に下から：{int(l[i])}段目で崩れる")):
        n = LEVELS if o == "heavy_low" else int(l[i])
        for k in range(n): ax.add_patch(plt.Rectangle((p[i, k, 0] - 20, k), 40, 1, fc=BROWN, alpha=float(np.clip((od[o][i, k] - .4) / 1.3, .05, 1)), ec="none")); ax.add_patch(plt.Rectangle((p[i, k, 0] - 20, k), 40, 1, fc="none", ec=BROWN, lw=.9))
        ax.set_xlim(-70, 70); ax.set_ylim(0, 21); ax.set_yticks(range(0, 21, 5)); ax.set_title(t, loc="left", fontsize=11); ax.set_xlabel("横の場所（mm）")
    axs[0].set_ylabel("段"); fig.suptitle("同じ20個・同じずれで、積む順だけを変えた塔（色が濃いほど重い。そろった重さと重い順なら立ち、\n軽い順なら崩れる塔のうち、番号がいちばん若い塔）", fontsize=10.5, y=1.02); fig.tight_layout(); save(fig, "a3879_one_tower.png", src)


if __name__ == "__main__":
    main()
