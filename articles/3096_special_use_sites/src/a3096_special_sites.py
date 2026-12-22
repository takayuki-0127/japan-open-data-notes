"""3096 使い道のせいで1つの型が4倍多く出る場所が3か所あると、平均何番ずれ、出た数を100個に増やすとずれは減るのか（出土品の並べ方）

3か所をでたらめに選び（種の並び[3096, 4]）、回ごとに決めた1つの型（[3096, 5]、3か所とも同じ型）の割合を4倍にして1にそろえ直す。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, peaks, type_share, draw_types, arrange, rank_corr, mean_band, boot_band, rounded, round_half_up, field_check, save,
                    FIELD_EXPECTED, RUNS, TYPES, DATA, RES, BLUE, ORANGE, INK)

NO = 3096
SRC = "出典：作成者が置いた架空のデータ（記事3096）。"
REMAKE = (1, 2, 3, 4, 5)                               # 場の種 309301〜309305、場面の種 309601〜309605
SETS = (("型の山を−20〜120年に置く", peaks(8, -20, 120)), ("型の山を10〜90年に置く", peaks(8, 10, 90)))


def band(v):
    """回ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(float(v), 9), nd):.{nd}f}"


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3093）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def shift(pos):
    """並べた番と本当の番の差の大きさ［回×場所］"""
    return np.abs(pos - np.arange(1, pos.shape[1] + 1))


def of(v, m):
    """印 m の付いた場所の、回ごとの平均"""
    return (v * m).sum(1) / m.sum(1)


def ratio(x, y):
    return x / y


def cut(x, y):
    """x から y へ減った割合（%）"""
    return 100 * (1 - y / x)


def biased(seed, F, k=3, times=4., which=None, center=None):
    """（使い道の違う場所の印, 多く出る型, 型の割合）。which で型を決められる（0〜7）"""
    r = np.random.default_rng([seed, 4]).random(F["t"].shape); m = np.zeros(r.shape, bool); np.put_along_axis(m, np.argsort(r, 1)[:, :k], True, 1)
    j = np.random.default_rng([seed, 5]).integers(0, TYPES, len(m)) if which is None else np.full(len(m), which)
    w = np.where(m[:, :, None] & (np.arange(TYPES) == j[:, None, None]), times, 1.) * type_share(F["t"], center)
    return m, j, w / w.sum(2, keepdims=True)


def main():
    out = {"field_check": check_field()}
    F = make_field()
    def two(m, p, G=F):
        """30個と100個で並べ、使い道の違う場所とほかの場所のずれを比べる"""
        d = {n: shift(arrange(G, draw_types(G, p, n))) for n in (30, 100)}; a, b, x, y = of(d[30], m), of(d[100], m), of(d[30], ~m), of(d[100], ~m)
        return d, {"special_30": band(a), "special_100": band(b), "special_30_minus_100": band(a - b), "special_cut_pct": list(boot_band(cut, a, b)),
                   "others_30": band(x), "others_100": band(y), "others_cut_pct": list(boot_band(cut, x, y))}
    m, j, p = biased(NO, F); D, first = two(m, p); out["main"] = first
    for n in (10, 300):
        D[n] = shift(arrange(F, draw_types(F, p, n)))
    D["no_noise"] = shift(arrange(F, p)); f0 = type_share(F["t"]); out["by_finds"] = []
    for n in (10, 30, 100, 300, "no_noise"):
        d0 = shift(arrange(F, f0 if n == "no_noise" else draw_types(F, f0, n))); a, b = of(D[n], m), of(D[n], ~m)
        out["by_finds"].append({"finds": n, "special": band(a), "others": band(b), "times": list(boot_band(ratio, a, b)) , "unbiased_same3": band(of(d0, m))})
    out["special_300_minus_no_noise"] = band(of(D[300], m) - of(D["no_noise"], m))
    # 多く出る型を1つに決めて5,000回ずつ
    out["by_type"] = []
    for t in (4., 8.):
        for k in range(TYPES):
            mm, _, pp = biased(NO, F, times=t, which=k); _, r = two(mm, pp); r["special_no_noise"] = band(of(shift(arrange(F, pp)), mm)); out["by_type"].append({"times": int(t), "type": k + 1, **r})
    out["ways"] = [{"way": "主な場（4倍・3か所）", **first}]
    for nm, kw in (("2倍", {"times": 2.}), ("8倍", {"times": 8.}), ("1か所", {"k": 1}), ("6か所", {"k": 6}), *[(a, {"center": c}) for a, c in SETS]):
        mm, _, pp = biased(NO, F, **kw); out["ways"].append({"way": nm, **two(mm, pp)[1]})
    out["remake"] = []
    for r in REMAKE:
        G = make_field(309300 + r); sc = NO * 100 + r; mm, _, pp = biased(sc, G); v = two(mm, pp, G)[1]; row = {"seed": 309300 + r, "scene_seed": sc, "special_30": v["special_30"][0], "special_100": v["special_100"][0], "special_cut_pct": v["special_cut_pct"][0], "others_cut_pct": v["others_cut_pct"][0]}
        for k in range(TYPES):                         # 型を1つに決めて8倍のとき
            mm, _, pp = biased(sc, G, times=8., which=k); v = two(mm, pp, G)[1]["special_30_minus_100"]; row[f"type{k + 1}_x8_30_minus_100"] = v[0]; row[f"type{k + 1}_x8_lo"] = v[1]; row[f"type{k + 1}_x8_hi"] = v[2]
        out["remake"].append(row)
    out["remake_range"] = {k: [min(r[k] for r in out["remake"]), max(r[k] for r in out["remake"])] for k in out["remake"][0] if not k.endswith(("seed", "_lo", "_hi"))}

    (RES / "a3096_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    ks = ("special_30", "special_100", "special_30_minus_100", "special_cut_pct", "others_30", "others_100", "others_cut_pct")
    write_csv(RES / "by_type.csv", [{"times": r["times"], "type": r["type"], **{a: b for k in ks + ("special_no_noise",) for a, b in flat(k, r[k]).items()}} for r in out["by_type"]])
    write_csv(RES / "ways.csv", [{"way": r["way"], **{a: b for k in ks for a, b in flat(k, r[k]).items()}} for r in out["ways"]])
    write_csv(DATA / "shift_by_run.csv", [{"run": i + 1, "type": int(j[i]) + 1, **{f"special_{n}": float(of(D[n], m)[i]) for n in (30, 100)}, **{f"others_{n}": float(of(D[n], ~m)[i]) for n in (30, 100)}} for i in range(RUNS)])

    # 図1：出た数
    fig, ax = plt.subplots(figsize=(8.8, 4.7))
    for i, r in enumerate(out["by_finds"]):
        for dx, k, c, nm in ((-.2, "special", ORANGE, "1つの型が4倍多く出る場所"), (.2, "others", BLUE, "ほかの場所")):
            ax.bar(i + dx, r[k][0], width=.38, color=c, label=nm if i == 0 else None); ax.plot([i + dx] * 2, r[k][1:], color=INK, lw=1.2); ax.text(i + dx, r[k][2] + .08, num(r[k][0], 2), ha="center", fontsize=9.5)
    ax.set_xticks(range(5)); ax.set_xticklabels(["10個", "30個", "100個", "300個", "出方の振れが\nないとき"]); ax.set_ylim(0, 7); ax.set_xlabel("1か所で出た数"); ax.set_ylabel("1か所あたりのずれ（番）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("ほかの場所は数で縮み、1つの型が多い場所は3.5番ほど残る")
    save(fig, "a3096_by_finds.png", SRC + "30か所のうち3か所、多く出る型は回ごとに変わる。5,000回の平均。黒い細い線は95%の幅", y=-.05)
    # 図2：多く出る型ごとの変わり方
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5), sharey=True)
    for ax, t in zip(axes, (4, 8)):
        for r in [r for r in out["by_type"] if r["times"] == t]:
            v = [-r["special_30_minus_100"][i] for i in (0, 2, 1)]; ax.bar(r["type"], v[0], width=.65, color=ORANGE, label="1つの型が多く出る場所" if r["type"] == 1 else None); ax.plot([r["type"]] * 2, v[1:], color=INK, lw=1.2)
            ax.text(r["type"], (v[2] + .03) if v[0] > 0 else (v[1] - .03), ("＋" if v[0] > 0 else "−") + num(abs(v[0]), 2), ha="center", va="bottom" if v[0] > 0 else "top", fontsize=9)
        ax.axhline(0, color=INK, lw=1, ls=":"); ax.set_xticks(range(1, 9)); ax.set_xlabel("多く出る型（1が古い端、8が新しい端）"); ax.set_title(f"{t}倍多く出るとき", fontsize=12); ax.set_ylim(-1.15, .45)
    axes[0].set_ylabel("ずれの変化（番。30個→100個）"); axes[1].legend(frameon=False, fontsize=9, loc="lower right"); fig.suptitle("8倍だと、真ん中の型4・5のほかは、数を増やすとずれがわずかに増える", y=.97); fig.tight_layout()
    save(fig, "a3096_by_type.png", SRC + "型を1つに決めて5,000回ずつ。黒い細い線は95%の幅")
    # 図3：倍率
    fig, ax = plt.subplots(figsize=(8.2, 4.6)); W = {r["way"]: r for r in out["ways"]}
    for i, k in enumerate(("2倍", "主な場（4倍・3か所）", "8倍")):
        for dx, a, c, nm in ((-.2, "special_cut_pct", ORANGE, "1つの型が多く出る場所"), (.2, "others_cut_pct", BLUE, "ほかの場所")):
            v = W[k][a]; ax.bar(i + dx, v[0], width=.38, color=c, label=nm if i == 0 else None); ax.plot([i + dx] * 2, v[1:], color=INK, lw=1.2); ax.text(i + dx, v[2] + .8, num(v[0], 1) + "%", ha="center", fontsize=9.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(["2倍", "4倍", "8倍"]); ax.set_ylim(0, 52); ax.set_xlabel("1つの型が何倍多く出るか"); ax.set_ylabel("30個から100個にして減ったずれ（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("2倍・4倍・8倍と偏るほど、数を増やしてもずれは減りにくい")
    save(fig, "a3096_by_times.png", SRC + "多く出る型は回ごとに変わる。5,000回の平均。黒い細い線は95%の幅")


if __name__ == "__main__":
    main()
