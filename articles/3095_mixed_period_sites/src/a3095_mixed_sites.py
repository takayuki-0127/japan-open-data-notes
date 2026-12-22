"""3095 2つの時期の物がまざった場所が30か所のうち3か所あると、その3か所は平均何番ずれ、ほかの何倍なのか（出土品の並べ方）

3か所をでたらめに選び（種の並び[3095, 4]）、物の半分を別の時期（[3095, 5]、0〜100年ででたらめ）の割合から出す。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, peaks, type_share, draw_types, arrange, rank_corr, mean_band, boot_band, rounded, round_half_up, field_check, save,
                    FIELD_EXPECTED, SITES, SPAN, LENGTH, DATA, RES, BLUE, ORANGE, INK)

NO = 3095
SRC = "出典：作成者が置いた架空のデータ（記事3095）。"
REMAKE = (1, 2, 3, 4, 5)                               # 場の種 309301〜309305、場面の種 309501〜309505
SETS = (("型の山を−20〜120年に置く", peaks(8, -20, 120)), ("型の山を10〜90年に置く", peaks(8, 10, 90)))
GAPS = ((0, 20), (20, 40), (40, 60), (60, 101))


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


def mixed(seed, F, k=3, part=.5, center=None, length=LENGTH):
    """（まざった場所の印, 別の時期の年, 型の割合）。印の場所は、物の part が別の時期のもの"""
    r = np.random.default_rng([seed, 4]).random(F["t"].shape); m = np.zeros(r.shape, bool); np.put_along_axis(m, np.argsort(r, 1)[:, :k], True, 1)
    t2 = np.random.default_rng([seed, 5]).random(m.shape) * SPAN
    p, q = type_share(F["t"], center, length), type_share(t2, center, length)
    return m, t2, np.where(m[:, :, None], (1 - part) * p + part * q, p)


def middle_shift(F, q, m, t2, part=.5):
    """まざった場所の本当の年を、2つの時期の真ん中（part が半分でなければ物の割合で分けた年）と見たときのずれ"""
    tm = np.where(m, (1 - part) * F["t"] + part * t2, F["t"]); w = np.argsort(np.argsort(tm, 1), 1) + 1
    a, b = np.abs(q - w), np.abs(SITES + 1 - q - w)                # 向きも、この順に合うほうへそろえ直す
    return np.where((a ** 2).sum(1)[:, None] <= (b ** 2).sum(1)[:, None], a, b)


def pair(d, m):
    x, y = of(d, m), of(d, ~m)
    return {"mixed": band(x), "others": band(y), "times": list(boot_band(ratio, x, y))}


def main():
    out = {"field_check": check_field()}
    F = make_field(); rows = []
    def line(name, n=30, k=3, part=.5, center=None, length=LENGTH):
        m, t2, p = mixed(NO, F, k, part, center, length); q = arrange(F, draw_types(F, p, n)); d = shift(q)
        rows.append({"way": name, "finds": n, "sites": k, "second_part": part, "length": int(length), **pair(d, m), "corr": band(rank_corr(q)), "middle": pair(middle_shift(F, q, m, t2, part), m)})
        return m, t2, q, d
    m, t2, q, d = line("主な場")
    out["main"] = rows[0]
    q0 = arrange(F, draw_types(F, type_share(F["t"]), 30)); d0 = shift(q0)
    out["no_mix"] = {"same3": band(of(d0, m)), "others": band(of(d0, ~m)), "corr": band(rank_corr(q0)), "others_up_by_mix": band(of(d, ~m) - of(d0, ~m)), "same3_up_by_mix": band(of(d, m) - of(d0, m))}
    # 2つの時期の開きごと。別の時期だけの場所だったら入る番（ほかの29か所のうち、より古い場所の数＋1）との間に並んだ割合も数える
    gap = np.abs(F["t"] - t2); no = np.arange(1, SITES + 1); no2 = (F["t"][:, None, :] < t2[:, :, None]).sum(2) + 1 - (F["t"] < t2)
    inside = (q >= np.minimum(no, no2)) & (q <= np.maximum(no, no2)); out["by_gap"] = []
    for lo, hi in GAPS:
        s = m & (gap >= lo) & (gap < hi)
        out["by_gap"].append({"from": lo, "to": min(hi, 100), "shift": list(boot_band(ratio, (d * s).sum(1), s.sum(1))), "share_pct": float(100 * s.sum() / m.sum()),
                              "between_pct": list(boot_band(lambda x, y: 100 * x / y, (inside & s).sum(1), s.sum(1)))})
    s = m & (gap >= 20); out["between_gap20_pct"] = list(boot_band(lambda x, y: 100 * x / y, (inside & s).sum(1), s.sum(1)))
    for n in (10, 100, 300):
        line(f"出た数{n}個", n)
    for k in (1, 6):
        line(f"まざった場所が{k}か所", k=k)
    for a in (.2, .8):
        line(f"別の時期の物が{round(10 * a)}割", part=a)
    for L in (18., 60.):
        line(f"型のはやる長さ{int(L)}年", length=L)
    for nm, c0 in SETS:
        line(nm, center=c0)
    out["ways"] = rows; out["remake"] = []
    for r in REMAKE:
        G = make_field(309300 + r); mm, tt, p = mixed(NO * 100 + r, G); qq = arrange(G, draw_types(G, p, 30)); a, b = pair(shift(qq), mm), pair(middle_shift(G, qq, mm, tt), mm)
        out["remake"].append({"seed": 309300 + r, "scene_seed": NO * 100 + r, "mixed": a["mixed"][0], "others": a["others"][0], "times": a["times"][0], "middle_mixed": b["mixed"][0], "middle_times": b["times"][0]})
    out["remake_range"] = {k: [min(r[k] for r in out["remake"]), max(r[k] for r in out["remake"])] for k in ("mixed", "others", "times", "middle_mixed", "middle_times")}

    (RES / "a3095_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "ways.csv", [{"way": r["way"], **flat("mixed", r["mixed"]), **flat("others", r["others"]), **flat("times", r["times"]),
                                  **flat("middle_mixed", r["middle"]["mixed"]), **flat("middle_times", r["middle"]["times"])} for r in rows])
    write_csv(RES / "by_gap.csv", [{"from": r["from"], "to": r["to"], **flat("shift", r["shift"]), **flat("between_pct", r["between_pct"]), "share_pct": r["share_pct"]} for r in out["by_gap"]])
    e = middle_shift(F, q, m, t2)
    write_csv(DATA / "shift_by_run.csv", [{"run": i + 1, "mixed": float(a), "others": float(b), "middle_mixed": float(c), "middle_others": float(f)} for i, (a, b, c, f) in enumerate(zip(of(d, m), of(d, ~m), of(e, m), of(e, ~m)))])

    def two(ax, x, r, top, lab):
        for dx, k, c, nm in ((-.2, "mixed", ORANGE, "2つの時期がまざった場所"), (.2, "others", BLUE, "ほかの場所")):
            ax.bar(x + dx, r[k][0], width=.38, color=c, label=nm if lab else None); ax.plot([x + dx] * 2, r[k][1:], color=INK, lw=1.2); ax.text(x + dx, r[k][2] + .1, num(r[k][0], 2), ha="center", fontsize=9.5)
        ax.text(x, max(r["mixed"][2], r["others"][2]) + .65, num(r["times"][0], 2) + "倍", ha="center", fontsize=11, weight="bold"); ax.set_ylim(0, top)
    # 図1：何を本当の年と見るか
    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    two(ax, 0, rows[0], 8.6, True); two(ax, 1, rows[0]["middle"], 8.6, False)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["もとの年を本当と見る", "2つの時期の真ん中の年を本当と見る"]); ax.set_xlim(-.7, 1.7); ax.set_ylabel("1か所あたりのずれ（番）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("どの年を本当と見るかで、2倍あまりが1.1倍ほどに縮む")
    save(fig, "a3095_which_year.png", SRC + "30か所のうち3か所、各30個、5,000回の平均。黒い細い線は95%の幅")
    # 図2：2つの時期の開き
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for i, r in enumerate(out["by_gap"]):
        ax.bar(i, r["shift"][0], width=.6, color=ORANGE, label="2つの時期がまざった場所" if i == 0 else None); ax.plot([i, i], r["shift"][1:], color=INK, lw=1.2); ax.text(i, r["shift"][2] + .15, num(r["shift"][0], 2), ha="center", fontsize=10)
    ax.axhline(rows[0]["others"][0], color=BLUE, lw=2, label="ほかの場所の平均（" + num(rows[0]["others"][0], 2) + "番）")
    ax.set_xticks(range(4)); ax.set_xticklabels(["20年未満", "20〜40年", "40〜60年", "60年以上"]); ax.set_ylim(0, 12.5); ax.set_xlabel("2つの時期の開き"); ax.set_ylabel("1か所あたりのずれ（番）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("2つの時期が離れているほど、もとの年の順からずれる")
    save(fig, "a3095_by_gap.png", SRC + "もとの年の順と比べたずれ。5,000回。黒い細い線は95%の幅")
    # 図3：出た数
    fig, ax = plt.subplots(figsize=(8.6, 4.7)); R = {r["way"]: r for r in rows}
    for i, k in enumerate(("出た数10個", "主な場", "出た数100個", "出た数300個")):
        two(ax, i, R[k], 9.6, i == 0)
    ax.set_xticks(range(4)); ax.set_xticklabels(["10個", "30個", "100個", "300個"]); ax.set_xlabel("1か所で出た数"); ax.set_ylabel("1か所あたりのずれ（番）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("もとの年と比べると、数を増やしてもまざった場所は5番ほど残る")
    save(fig, "a3095_by_finds.png", SRC + "もとの年の順と比べたずれ。5,000回の平均。黒い細い線は95%の幅")


if __name__ == "__main__":
    main()
