"""記事4085：厚みに片寄りがある生地で、1切れの量のばらつきが、向きのぶれだけのときの何倍になるかを数える"""
import csv, json
from common import *

NO = 4085
SOURCE = "出典：作成者が置いた架空のデータ（記事4085）"


def gen(part=1):
    return np.random.default_rng([NO, part])


def remake(j):
    """作り直しの種（j は1から）"""
    return np.random.default_rng([NO * 100 + j, 1])


def tidy(v, nd=4):
    """表・json に書く前に、小数4桁へ四捨五入する"""
    if isinstance(v, dict): return {str(k): tidy(x, nd) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)): return [tidy(x, nd) for x in v]
    if isinstance(v, (bool, np.bool_)): return bool(v)
    if isinstance(v, (int, np.integer)): return int(v)
    if isinstance(v, (float, np.floating)): return round_half_up(v, nd)
    return v


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([tidy(list(r)) for r in rows])
    with open(path, encoding="utf-8") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def checked_field():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def share(hits):
    """当てはまった割合（%）と±"""
    return [float(np.mean(hits)) * 100, half_width(hits) * 100]


def low_high(rows):
    """作り直しの、いちばん小さい値といちばん大きい値"""
    a = np.array(rows, float)
    return [[float(x), float(y)] for x, y in zip(a.min(0), a.max(0))]


def amounts(z, turn, blur, lean, n=8):
    """1切れの量（向きの順、回数×切れの数）。turn はいちばん厚い向きに対する始めの線の向き"""
    th = both_ways(line_angles(z, n, blur))
    d = np.diff(np.concatenate([th, th[:, :1] + 2 * math.pi], 1), axis=1)
    return sector(th + turn, d, lean)


def sector(start, d, lean):
    """中心から広がる切れの量。厚みは 1＋lean×（厚い向きへの離れ÷半径）"""
    return R * R / 2 * d + lean / R * R ** 3 / 3 * (np.sin(start + d) - np.sin(start))


def spoke_amounts(k, turn, blur, lean):
    """中心からふちへ1本ずつ切ったとき"""
    a = np.sort(np.arange(8) * math.pi / 4 + blur * DEG * k, 1)
    return sector(a + turn, np.diff(np.concatenate([a, a[:, :1] + 2 * math.pi], 1), axis=1), lean)


def spread(m):
    """1枚ごとの 標準偏差÷平均（%）"""
    return m.std(1) / m.mean(1) * 100


def two_ways_to_share(z, turn, blur, lean=0.2):
    """4人に2切れずつ：向かい合う2切れ・となりどうしの2切れの、1人分のばらつき（%）"""
    m = amounts(z, turn, blur, lean)
    return spread(m[:, :4] + m[:, 4:]), spread(m[:, ::2] + m[:, 1::2])


def draw(g, runs=RUNS):
    return g.standard_normal((runs, 12)), g.random((runs, 1)) * math.pi


def strips_check(z, turn, doughs=100, parts=9000):
    """別の作り：1周を細い帯に刻んで、1枚ずつ足す。量の差のいちばん大きい所（平均の切れに対する%）"""
    gap = 0.0
    for i in range(doughs):
        th = sorted(float(a) % math.pi for a in line_angles(z[i:i + 1], 8, 5)[0]); edges = th + [a + math.pi for a in th]
        w = 2 * math.pi / parts; box = [0.0] * 8
        lines = sorted(edges)
        for s in range(8):
            a, b = lines[s], lines[s + 1] if s < 7 else lines[0] + 2 * math.pi
            q = max(int((b - a) / w), 1); h = (b - a) / q
            box[s] = sum((R * R / 2 + 0.2 * R * R / 3 * math.cos(a + (j + .5) * h + float(turn[i, 0]))) * h for j in range(q))
        gap = max(gap, max(abs(p - q) for p, q in zip(box, amounts(z[i:i + 1], turn[i:i + 1], 5, .2)[0])))
    return gap / (DOUGH / 8) * 100


def main():
    res = {"field_check": checked_field()}
    z = gen(1).standard_normal((RUNS, 12)); turn = gen(2).random((RUNS, 1)) * math.pi
    # 端から端までの直線の広い作り（共通の場）と、中心から広がる切れの式が同じことを見る
    a = np.sort(cut_by_lines(line_angles(z, 8) + turn, 0.0, .2)[2], 1)[:, -8:]
    res["two_formulas_gap"] = float(np.abs(a - np.sort(amounts(z, turn, 5, .2), 1)).max())
    res["strips_check_gap_%"] = strips_check(z, turn)

    rows, table = [], {}
    for lean in (0, .1, .2, .3):
        for b in (0, 3, 5):
            m = amounts(z, turn, b, lean); s = spread(m); t = {"mean": s.mean(), "half_width": half_width(s), "root_mean_square": math.sqrt((s ** 2).mean()), "ratio_middle": middle(ratio(m))}
            if b:
                s0 = spread(amounts(z, turn, b, 0)); t["times_mean"] = s.mean() / s0.mean(); t["times_rms"] = math.sqrt((s ** 2).mean() / (s0 ** 2).mean()); t["larger_doughs_%"] = share(s > s0)
            table[f"lean{lean}_blur{b}"] = t; rows.append([lean, b, t["mean"], t["half_width"], t.get("times_mean", ""), t["root_mean_square"], t.get("times_rms", ""), t["ratio_middle"][0]])
    res["table"] = table
    write_csv(RES / "lean_and_blur.csv", ["厚みの差", "ぶれ_度", "ばらつきの平均_%", "平均の±", "厚みが同じときの何倍か（平均）", "2乗して平均した根_%", "何倍か（2乗して平均した根）", "最大÷最小の真ん中の値"], rows)

    def main_values(z, turn):
        o = []
        for b in (3, 5):
            u, v = spread(amounts(z, turn, b, 0)), spread(amounts(z, turn, b, .2)); o += [u.mean(), v.mean(), v.mean() / u.mean(), math.sqrt((v ** 2).mean() / (u ** 2).mean())]
        return o
    names = [f"{k}_blur{b}" for b in (3, 5) for k in ("same", "lean0.2", "times_mean", "times_rms")]
    re = [main_values(*draw(remake(j))) for j in range(1, 6)]
    res["remakes"] = dict(zip(names, low_high(re)))
    zb, tb = draw(gen(9), 200000)
    res["runs_200000"] = dict(zip(names, main_values(zb, tb)))
    line = .2 * 2 / 3 * math.sin(math.pi / 8) / (math.pi / 8) / math.sqrt(2) * 100
    res["formula"] = {"lean_only_%": line, **{f"blur{b}": {"blur_only_%": math.sqrt(2) * b / 45 * 100, "both_%": math.hypot(math.sqrt(2) * b / 45 * 100, line), "times": math.hypot(1, line / (math.sqrt(2) * b / 45 * 100))} for b in (3, 5)}}

    # 決まりを変える
    k = gen(3).standard_normal((RUNS, 8)); var = []
    def add(name, f):
        v = [x for b in (3, 5) for x in f(b)]; var.append([name, v[0], v[1], v[1] / v[0], v[2], v[3], v[3] / v[2]])
    for n in (4, 8, 12): add(f"{n}切れ", lambda b: [spread(amounts(z, turn, b, q, n)).mean() for q in (0, .2)])
    add("中心から1本ずつ切る8切れ", lambda b: [spread(spoke_amounts(k, turn, b, q)).mean() for q in (0, .2)])
    write_csv(RES / "variants.csv", ["切り方", "ぶれ3度_厚みが同じ_%", "ぶれ3度_2割_%", "ぶれ3度_倍率", "ぶれ5度_厚みが同じ_%", "ぶれ5度_2割_%", "ぶれ5度_倍率"], var)
    res["variants"] = {v[0]: v[1:] for v in var}
    first = []
    for st in (0, 22.5): first.append([st, *[middle(ratio(amounts(z, st * DEG, b, .2)))[0] for b in (0, 3, 5)]])
    write_csv(RES / "first_line_direction.csv", ["いちばん厚い向きから始めの線まで_度", "ぶれ0", "ぶれ3度", "ぶれ5度"], first); res["first_line_ratio_middle"] = {str(v[0]): v[1:] for v in first}

    # 4人に2切れずつ
    pairs = {}
    for b in (3, 5):
        u, v = two_ways_to_share(z, turn, b); pairs[f"blur{b}"] = {"opposite": [u.mean(), half_width(u)], "neighbours": [v.mean(), half_width(v)], "gap_neighbours_minus_opposite": [(v - u).mean(), half_width(v - u)], "neighbours_smaller_%": share(v < u)}
        q = [[x.mean() for x in two_ways_to_share(*draw(remake(j)), b)] for j in range(1, 11)]
        pairs[f"blur{b}"].update(remakes=dict(zip(("opposite", "neighbours"), low_high(q[:5]))), gap_10_seeds=[y - x for x, y in q])
        x, y = two_ways_to_share(zb, tb, b); pairs[f"blur{b}"]["runs_200000"] = [x.mean(), y.mean()]
    res["share_two_each"] = pairs
    cur = []
    for b in np.arange(1, 7.01, .5):
        u, v = two_ways_to_share(z, turn, b); cur.append([b, u.mean(), v.mean(), (v - u).mean(), half_width(v - u)])
    write_csv(DATA / "share_two_each_by_blur.csv", ["ぶれ_度", "向かい合う2切れ_%", "となりどうしの2切れ_%", "となりどうし−向かい合う", "差の±"], cur)
    fine = [[b, *[x.mean() for x in two_ways_to_share(zb, tb, b)]] for b in (3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8)]
    write_csv(DATA / "share_two_each_crossing.csv", ["ぶれ_度", "向かい合う2切れ_%", "となりどうしの2切れ_%"], fine)
    by_lean = [[q, *[x.mean() for b in (3, 5) for x in two_ways_to_share(z, turn, b, q)]] for q in (0, .1, .2, .3)]
    write_csv(RES / "share_two_each_by_lean.csv", ["厚みの差", "ぶれ3度_向かい合う_%", "ぶれ3度_となりどうし_%", "ぶれ5度_向かい合う_%", "ぶれ5度_となりどうし_%"], by_lean)
    res["share_two_each_by_lean"] = {str(v[0]): v[1:] for v in by_lean}

    # 図1：同じ切り方で、厚みが同じ生地と片側が厚い生地
    s0, s1 = spread(amounts(z, turn, 5, 0)), spread(amounts(z, turn, 5, .2))
    i = int(np.argmin(np.abs(s0 / s0.mean() - 1) + np.abs(s1 / s1.mean() - 1)))
    th = both_ways(line_angles(z, 8))[i] + turn[i, 0]; d = np.diff(np.append(th, th[0] + 2 * math.pi))
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.4)); out = []
    for ax, lean, col, name in ((axs[0], 0, BLUE, "厚みが同じ"), (axs[1], .2, PURPLE, "右の端が2割厚く、左の端が2割薄い")):
        q = sector(th, d, lean) / (DOUGH / 8) * 100
        for t, w, v in zip(th, d, q):
            g = np.linspace(t, t + w, 60); ax.fill(np.append(0, R * np.cos(g)), np.append(0, R * np.sin(g)), color=col, alpha=min(max((v - 45) / 110, .08), .85), lw=0)
            ax.plot([0, R * math.cos(t)], [0, R * math.sin(t)], color=INK, lw=1.2); ax.text(8 * math.cos(t + w / 2), 8 * math.sin(t + w / 2), f"{round_half_up(v, 0):.0f}", ha="center", va="center", fontsize=12)
        g = np.linspace(0, 2 * math.pi, 400); ax.plot(R * np.cos(g), R * np.sin(g), color=INK, lw=1.2); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(f"{name}\nばらつき {round_half_up(q.std(), 1):.1f}%", fontsize=12); out.append(q)
    fig.suptitle("同じ切り方でも、厚みに片寄りがあると量はさらに開く（数字は平均を100とした量）", fontsize=13, y=.97)
    save(fig, "a4085_one_dough.png", SOURCE + "。ぶれ5度。2つのばらつきが、どちらも平均に近い1枚を選んだ", y=0.09)
    write_csv(DATA / "one_dough.csv", ["切れ", "始めの向き_度", "角_度", "厚みが同じ_平均を100", "片側が厚い_平均を100"], [[j + 1, th[j] / DEG % 360, d[j] / DEG, out[0][j], out[1][j]] for j in range(8)])

    # 図2：ばらつきの棒
    fig, ax = plt.subplots(figsize=(8.4, 5)); big = res["runs_200000"]
    for x, b in enumerate((3, 5)):
        for dx, key, col, lab in ((-.2, "same", BLUE, "厚みが同じ（向きのぶれだけ）"), (.2, "lean0.2", PURPLE, "片側が2割厚く、反対側が2割薄い")):
            v = big[f"{key}_blur{b}"]; ax.bar(x + dx, v, .36, color=col, label=lab if x == 0 else None); ax.text(x + dx, v - .35, f"{round_half_up(v, 1):.1f}%", ha="center", va="top", color="white", fontsize=12)
        ax.text(x + .2, 1.0, f"約{round_half_up(big[f'times_mean_blur{b}'], 1):.1f}倍", ha="center", color="white", fontsize=12)
    ax.axhline(line, color=INK, ls=":", lw=1.4); ax.text(1.47, line + .25, "厚みの差だけ\n（ぶれ0の式）9.2%", fontsize=9, ha="left", va="bottom")
    ax.set_xticks([0, 1], ["ぶれ3度", "ぶれ5度"]); ax.set_xlim(-.55, 1.85); ax.set_ylim(0, 21.5); ax.set_ylabel("1切れの量のばらつき（標準偏差÷平均、%）")
    ax.set_title("ぶれが小さいほど、厚みの差が目立つ（8切れ）"); ax.legend(frameon=False, loc="upper left", fontsize=10)
    save(fig, "a4085_spread_bars.png", SOURCE + "。20万枚の平均")

    # 図3：4人に2切れずつ
    c = np.array(cur); fig, ax = plt.subplots(figsize=(8.4, 5))
    ax.plot(c[:, 0], c[:, 1], "o-", color=BLUE, label="向かい合う2切れを1人に"); ax.plot(c[:, 0], c[:, 2], "s-", color=ORANGE, label="となりどうしの2切れを1人に")
    for b in (3, 5): ax.plot([b, b], [0, 15.5], color=GRAY, lw=.8, ls="--", zorder=0)
    ax.set_xlabel("1本の向きのぶれ（度）"); ax.set_ylabel("1人分の量のばらつき（標準偏差÷平均、%）"); ax.set_ylim(0, 22); ax.set_xticks(range(1, 8)); ax.legend(frameon=False, loc="upper left")
    ax.set_title("4人に2切れずつ：ぶれ3度と5度で、そろう配り方が入れかわる\n（片側が2割厚く、反対側が2割薄い生地）")
    save(fig, "a4085_two_each.png", SOURCE + "。ぶれごとに20,000枚の平均")
    (RES / "a4085_main.json").write_text(json.dumps(tidy(res), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
