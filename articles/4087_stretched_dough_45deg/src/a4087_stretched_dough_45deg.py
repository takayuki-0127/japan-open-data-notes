"""記事4087：縦にのびた生地を45度ずつ8つに切ったときの最大÷最小を、切り始める向きごとに数える"""
import csv, json
from common import *

NO = 4087
SOURCE = "出典：作成者が置いた架空のデータ（記事4087）"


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


STRETCH = (1.1, 1.2, 1.3)


def slices(z, tall, start, blur, n=8):
    """縦が横の tall 倍の生地の切れの角（円に縮めて測る。広さはこの角に比例する）。始めの向き start は度（0＝1本目が横の軸）"""
    th = line_angles(z, n, blur) + np.asarray(start) * DEG
    w = np.sort(np.arctan2(np.sin(th), tall * np.cos(th)) % math.pi, 1)
    return np.concatenate([np.diff(w, axis=1), w[:, :1] + math.pi - w[:, -1:]], 1)


def times(z, tall, start, blur, n=8):
    return ratio(slices(z, tall, start, blur, n))


def exact(tall, start, n=8):
    return float(times(np.zeros((1, 12)), tall, start, 0, n)[0])


def triangles_check(z, doughs=60, parts=1500):
    """別の作り：中心からふちまでを細い三角形に刻んで広さを足す（縮めない）。最大÷最小の差のいちばん大きい所"""
    gap = 0.0
    for i in range(doughs):
        tall, start = STRETCH[i % 3], (0, 22.5)[i // 3 % 2]
        a = sorted(((j * 45 + 3 * float(z[i, j]) + start) * DEG) % math.pi for j in range(4)); a.append(a[0] + math.pi); size = []
        for s in range(4):
            h = (a[s + 1] - a[s]) / parts
            size.append(sum(h / 2 / (math.cos(a[s] + (q + .5) * h) ** 2 + (math.sin(a[s] + (q + .5) * h) / tall) ** 2) for q in range(parts)))
        gap = max(gap, abs(max(size) / min(size) - times(z[i:i + 1], tall, start, 3)[0]))
    return gap


def main():
    res = {"field_check": checked_field()}
    z = gen(1).standard_normal((RUNS, 12)); turn = gen(2).random((RUNS, 1)) * 180
    res["triangles_check_gap"] = triangles_check(z)
    big = gen(9).standard_normal((200000, 4)); rows, tab = [], {}
    for v in (1.0,) + STRETCH + (1.5,):
        for st in (0, 22.5):
            t = {"blur0": exact(v, st)}; r = [v, st, t["blur0"]]
            for b in (3, 5):
                t[f"blur{b}"] = middle(times(z, v, st, b)); t[f"blur{b}_200000"] = middle(times(big, v, st, b)); r += [t[f"blur{b}"][0], t[f"blur{b}_200000"][0]]
            tab[f"{v}_{st}"] = t; rows.append(r)
    res["table"] = tab
    write_csv(RES / "stretch_and_start.csv", ["のび_倍", "始めの向き_度", "ぶれ0（式）", "ぶれ3度_20000枚", "ぶれ3度_20万枚", "ぶれ5度_20000枚", "ぶれ5度_20万枚"], rows)
    rem = []
    for j in range(1, 6):
        q = remake(j).standard_normal((RUNS, 12)); rem.append([np.median(times(q, v, st, b)) for b in (3, 5) for v in STRETCH for st in (0, 22.5)])
    res["remakes"] = dict(zip([f"blur{b}_{v}_{st}" for b in (3, 5) for v in STRETCH for st in (0, 22.5)], low_high(rem)))
    more = {}
    for b in (3, 5):
        for v in STRETCH: more[f"blur{b}_{v}"] = {"wider_from_22.5_%": share(times(big, v, 22.5, b) > times(big, v, 0, b)),
                                                  "gap_10_seeds": [np.median(times(q, v, 22.5, b)) - np.median(times(q, v, 0, b)) for q in (remake(j).standard_normal((RUNS, 4)) for j in range(1, 11))]}
    # のび1.1倍の向きを、200万枚（2万枚ずつ100組）で確かめる
    g = gen(10); keep = {(b, v): [] for b in (3, 5) for v in STRETCH}; won = {k: 0.0 for k in keep}
    for _ in range(100):
        q = g.standard_normal((RUNS, 4))
        for b, v in keep:
            x, y = times(q, v, 0, b), times(q, v, 22.5, b); keep[b, v].append([np.median(x), np.median(y)]); won[b, v] += (y > x).mean()
    for (b, v), w in keep.items():
        w = np.array(w); d = w[:, 1] - w[:, 0]; more[f"blur{b}_{v}"]["runs_2000000"] = {"gap_mean": [d.mean(), half_width(d)], "groups_of_100_with_22.5_larger": int((d > 0).sum()), "middle_0": w[:, 0].mean(), "middle_22.5": w[:, 1].mean(), "wider_from_22.5_%": won[b, v]}
    res["start_22.5_against_0"] = more

    sweep = [[s, *[exact(v, s) for v in STRETCH], *[np.median(times(z, v, s, 3)) for v in STRETCH]] for s in np.arange(0, 45.1, 2.5)]
    write_csv(DATA / "by_start.csv", ["始めの向き_度"] + [f"のび{v}倍_ぶれ{b}" for b in ("0（式）", "3度") for v in STRETCH], sweep)
    fine = {v: [exact(v, s) for s in np.arange(0, 45, .5)] for v in STRETCH}
    res["blur0_every_half_degree"] = {str(v): {"min": min(f), "min_at": float(np.argmin(f) / 2), "max": max(f), "max_at": float(np.argmax(f) / 2)} for v, f in fine.items()}
    res["random_start"] = {f"{v}_blur{b}": middle(times(z, v, turn, b))[0] for v in STRETCH for b in (0, 3, 5)}
    shrink = []
    for b in (0, .25, .5, 1, 1.5, 2, 3, 4, 5):
        r = [b]
        for v in STRETCH: x, y = np.median(times(big, v, 0, b)), np.median(times(big, v, 22.5, b)); r += [x, y, y - x]
        shrink.append(r)
    write_csv(RES / "gap_by_blur.csv", ["ぶれ_度"] + [f"のび{v}倍_{n}" for v in STRETCH for n in ("0度", "22.5度", "差")], shrink); res["gap_by_blur"] = {str(r[0]): r[1:] for r in shrink}
    other = [[f"{n}切れ", exact(1.2, 0, n), exact(1.2, 180 / n, n), np.median(times(z, 1.2, 0, 3, n)), np.median(times(z, 1.2, 180 / n, 3, n))] for n in (4, 6, 8, 12)]
    write_csv(RES / "other_counts.csv", ["切れの数（のび1.2倍）", "1本目が軸_ぶれ0（式）", "軸が2本の線のまん中_ぶれ0（式）", "1本目が軸_ぶれ3度", "軸が2本の線のまん中_ぶれ3度"], other); res["other_counts_1.2"] = {r[0]: r[1:] for r in other}
    (RES / "a4087_main.json").write_text(json.dumps(tidy(res), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # 図1：ぶれ0の2つの切り始め
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 5.8)); g = np.linspace(0, 2 * math.pi, 400); pic = []
    for ax, st, col in ((axs[0], 0, BLUE), (axs[1], 22.5, ORANGE)):
        th = np.append(np.arange(8) * 45 + st, 360 + st) * DEG; w = np.arctan2(np.sin(th), 1.2 * np.cos(th)); d = np.diff(np.unwrap(w)); pct = d / (2 * math.pi) * 800
        for t, e, v in zip(w, d, pct):
            q = np.linspace(t, t + e, 50); ax.fill(np.append(0, np.cos(q)), np.append(0, 1.2 * np.sin(q)), color=col, alpha=min(max((v - 60) / 75, .1), .85), lw=0)
            m = t + e / 2; ax.text(.68 * math.cos(m), .68 * 1.2 * math.sin(m), f"{round_half_up(v, 0):.0f}", ha="center", va="center", fontsize=12); ax.plot([0, math.cos(t)], [0, 1.2 * math.sin(t)], color=INK, lw=1.2)
        ax.plot(np.cos(g), 1.2 * np.sin(g), color=INK, lw=1.2); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(f"始め{st}度：最大÷最小 {round_half_up(pct.max() / pct.min(), 2):.2f}倍", fontsize=12); pic.append(pct)
    fig.suptitle("縦が横の1.2倍の生地を、ぶれなしで45度ずつ切る（数字は平均を100とした広さ）", fontsize=13, y=.97)
    save(fig, "a4087_two_starts.png", SOURCE + "。ぶれ0の式の値", y=0.06)
    write_csv(DATA / "two_starts.csv", ["切れ", "始め0度_平均を100", "始め22.5度_平均を100"], [[i + 1, pic[0][i], pic[1][i]] for i in range(8)])

    # 図2：ぶれとともに向きの差が縮む
    c = np.array(shrink, float); fig, axs = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True)
    for i, (ax, v) in enumerate(zip(axs, STRETCH)):
        ax.plot(c[:, 0], c[:, 1 + 3 * i], "o-", color=BLUE, label="始め0度"); ax.plot(c[:, 0], c[:, 2 + 3 * i], "s-", color=ORANGE, label="始め22.5度"); ax.set_title(f"縦が横の{v}倍", fontsize=12); ax.set_xlabel("1本の向きのぶれ（度）"); ax.set_xticks(range(6)); ax.grid(axis="y", color="#e6e6e3", lw=.7)
    axs[0].set_ylabel("最大÷最小（倍、真ん中の値）"); axs[0].set_ylim(1, 1.9); axs[0].legend(frameon=False, loc="upper left")
    fig.suptitle("切り始める向きの差は、ぶれが大きいほど縮む（8切れ）", fontsize=13, y=1.02); fig.tight_layout()
    save(fig, "a4087_gap_by_blur.png", SOURCE + "。ぶれごとに20万枚（ぶれ0は式の値）。縦の軸は1倍（どの切れも同じ）から")

    # 図3：始めの向きを回す（のび1.2倍）
    s = np.array(sweep, float); fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.plot(s[:, 0], s[:, 2], ":", color=INK, lw=2, label="ぶれ0（式）"); ax.plot(s[:, 0], s[:, 5], "o-", color=LIGHT, mec=BLUE, label="ぶれ3度")
    ax.set_xlabel("切り始める向き（度。0度＝1本目が横の軸）"); ax.set_ylabel("最大÷最小（倍、真ん中の値）"); ax.set_ylim(1, 1.6); ax.set_xticks(np.arange(0, 46, 7.5)); ax.legend(frameon=False, loc="lower center", ncol=2)
    ax.set_title("縦が横の1.2倍：式では向きで動くが、ぶれ3度ではほぼ平ら")
    save(fig, "a4087_by_start.png", SOURCE + "。向きごとに20,000枚。縦の軸は1倍から")


if __name__ == "__main__":
    main()
