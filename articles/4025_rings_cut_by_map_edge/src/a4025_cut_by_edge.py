"""4025 縦横100mの区切りの中だけを描くと、残る線が区切りの外にも続く輪は何%か"""
import csv, json
from common import *

NO = 4025
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}、場の乱数の種 {FIELD_SEED}）"
r4 = lambda v: round_half_up(v, 4)


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, newline="", encoding="utf-8") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def ratio(a, b):
    """合わせた割合（和÷和、%）・幅の下・幅の上・原ごとの割合の平均"""
    a, b = np.asarray(a, float), np.asarray(b, float); q = a.sum() / b.sum()
    h = 1.96 * (a - q * b).std(ddof=1) / np.sqrt(len(a)) / b.mean()
    return [r4(100 * v) for v in (q, q - h, q + h, (a[b > 0] / b[b > 0]).mean())]


def boxes(p, r, who, start, width, g):
    """弧を1辺 g（m）の区切りの線で切る。弧ごとに、線のある区切りの集まりと、切ったあとの線の本数を返す"""
    out = []
    lo, hi = np.floor((p[:len(r)] - r[:, None]) / g), np.floor((p[:len(r)] + r[:, None]) / g); still = (lo == hi).all(1)
    for i, s, w in zip(who, start, width):
        if still[i]: out.append((i, {(int(lo[i, 0]), int(lo[i, 1]))}, 1)); continue          # 円が区切りの線に届かない輪
        cut = [0.0, w]
        for ax in (0, 1):
            for m in np.arange(np.ceil((p[i, ax] - r[i]) / g), np.floor((p[i, ax] + r[i]) / g) + 1):
                c = np.clip((m * g - p[i, ax]) / r[i], -1, 1)
                two = (np.arccos(c), -np.arccos(c)) if ax == 0 else (np.arcsin(c), np.pi - np.arcsin(c))
                cut += [a for a in ((t - s) % TURN for t in two) if a < w]
        cut = np.unique(cut); mid = (s + (cut[1:] + cut[:-1]) / 2)[np.diff(cut) * r[i] > 1e-9]
        box = np.floor((p[i, 0] + r[i] * np.cos(mid)) / g).astype(int), np.floor((p[i, 1] + r[i] * np.sin(mid)) / g).astype(int)
        out.append((i, set(zip(*(b.tolist() for b in box))), max(len(mid) - (w >= TURN and len(mid) > 1), 1)))
    return out


def one(born, place, year, g, speed, wide, vanish=True):
    """1つの原：外に続く輪・描いた輪・同じ切れはしが外へ続く輪・中心が外の輪・残る輪・切れはし・切ったあとの切れはし（どれも区切り全部で足した数）"""
    if vanish:
        r, who, start, width = arcs(born, place, year, speed, wide)
    else:
        r = speed * (year - born[born < year]); who = np.arange(len(r)); start = np.zeros(len(r)); width = np.full(len(r), TURN)
    ring, direct, n_cut = {}, {}, 0
    for i, box, n in boxes(place, r, who, start, width, g):
        ring.setdefault(i, set()).update(box); n_cut += n
        if len(box) > 1: direct.setdefault(i, set()).update(box)
    n = np.array([len(v) for v in ring.values()], int)
    away = sum((int(place[i, 0] // g), int(place[i, 1] // g)) not in v for i, v in ring.items())
    return (n * (n > 1)).sum(), n.sum(), sum(len(v) for v in direct.values()), n.sum() - len(n) + away, len(n), len(who), n_cut


def many(year, g=100.0, fields=1000, seed=FIELD_SEED, wide=WIDE, rate=RATE, speed=SPEED, vanish=True):
    return np.array([one(*make_field(seed, k, rate, wide=wide), year, g, speed, wide, vanish) for k in range(fields)], float)


def by_points(year, fields=100, n_dir=720):
    """別の数え方：線を0.5度おきの点にして、点のある区切りを数える"""
    a = b = 0; th = (np.arange(n_dir) + 0.5) * TURN / n_dir
    for k in range(fields):
        f = make_field(FIELD_SEED, k); ok, r = on_grid(*f, year, n_dir)
        for i in np.flatnonzero(ok.any(1)):
            x, y = f[1][i, 0] + r[i] * np.cos(th[ok[i]]), f[1][i, 1] + r[i] * np.sin(th[ok[i]])
            z = len(set(zip(np.floor(x / 100).tolist(), np.floor(y / 100).tolist()))); b += z; a += z * (z > 1)
    return r4(100 * a / b)


def main():
    got = rounded(field_check()); out = {}; years = list(range(10, 91, 5)); rows = []
    X = {T: many(T) for T in years}
    for T in years:
        m = X[T].mean(0)
        out[T] = {"外に続く輪（%。幅の下・上・原ごとの平均）": ratio(X[T][:, 0], X[T][:, 1]), "描いた輪": r4(m[1]), "外に続く輪の数": r4(m[0]), "同じ切れはしが外へ続く輪（%）": ratio(X[T][:, 2], X[T][:, 1]),
                  "中心が区切りの外の輪（%）": r4(100 * m[3] / m[1]), "残る輪（同じ輪は1つ）": r4(m[4]), "切れはし": r4(m[5]), "区切りの線でも切った切れはし": r4(m[6])}
    rough = [T for T in years if T % 15 == 0]
    calm = {T: ratio(*many(T, vanish=False)[:, :2].T) for T in rough}
    fast = {T: ratio(*many(T, speed=0.4, fields=500)[:, :2].T) for T in rough[:-1]}        # 90年目は、残る輪がほとんどないので出さない
    for T in years: rows.append([T, *out[T]["外に続く輪（%。幅の下・上・原ごとの平均）"], out[T]["描いた輪"], out[T]["外に続く輪の数"], calm[T][0] if T in calm else "", fast[T][0] if T in fast else ""])
    again = {T: [ratio(*many(T, seed=NO * 100 + i, fields=500)[:, :2].T)[0] for i in range(1, 6)] for T in (30, 60)}
    more = {60: ratio(*np.concatenate([many(60, seed=NO * 100 + i, fields=500)[:, :2] for i in range(11, 21)]).T)}
    kinds = {"主な場": dict(fields=1000), "区切りを縦横50mに": dict(g=50.0), "生まれる数を1年に0.5つに": dict(rate=0.5), "生まれる数を1年に2つに": dict(rate=2.0),
             "速さを1年に10cmに": dict(speed=0.1), "速さを1年に40cmに": dict(speed=0.4), "縦横200mの原の中の100mの区切り": dict(wide=200.0, fields=250), "縦横200mの原を200mの区切り1つで描く": dict(wide=200.0, g=200.0, fields=250)}
    V = {a: {T: many(T, **{"fields": 500, **kw}) for T in (30, 60)} for a, kw in kinds.items()}
    var = {a: {T: ratio(x[:, 0], x[:, 1]) for T, x in v.items()} for a, v in V.items()}
    small, wide = V["縦横200mの原の中の100mの区切り"], V["縦横200mの原を200mの区切り1つで描く"]
    join = {T: {"100mの地図4枚の輪を足した数": r4(small[T][:, 1].mean()), "つないだ1枚に描いた輪": r4(wide[T][:, 1].mean()), "何倍か": r4(small[T][:, 1].sum() / wide[T][:, 1].sum()),
                "外に続く（4枚・1枚、%）": [var["縦横200mの原の中の100mの区切り"][T][0], var["縦横200mの原を200mの区切り1つで描く"][T][0]]} for T in (30, 60)}
    points = {T: {"0.5度おきの点": by_points(T), "もとの作り": ratio(*X[T][:100, :2].T)[0]} for T in (30, 60)}
    json.dump({"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "fields": 1000, "by_year": out, "no_vanish": calm, "speed_40cm": fast,
               "again_500_fields": again, "again_range": {T: [min(v), max(v)] for T, v in again.items()}, "other_5000_fields": more, "variants": var, "joined_maps": join, "by_points_100_fields": points},
              open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_year.csv", ["年", "外に続く輪（%）", "幅の下", "幅の上", "原ごとの割合の平均", "描いた輪", "外に続く輪の数", "線が消えない場（%）", "速さ40cmの場（%）"], rows)
    write_csv(RES / "by_setting.csv", ["置き方", "年", "外に続く輪（%）", "幅の下", "幅の上", "原ごとの割合の平均"], [[a, T, *q] for a, v in var.items() for T, q in v.items()])
    write_csv(DATA / "per_field.csv", ["原", "30年目の外に続く輪", "30年目の描いた輪", "60年目の外に続く輪", "60年目の描いた輪"], [[k + 1, *(int(X[T][k, j]) for T in (30, 60) for j in (0, 1))] for k in range(1000)])

    # 図1：区切りと外の線。30・60年目の両方で、割合と描いた輪の数が平均に近い原
    def far(k): return sum(abs(X[T][k, 0] / X[T][k, 1] - X[T][:, 0].sum() / X[T][:, 1].sum()) * 10 + abs(X[T][k, 1] / X[T][:, 1].mean() - 1) for T in (30, 60))
    pick = min(range(1000), key=far); born, place = make_field(FIELD_SEED, pick)
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.9))
    for ax, T in zip(axs, (30, 60)):
        r, who, start, width = arcs(born, place, T); ring = {}
        for i, box, _ in boxes(place, r, who, start, width, 100.0): ring.setdefault(i, set()).update(box)
        for i, s, w in zip(who, start, width):
            t = np.linspace(s, s + w, max(int(w / TURN * 720), 2) + 1)
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    if (-a, -b) not in ring[i]: continue                      # 真ん中の区切りに線のある写しだけ
                    x, y = place[i, 0] + a * 100 + r[i] * np.cos(t), place[i, 1] + b * 100 + r[i] * np.sin(t); inside = (x >= 0) & (x < 100) & (y >= 0) & (y < 100)
                    ax.plot(np.where(inside, x, np.nan), np.where(inside, y, np.nan), color=BLUE, lw=1.6); ax.plot(np.where(inside, np.nan, x), np.where(inside, np.nan, y), color=BROWN, lw=1.6)
        ax.add_patch(plt.Rectangle((0, 0), 100, 100, fill=False, ec=INK, lw=1.4)); ax.set_xlim(-18, 118); ax.set_ylim(-18, 118); ax.set_aspect("equal"); ax.set_xlabel("横の位置（m）")
        ax.set_title(f"{T}年目：描いた輪{int(X[T][pick, 1])}のうち{int(X[T][pick, 0])}が外に続く"); ax.spines[["top", "right"]].set_visible(True)
    axs[0].set_ylabel("縦の位置（m）")
    fig.legend(handles=[plt.Line2D([], [], color=BLUE, lw=2), plt.Line2D([], [], color=BROWN, lw=2), plt.Line2D([], [], color=INK, lw=1.4)], labels=["区切りの中の残る線", "同じ輪の、区切りの外の残る線", "100mの区切り"], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.03))
    save(fig, f"a{NO}_map.png", SRC + f"。1,000の原のうち、2つの年の割合と輪の数が平均にいちばん近い原（{pick + 1}番目）。中に線のない輪は描いていない", y=-0.05)

    # 図2：年ごと
    fig, ax = plt.subplots(figsize=(8, 4.7))
    ax.plot(rough, [calm[T][0] for T in rough], color=GRAY, lw=2, ls="--", label="線がどこも消えない場"); ax.plot(list(fast), [v[0] for v in fast.values()], color=PURPLE, lw=2, label="1年に40cm広がる場")
    ax.plot(years, [out[T]["外に続く輪（%。幅の下・上・原ごとの平均）"][0] for T in years], color=BLUE, lw=2.4, label="主な場（1年に20cm）")
    for T in (30, 60): v = out[T]["外に続く輪（%。幅の下・上・原ごとの平均）"][0]; ax.plot(T, v, "o", color=BLUE); ax.annotate(f"{round_half_up(v, 1)}%", (T, v), xytext=(8, -16), textcoords="offset points", color=BLUE)
    ax.set_ylim(0, 60); ax.set_xlim(8, 93); ax.set_xticks(range(10, 91, 10)); ax.set_xlabel("年目"); ax.set_ylabel("描いた輪のうち外に続く輪（%）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("外に続く輪の割合は、線が消える場では増えたあと減る"); save(fig, f"a{NO}_by_year.png", SRC + "。主な場と消えない場は1,000の原、40cm の場は500の原")

    # 図3：置き方ごと
    show = ["主な場", "区切りを縦横50mに", "縦横200mの原を200mの区切り1つで描く", "生まれる数を1年に0.5つに", "生まれる数を1年に2つに", "速さを1年に10cmに", "速さを1年に40cmに"]
    name = ["主な場\n（区切り100m）", "区切り50m", "区切り200m", "1年に0.5つ\n生まれる", "1年に2つ\n生まれる", "1年に10cm\n広がる", "1年に40cm\n広がる"]
    col = [BLUE, GRAY, GRAY, GRAY, ORANGE, GRAY, PURPLE]; fig, ax = plt.subplots(figsize=(10, 4.8))
    for j, (a, c) in enumerate(zip(show, col)):
        for d, T, h in ((-0.2, 30, "///"), (0.2, 60, None)):
            v = var[a][T][0]; ax.bar(j + d, v, 0.37, color="white" if h else c, edgecolor=c, hatch=h, linewidth=1.4); ax.text(j + d, v + 0.9, f"{round_half_up(v, 1)}", ha="center", fontsize=10)
    ax.set_xticks(range(7)); ax.set_xticklabels(name, fontsize=9.5); ax.set_ylim(0, 65); ax.set_ylabel("描いた輪のうち外に続く輪（%）")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK, hatch="///"), plt.Rectangle((0, 0), 1, 1, fc=INK)], labels=["30年目", "60年目"], frameon=False, loc="upper right")
    ax.set_title("1年に40cm 広がる場だけ、60年目のほうが30年目より少ない"); save(fig, f"a{NO}_by_setting.png", SRC + "。主な場1,000、区切り200mは縦横200mの原250、ほかは500の原", y=-0.04)
    print(got == FIELD_EXPECTED, "図1の原", pick + 1)


if __name__ == "__main__":
    main()
