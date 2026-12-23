"""3462 5,000曲の2割が同じ12音の節を含むとき、その節を口ずさんだ人は、節の外へ何音続ければ1曲に決まる割合が5割を超えるのか？（旋律の探し方）

12音の節を200通り作り、1通りごとに目録の1,000曲へ入れる。節のあとの音は同じ割合の表で続け、1,000曲の全部を1回ずつ口ずさむ。
節を含む曲の数、偏り、書き方、割合の線、作り直し5通りも比べる。
"""
import json, time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, make_songs, next_share, moves, pack, find, one, sing, mean_band, field_check, rounded, round_half_up, save,
                    THREE, WIDTH, WEAK, MAIN, STRONG, NOTES, FIELD_SEED, FIELD_EXPECTED, SONGS, RES, DATA, BLUE, ORANGE, INK)

SRC = "出典：作成者が置いた架空の曲の目録（記事3462。乱数の種 3453、節と続きは 3462）"
REMAKE = [345301, 345302, 345303, 345304, 345305]
SETS, PHRASE, MORE, DRAWN = 200, 12, 8, 10      # 節の通り数、節の音の数、続ける音のいちばん長い数、乱数を引いておく音の数


def r4(z):
    """小数4桁に四捨五入（中の並びも同じに）"""
    if isinstance(z, dict):
        return {str(k): r4(v) for k, v in z.items()}
    if isinstance(z, (list, tuple, np.ndarray)):
        return [r4(v) for v in z]
    if isinstance(z, (float, np.floating)):
        return round_half_up(z, 4) + 0.0
    return int(z) if isinstance(z, (np.integer, np.bool_)) else z


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for x in rows:
            f.write(",".join(str(r4(v)) for v in x.values()) + "\n")


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def pct(v):
    """割合（%）と95%の幅。0と100で止める"""
    return [min(max(100 * a, 0.0), 100.0) for a in mean_band(v)]


def show(v, nd=1):
    return f"{round_half_up(round(float(v), 9), nd):,.{nd}f}"


def phrase_field(seed, bias, count):
    """12音の節［200×12］と、節を含む count 曲が節のあとに続ける音［200×count×8］。乱数は [3462, 場の種]"""
    g = np.random.default_rng([3462, seed]); u = g.random((SETS, PHRASE)); v = g.random((SETS, SONGS, DRAWN))[:, :count, :MORE]
    h = make_songs(u, bias); cut = np.cumsum(next_share(bias), 1); y = np.zeros(v.shape, np.int8); b = np.repeat(h[:, -1:], count, 1)
    for j in range(MORE):
        z = np.zeros(b.shape, np.int8)
        for k in range(NOTES):
            m = b == k; z[m] = np.minimum(np.searchsorted(cut[k], v[..., j][m], side="right"), NOTES - 1)
        y[..., j] = b = z
    return h, y


def left(songs, h, y, way):
    """続けた音の数 0〜8 ごとの残る曲の数［200×count］。songs は節を入れていない残りの曲"""
    T, N, _ = y.shape; r = []
    for m in range(MORE + 1):
        x = np.concatenate([np.repeat(h[:, None], N, 1), y[..., :m]], -1); c = pack(moves(x[..., PHRASE - 1:], way), way[1]); L = np.zeros((T, N), int)
        for t in range(T):
            _, i, k = np.unique(c[t], return_inverse=True, return_counts=True); L[t] = k[i.ravel()]
        if m == 0:
            other = find(songs, h, way)[0]; L += other[:, None]
        elif way is THREE or m <= 2 or other.any():
            use = np.arange(T) if way is THREE else np.flatnonzero(other)      # 節そのものを含む残りの曲がない節は、続けても0のまま
            if len(use):
                L[use] += find(songs, x[use].reshape(len(use) * N, -1), way)[0].reshape(len(use), N)
        r.append(L)
    return r


def table(r, line=.5):
    """音の数ごとの決まる割合と残る曲（節1つを1つの単位にする）、節ごとに初めて線を超える音の数"""
    sure = np.array([(L == 1).mean(1) for L in r]); first = [next((m for m in range(MORE + 1) if sure[m, t] > line), MORE + 1) for t in range(SETS)]
    return {"one_pct": [pct(s) for s in sure], "left": [list(mean_band(L.mean(1))) for L in r],
            "sets_by_first_note": np.bincount(first, minlength=MORE + 2), "first_over_half": first_over(sure.mean(1), line)}


def first_over(v, line):
    return next((m for m, a in enumerate(v) if a > line), None)


def formula(h, y, bias, count):
    """式：ほかの count−1 曲がどれも同じ続きにならない割合の平均（割合の表から）。残りの曲は見ていない"""
    P = next_share(bias); z = np.concatenate([np.repeat(h[:, -1:, None], y.shape[1], 1), y], -1).astype(int)
    p = np.cumprod(P[z[..., :-1], z[..., 1:]], -1)
    return [0.0] + [100 * float(((1 - p[..., m]) ** (count - 1)).mean()) for m in range(MORE)]


def plain_check(songs, h, y, r, sets=3, times=15):
    """別の作り：節を含む曲と残りの曲を1つずつ照らし、残る曲の数の食い違いを数える"""
    bad = n = 0; w = {}
    for t in range(sets):
        full = np.concatenate([np.repeat(h[t][None], y.shape[1], 0), y[t]], 1).astype(int); d = np.diff(full, axis=1)
        for m in range(MORE + 1):
            k = PHRASE + m - 1
            if m not in w:
                w[m] = np.lib.stride_tricks.sliding_window_view(np.diff(songs.astype(int), axis=1), k, 1)
            for i in range(times):
                a = int((d[:, :k] == d[i, :k]).all(1).sum()) + int((w[m] == d[i, :k]).all(2).any(1).sum()); n += 1; bad += a != int(r[m][t, i])
    return {"values": n, "mismatch": bad}


def main():
    t0 = time.time(); out = {"field_check": check_field()}; rows = []; shared = int(SONGS * .2)
    for name, bias, count, way in (("main", MAIN, 1000, WIDTH), ("weak", WEAK, 1000, WIDTH), ("strong", STRONG, 1000, WIDTH), ("three", MAIN, 1000, THREE),
                                   ("songs100", MAIN, 100, WIDTH), ("songs250", MAIN, 250, WIDTH), ("songs2500", MAIN, 2500, WIDTH)):
        S, who, at, _ = make_field(FIELD_SEED, bias); rest = S[count:SONGS].copy(); C = S[:SONGS].copy(); del S
        h, y = phrase_field(FIELD_SEED, bias, count); r = left(rest, h, y, way); t = table(r)
        rows.append({"name": name, "songs_with_phrase": count, **t})
        if way is WIDTH:
            rows[-1]["formula_one_pct"] = formula(h, y, bias, count)
        if name == "main":
            sure = [a[0] / 100 for a in t["one_pct"]]
            out["by_line"] = [{"line_pct": k, "notes": first_over(sure, k / 100)} for k in (10, 30, 40, 50, 60, 70, 80, 90, 95)]
            out["same_chance_formula_one_pct"] = [100 * (1 - 12.0 ** -m) ** (count - 1) for m in range(MORE + 1)]
            out["other_songs_with_phrase"] = float(find(rest, h, WIDTH)[0].mean()); out["plain_check"] = plain_check(rest, h, y, r)
            out["no_phrase_12notes_one_pct"] = pct(one(*find(C, sing(C, who, at, 12), WIDTH, who)))
            write_csv(DATA / "per_phrase.csv", [{"phrase": i + 1, "notes": " ".join(map(str, h[i])), **{f"plus{m}": 100 * (r[m][i] == 1).mean() for m in range(MORE + 1)}} for i in range(SETS)])
    out["settings"] = rows
    again = []
    for seed in REMAKE:
        S = make_field(seed, MAIN)[0]; rest = S[shared:SONGS].copy(); del S
        t = table(left(rest, *phrase_field(seed, MAIN, shared), WIDTH)); again.append({"seed": seed, "plus4": t["one_pct"][4][0], "plus5": t["one_pct"][5][0], "first_over_half": t["first_over_half"]})
    out["remake"] = {k: [min(a[k] for a in again), max(a[k] for a in again)] for k in ("plus4", "plus5", "first_over_half")}
    with open(RES / "a3462_main.json", "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)
    write_csv(RES / "by_setting.csv", [{"name": a["name"], "songs_with_phrase": a["songs_with_phrase"], "plus": m, "one_pct": a["one_pct"][m][0], "low": a["one_pct"][m][1],
                                        "high": a["one_pct"][m][2], "left": a["left"][m][0], "formula_one_pct": a["formula_one_pct"][m] if "formula_one_pct" in a else ""} for a in rows for m in range(MORE + 1)])
    write_csv(RES / "remake.csv", again)

    R = {a["name"]: a for a in rows}; k = np.arange(MORE + 1); val = lambda nm: [a[0] for a in R[nm]["one_pct"]]
    def axis(ax):
        ax.axhline(50, color=INK, lw=1, ls=":"); ax.set_ylim(0, 104); ax.set_xticks(k); ax.set_xlabel("節の外へ続けた音の数"); ax.grid(axis="y", color="#e6e6e3", lw=.6)
    # 図1：主な場と、式・素朴な見込み
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); axis(ax)
    ax.plot(k, val("main"), "-s", color=ORANGE, ms=6, label="数えた値（音の幅の書き方）"); ax.plot(k, R["main"]["formula_one_pct"], "_", color=INK, ms=17, mew=1.6, label="割合の表から出した式")
    ax.plot(k, out["same_chance_formula_one_pct"], "--", color=INK, lw=1.1, label="12の音が同じ割合で続くとした素朴な見込み")
    for m in (3, 4, 5, 6):
        ax.annotate(show(val("main")[m]) + "%", (m, val("main")[m]), (10, -13), textcoords="offset points", fontsize=9.5)
    ax.text(0, 51.5, "5割の線", fontsize=9); ax.set_ylabel("1曲に決まる割合（%、節200通りの平均）"); ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, 1.0))
    ax.set_title("1,000曲に同じ節があるとき、5割を超えるのは5音続けた所"); save(fig, "a3462_main.png", SRC)

    # 図2：偏りと書き方、節を含む曲の数
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8), sharey=True)
    for nm, ls, mk, lab in (("weak", ":", "o", "音の幅・弱い偏り"), ("main", "-", "s", "音の幅・主の偏り"), ("strong", "--", "^", "音の幅・強い偏り")):
        axes[0].plot(k, val(nm), ls=ls, marker=mk, color=ORANGE, ms=5, label=lab)
    axes[0].plot(k, val("three"), "-s", color=BLUE, ms=5, label="3通りの書き方・主の偏り")
    for nm, ls, mk, lab in (("songs100", ":", "o", "100曲（2%）"), ("songs250", "-.", "D", "250曲（5%）"), ("main", "-", "s", "1,000曲（20%）"), ("songs2500", "--", "^", "2,500曲（50%）")):
        axes[1].plot(k, val(nm), ls=ls, marker=mk, color=ORANGE, ms=5, label=lab)
    for ax, t in zip(axes, ("偏りの強さと書き方（節を含む曲は1,000曲）", "節を含む曲の数（音の幅・主の偏り）")):
        axis(ax); ax.set_title(t, fontsize=11.5); ax.legend(frameon=False, fontsize=9, loc="upper left")
    axes[0].set_ylabel("1曲に決まる割合（%）"); fig.suptitle("5割の線（点線）を超える音の数は、偏り・書き方・節を含む曲の数で変わる", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3462_settings.png", SRC)

    # 図3：残る曲
    fig, ax = plt.subplots(figsize=(8, 4.4)); v = [a[0] for a in R["main"]["left"]]; ax.plot(k, v, "-s", color=ORANGE, ms=6, label="数えた値（音の幅の書き方、節200通りの平均）"); ax.set_yscale("log"); ax.set_ylim(.7, 2500)
    for m, a in enumerate(v):
        ax.text(m + .08, a * 1.22, show(a, 0 if a > 100 else 1), fontsize=9)
    ax.set_xlabel("節の外へ続けた音の数"); ax.set_ylabel("残る曲の数の平均（目盛りは10倍ずつ）"); ax.set_xticks(k); ax.legend(frameon=False, fontsize=9)
    ax.set_title("節の12音だけでは1,000曲が残り、減らすのは節の外の音"); save(fig, "a3462_left.png", SRC)
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
