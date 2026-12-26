"""3738 丸さが94%に届いた石から1つずつ取り出すのと、9割の石が届くまで全部を回し続けるのとでは、減る重さの平均は何倍違うのか？（石の角の取れ方）

石の断面（平らな形）の場。石ごとに丸さが初めて94%以上になった回を数え、かごごとに2つの止め方の減る重さを比べる。
場面だけの乱数は使わない（形と当たる向きは共通の場のもの）。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (random_stones, chip_once, face_angle, area, roundness, basket_mean, mean_band, ratio_band, round_half_up, field_check, rounded, q_inv,
                    FIELD_EXPECTED, FIELD_SEED, CHIP, STONES, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事3738、乱数の種3729）。石の断面だけの計算"
RULES = [("half", "欠け0.1%", dict(scale=.5)), ("quarter", "欠け0.05%", dict(scale=.25)), ("double", "欠け0.4%", dict(scale=2)), ("faces5", "面が5つ", dict(faces=5)), ("faces9", "面が9つ", dict(faces=9)),
         ("flat20", "2割の回は平らな面が面ごと欠ける", dict(flat=.2)), ("rest", "欠けはそのときの広さの0.2%", dict(rest=True))]
SHARES = (.5, .6, .7, .8, .9, .95)


def write(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[round_half_up(x, 6) if isinstance(x, (float, np.floating)) else x for x in r] for r in rows])


def passes(s, targets, k=0, scale=1, flat=0.0, rest=False, keep=0, **_):
    """丸さが targets に初めて届いた回（400回分までに届かなければ -1）。乱数の引き方は共通の場と同じ。
    keep＞0 なら、その回まで全部の石を当て続けて、回ごとの丸さも返す。at は、初めて届いた回の丸さ。それ以外は、全部の線に届いた石を計算から外す（値は変わらない）"""
    v, kk = s; n = len(kk); rng = np.random.default_rng([FIELD_SEED * 100 + k if k else FIELD_SEED, 1]); r0 = roundness(v, kk)
    got = {g: np.where(r0 >= g, 0, -1) for g in targets}; top = max(targets); on = np.arange(n); hist = [r0.astype(np.float32)] if keep else None; at = {g: np.where(r0 >= g, r0, np.nan) for g in targets}
    for t in range(1, round(400 / scale) + 1):
        ang = rng.random(n) * 2 * np.pi; u = rng.random((2, n)) if flat > 0 else None
        if t > keep:
            stay = got[top][on] < 0; on, v, kk = on[stay], v[stay], kk[stay]
            if not len(on):
                break
        a = ang[on]
        if flat > 0:
            a = np.where(u[0][on] < flat, face_angle(v, kk, u[1][on]), a)
        v, kk = chip_once(v, kk, a, CHIP * scale * (area(v, kk) if rest else np.ones(len(on)))); r = roundness(v, kk)
        if t <= keep:
            hist.append(r.astype(np.float32))
        for g in targets:
            new = on[(got[g][on] < 0) & (r >= g)]; got[g][new] = t; at[g][on[(got[g][on] == t)]] = r[got[g][on] == t]
    return got, hist, at


def compare(t, scale=1, rest=False, shares=(.9,), **_):
    """1つずつ取り出すときと、shares の割合が届くまで全部を回すときの、減る重さ（%）"""
    loss = lambda x: 100 * (1 - (1 - CHIP * scale) ** x) if rest else np.asarray(x, float) * CHIP * scale * 100
    top = round(400 / scale); q = np.where(t < 0, 10 ** 6, t).reshape(-1, STONES); one = loss(np.minimum(q, top)).mean(1)
    o = {"one": mean_band(one), "not_reached": int((t < 0).sum()), "reach_q": [float(loss(q_inv(q, z))) for z in (.1, .5, .9)]}
    for p in shares:
        stop = np.sort(q, 1)[:, round(STONES * p) - 1]; al = loss(stop); o[str(p)] = {"all": mean_band(al), "ratio": ratio_band(al, one), "baskets_more": int((al > one).sum()), "stop": stop.tolist()}
    return o, one


def main():
    got = field_check(); out = {"field_check": {"expected": FIELD_EXPECTED, "got": rounded(got), "all_equal": rounded(got) == FIELD_EXPECTED}}
    s = random_stones(); T = (92, 93, 94, 95); ps, hist, at = passes(s, T, keep=200); hist = np.array(hist)
    out["lines"] = {}
    for g in T:
        d, one = compare(ps[g], shares=SHARES); out["lines"][g] = d
        d["at_start_pct"] = float((ps[g] == 0).mean() * 100)
        if g == 94:
            out["main"] = d; keep1 = one
    t = ps[94]; stop = np.array(out["main"]["0.9"]["stop"]); assert stop.max() <= 200
    pick = np.arange(len(t)); each = at[94]; assert not np.isnan(each).any(); al = hist[np.repeat(stop, STONES), pick]
    late = t > np.repeat(stop, STONES)
    out["round_at_stop"] = {"one_by_one": mean_band(basket_mean(each)), "all90": mean_band(basket_mean(al)), "below94_all90_pct": float((al < 94).mean() * 100), "late_pct": float(late.mean() * 100),
                            "fell_back_pct": float(((al < 94) & ~late).mean() * 100), "extra_hits_of_reached": float((np.repeat(stop, STONES) - t)[~late].mean())}
    out["remake"] = {}
    for k in range(1, 6):
        out["remake"][k] = compare(passes(random_stones(seed=FIELD_SEED * 100 + k), (94,), k)[0][94])[0]
    out["rules"] = {key: {"name": name, **compare(passes(random_stones(faces=a.get("faces", 7)), (94,), **a)[0][94], **a)[0]} for key, name, a in RULES}
    (RES / "a3738_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    write(RES / "lines_and_shares.csv", ["丸さの線％", "何割が届くまで", "1つずつ取り出す減り％", "全部を回す減り％", "倍", "倍の下", "倍の上"], [[g, float(p), d["one"][0], d[str(p)]["all"][0], *d[str(p)]["ratio"]] for g, d in out["lines"].items() for p in SHARES])
    write(RES / "rules.csv", ["置き方", "1つずつ取り出す減り％", "9割まで回す減り％", "倍", "倍の下", "倍の上"], [[n, d["one"][0], d["0.9"]["all"][0], *d["0.9"]["ratio"]] for n, d in [("主な場", out["main"])] + [(d["name"], d) for d in out["rules"].values()] + [(f"作り直し{k}", d) for k, d in out["remake"].items()]])
    write(DATA / "baskets.csv", ["かご", "1つずつ取り出す減り％", "9割が届いた回", "9割まで回す減り％"], [[i + 1, keep1[i], int(stop[i]), stop[i] * .2] for i in range(len(stop))])
    write(DATA / "first_reach.csv", ["石", "94％に初めて届いた回"], [[i + 1, int(x)] for i, x in enumerate(t)])

    # 図1：平均の減り
    m = out["main"]; fig, ax = plt.subplots(figsize=(7.4, 4.5)); v = [m["one"], m["0.9"]["all"]]
    ax.bar([0, 1], [x[0] for x in v], color=[BLUE, ORANGE], width=.55); ax.errorbar([0, 1], [x[0] for x in v], yerr=[[x[0] - x[1] for x in v], [x[2] - x[0] for x in v]], fmt="none", ecolor=INK, capsize=5)
    for i, x in enumerate(v):
        ax.text(i, x[2] + .4, f"{round_half_up(x[0], 1)}%", ha="center")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["94%に届いた石から\n1つずつ取り出す", "9割が94%に届くまで\n全部を回す"]); ax.set_ylim(0, 21.5); ax.set_ylabel("減る重さの平均（始めの重さに対する%）"); ax.set_title("9割を待つと、減る重さは約2倍（50かごの平均）")
    save(fig, "a3738_two_ways.png", SRC + "。縦の線は平均の幅")

    # 図2：届いた時の分布
    fig, ax = plt.subplots(figsize=(8, 4.5)); x = t * .2; ax.hist(np.minimum(x, 39.9), bins=np.arange(0, 41, 1), color=LIGHT, edgecolor="white", label="石が94%に届いた時（10,000個）"); ax.axvline(m["one"][0], color=BLUE, lw=2, label="1つずつ取り出すときの平均"); ax.axvline(m["0.9"]["all"][0], color=ORANGE, lw=2, label="9割が届いた時（50かごの平均）")
    ax.set_xlabel("届くまでに減った重さ（始めの重さに対する%）"); ax.set_ylabel("石の数"); ax.set_xlim(0, 40); ax.legend(frameon=False); ax.set_title("早く届く石が多く、遅い石は長く尾を引く"); save(fig, "a3738_reach_times.png", SRC + "。40%を超えた石は右端の棒に入れた")

    # 図3：待つ割合
    fig, ax = plt.subplots(figsize=(8, 4.5)); y = [m[str(p)]["ratio"][0] for p in SHARES]; ax.bar(range(len(SHARES)), y, color=ORANGE, width=.6); ax.axhline(1, color=INK, ls=":", label="1つずつ取り出すときと同じ")
    for i, q in enumerate(y):
        ax.text(i, .08, f"{round_half_up(q, 2):.2f}倍", ha="center", va="bottom", fontsize=10.5)
    ax.set_xticks(range(len(SHARES))); ax.set_xticklabels(["5割", "6割", "7割", "8割", "9割", "9割5分"]); ax.set_xlabel("何割の石が94%に届くまで全部を回すか"); ax.set_ylabel("減る重さの倍（1つずつ取り出すとき＝1）"); ax.set_ylim(0, 2.9); ax.legend(frameon=False, loc="upper left"); ax.set_title("倍率は、何割まで待つかで大きく変わる"); save(fig, "a3738_shares.png", SRC)


if __name__ == "__main__":
    main()
