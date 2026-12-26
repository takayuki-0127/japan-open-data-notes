"""3737 100回当たって丸くなった石が真ん中で2つに割れると、割れる前の丸さまで4ポイント以内に戻るのに、残った重さの何割を減らすのか？（石の角の取れ方）

石の断面（平らな形）の場で100回当てた石を、重さの中心を通るでたらめな向きの線で割り、片方をでたらめに残して、また当てる。
乱数：割れる向きと残す側は [3737, 1]、割れたあとの当たる向きは [3737, 2]（作り直しは 373701〜373705）。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (random_stones, tumble, chip_once, face_angle, _next, area, roundness, slimness, basket_mean, mean_band, round_half_up, field_check, rounded, q_inv,
                    FIELD_EXPECTED, FIELD_SEED, CHIP, HITS, STONES, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事3737、乱数の種3729・3737）。石の断面だけの計算"
SEED, N = 3737, 4000
GAPS = (0, 2, 4, 6)                                     # 割れる前の丸さまで、あと何ポイント以内を「戻った」とするか
STEPS = (0, 12.5, 25, 37.5, 50, 62.5, 75, 87.5)           # 割れた片の重さの何%減ったところで丸さを見るか
RULES = [("half", "欠け0.1%", dict(scale=.5)), ("quarter", "欠け0.05%", dict(scale=.25)), ("double", "欠け0.4%", dict(scale=2)), ("faces5", "面が5つ", dict(faces=5)), ("faces9", "面が9つ", dict(faces=9)),
         ("flat20", "2割の回は平らな面が面ごと欠ける", dict(flat=.2)), ("rest", "欠けはそのときの広さの0.2%", dict(rest=True))]


def write(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[("" if np.isnan(x) else round_half_up(x, 6)) if isinstance(x, (float, np.floating)) else x for x in r] for r in rows])


def one_side(q, d, c):
    """角の並び q のうち、向き d の高さが c 以下の側"""
    h = q @ d - c; r = []
    for j in range(len(q)):
        z = (j + 1) % len(q)
        if h[j] <= 0:
            r.append(q[j])
        if h[j] * h[z] < 0:
            r.append(q[j] + h[j] / (h[j] - h[z]) * (q[z] - q[j]))
    return np.array(r)


def poly_area(q):
    a, b = q - q[0], np.roll(q, -1, 0) - q[0]; return .5 * float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum())


def split(p, seed, share=None):
    """重さの中心を通る、でたらめな向きの線で2つに割り、片方をでたらめに残す。
    share を決めると、線を同じ向きのままずらし、残る片の広さが割れる前の share になるようにする（二分法50回）"""
    v, k = p; n = len(k); rng = np.random.default_rng([seed, 1]); g = rng.random(n) * 2 * np.pi; g = g + np.pi * (rng.random(n) < .5)
    w, on = _next(v, k); o = v[:, :1]; a, b = v - o, w - o; c = (a[:, :, 0] * b[:, :, 1] - a[:, :, 1] * b[:, :, 0]) * on
    mid = o[:, 0] + (c[:, :, None] * (a + b)).sum(1) / 3 / c.sum(1)[:, None]; out = np.zeros((n, v.shape[1] + 2, 2)); m = np.zeros(n, int)
    for i in range(n):
        q = v[i, :k[i]] - mid[i]; d = np.array([np.cos(g[i]), np.sin(g[i])]); x = 0.0
        if share is not None:
            lo, hi = (q @ d).min(), (q @ d).max(); full = poly_area(q)
            for _ in range(50):
                x = (lo + hi) / 2; r = one_side(q, d, x)
                if len(r) > 2 and poly_area(r) > share * full:
                    hi = x
                else:
                    lo = x
        r = one_side(q, d, x); out[i, :len(r)] = r; m[i] = len(r)
    return out, m


def again(k=0, n=N, faces=7, scale=1, flat=0.0, rest=False, share=None, keep=()):
    """割れた片を、残りが割れた直後の1割になるまで当て続ける。返り値の loss は、丸さが戻った時の減り（%、届かなければ nan）"""
    f, sd = (FIELD_SEED * 100 + k, SEED * 100 + k) if k else (FIELD_SEED, SEED); s = random_stones(max(n, 4000), seed=f, faces=faces); s = (s[0][:n], s[1][:n])
    e, _ = tumble(s, [CHIP * scale] * round(HITS / scale), seed=f, flat=flat, rest=rest); r0 = roundness(*e); h = split(e, sd, share); r1, a1 = roundness(*h), area(*h)
    loss = {g: np.where(r1 >= r0 - g, 0.0, np.nan) for g in GAPS}; at = {x: np.full(n, np.nan) for x in STEPS}; at[0] = r1.copy(); best = r1.copy(); shape = {}
    v, kk = h; rng = np.random.default_rng([sd, 2]); alive = np.ones(n, bool)
    while True:
        a = area(v, kk); cut = CHIP * scale * (a if rest else np.ones(n)); alive &= (a - cut) > .1 * a1
        if not alive.any():
            break
        ang = rng.random(n) * 2 * np.pi
        if flat > 0:
            u = rng.random((2, n)); ang = np.where(u[0] < flat, face_angle(v, kk, u[1]), ang)
        v, kk = chip_once(v, kk, ang, np.where(alive, cut, 0.0)); r = roundness(v, kk); y = 100 * (1 - area(v, kk) / a1); best = np.maximum(best, r)
        for g in GAPS:
            new = np.isnan(loss[g]) & alive & (r >= r0 - g); loss[g][new] = y[new]
            if g == 4:
                for i in keep:
                    if new[i]:
                        shape[i] = v[i, :kk[i]].copy()
        for x in STEPS:
            new = np.isnan(at[x]) & alive & (y >= x - 1e-9); at[x][new] = r[new]
    return {"start": s, "before": e, "piece": h, "r0": r0, "r1": r1, "a0": area(*e), "a1": a1, "loss": loss, "at": at, "best": best, "shape": shape}


def middle(x):
    return float(q_inv(np.where(np.isnan(x), np.inf, x), .5))


def summary(d, gaps=GAPS):
    o = {"before": float(d["r0"].mean()), "after": float(d["r1"].mean()), "piece_share": float((d["a1"] / d["a0"]).mean()), "slim_after": float(slimness(*d["piece"]).mean()), "best": float(d["best"].mean()), "within": {}}
    for g in gaps:
        x = d["loss"][g]; m = middle(x); b = np.array([middle(y) for y in x.reshape(-1, STONES)]); fin = np.isfinite(b).all()
        o["within"][g] = {"median": m if np.isfinite(m) else None, "band": mean_band(b) if fin else None, "not_reached_pct": float(np.isnan(x).mean() * 100), "p10": float(q_inv(np.where(np.isnan(x), 999, x), .1))}
    return o


def draw(ax, q, dx, fill, cx=None):
    q = q - (q.mean(0) if cx is None else cx) + [dx, 0]; z = np.vstack([q, q[:1]]); ax.fill(*z.T, color=fill, zorder=1); ax.plot(*z.T, color=INK, lw=1.3, zorder=2)


def main():
    got = field_check(); out = {"field_check": {"expected": FIELD_EXPECTED, "got": rounded(got), "all_equal": rounded(got) == FIELD_EXPECTED}}
    d = again(keep=range(60)); out["main"] = summary(d); m4 = out["main"]["within"][4]["median"]
    out["path"] = {str(x): {"round": float(np.nanmean(y)), "stones": int((~np.isnan(y)).sum())} for x, y in d["at"].items()}
    out["ten_thousand"] = summary(again(n=10000))
    out["share"] = {str(q): summary(again(share=q)) for q in (.3, .5, .7)}
    out["remake"] = {k: summary(again(k)) for k in range(1, 6)}
    out["rules"] = {key: {"name": name, **summary(again(**a))} for key, name, a in RULES}
    (RES / "a3737_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    f = lambda x: "半分に届かない" if x is None else x
    rows = [("主な場（4000個）", out["main"]), ("10000個", out["ten_thousand"])] + [(f"残る片が割れる前の{round(float(q) * 10)}割", x) for q, x in out["share"].items()] + [(x["name"], x) for x in out["rules"].values()] + [(f"作り直し{k}", x) for k, x in out["remake"].items()]
    write(RES / "rules.csv", ["置き方", "割れる前の丸さ％", "割れた直後の丸さ％"] + [c for g in (6, 4, 2, 0) for c in (f"{g}ポイント以内までの減り％", f"{g}ポイント以内に届かない石％")], [[n, x["before"], x["after"]] + [c for g in (6, 4, 2, 0) for c in (f(x["within"][g]["median"]), x["within"][g]["not_reached_pct"])] for n, x in rows])
    write(RES / "path.csv", ["割れた片の減り％", "丸さの平均％", "数えた石"], [[float(x), y["round"], y["stones"]] for x, y in out["path"].items()])
    write(DATA / "stones.csv", ["石", "割れる前の丸さ％", "割れた直後の丸さ％", "割れた片の広さ", "4ポイント以内までの減り％（空は届かない）"], [[i + 1, d["r0"][i], d["r1"][i], d["a1"][i], d["loss"][4][i]] for i in range(N)])

    # 図1：石1個の、割れる前・割れた直後・戻った時
    i = next(j for j in range(60) if abs(d["loss"][4][j] - m4) < 5 and abs(d["r1"][j] - out["main"]["after"]) < 5); fig, ax = plt.subplots(figsize=(8.8, 3.9)); e, h = d["before"], d["piece"]; y = d["loss"][4][i]
    whole, piece = e[0][i, :e[1][i]], h[0][i, :h[1][i]]; draw(ax, whole, 0, LIGHT); draw(ax, piece, 1.45, "#f7c4ae"); draw(ax, d["shape"][i], 2.7, "#f7c4ae")
    rr = roundness(d["shape"][i][None], np.array([len(d["shape"][i])]))[0]
    for x, t in ((0, f"割れる前\n丸さ {round_half_up(d['r0'][i], 1)}%"), (1.45, f"割れた直後（残った片）\n丸さ {round_half_up(d['r1'][i], 1)}%"), (2.7, f"4ポイント以内に戻った時\n丸さ {round_half_up(rr, 1)}%・片の重さは{round_half_up(y, 1)}%減")):
        ax.text(x, -.68, t, ha="center", va="top", fontsize=10)
    ax.set_aspect("equal"); ax.set_xlim(-.75, 3.4); ax.set_ylim(-1.0, .65); ax.axis("off"); ax.set_title(f"割れた片が丸さを取り戻すまで（{i + 1}番の石）"); save(fig, "a3737_one_stone.png", SRC + "。減りと割れた直後の丸さが、真ん中・平均から5ポイント以内の、最も小さい番号の石を描いた")

    # 図2：減りと丸さ
    fig, ax = plt.subplots(figsize=(8, 4.6)); ax.plot([float(x) for x in out["path"]], [y["round"] for y in out["path"].values()], "-o", color=ORANGE, label="割れた片の丸さ（平均）"); b = out["main"]["before"]
    ax.axhline(b, color=BLUE, lw=1.8, label=f"割れる前の丸さ（平均{round_half_up(b, 1)}%）"); ax.axhline(b - 4, color=INK, ls=":", label="割れる前より4ポイント下"); ax.set_xlabel("割れたあとに減った重さ（割れた片の始めの重さに対する%）"); ax.set_ylabel("丸さ（%、軸は70から）"); ax.set_ylim(70, 100); ax.set_xlim(-2, 90); ax.legend(frameon=False, loc="lower right"); ax.set_title("割れた片の丸さは、平均では割れる前まで戻らない（4,000個）"); save(fig, "a3737_path.png", SRC)

    # 図3：線と決まりで動く
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.5]}); ax = axes[0]; z = [(f"{g}ポイント\n以内", out["main"]["within"][g]) for g in (6, 4, 2)]
    ax.bar(range(3), [x["median"] for _, x in z], color=ORANGE, width=.6)
    for j, (_, x) in enumerate(z):
        ax.text(j, x["median"] + 1.5, f"{round_half_up(x['median'], 1)}%", ha="center", fontsize=10); ax.text(j, 3, f"届かない\n{round_half_up(x['not_reached_pct'], 1)}%", ha="center", fontsize=9)
    ax.set_xticks(range(3)); ax.set_xticklabels([n for n, _ in z]); ax.set_ylim(0, 100); ax.set_ylabel("真ん中の石が減らす重さ（割れた片の%）"); ax.set_title("「戻った」の線を変える", fontsize=12)
    ax = axes[1]; z = [("主な場", out["main"])] + [(x["name"], x) for x in out["rules"].values()]; p = np.arange(len(z))[::-1]; ax.barh(p, [x["within"][4]["median"] for _, x in z], color=[ORANGE] + [GRAY] * 7, height=.62)
    for j, (_, x) in zip(p, z):
        ax.text(x["within"][4]["median"] + 1, j, f"{round_half_up(x['within'][4]['median'], 1)}%", va="center", fontsize=9.5)
    ax.set_yticks(p); ax.set_yticklabels([n for n, _ in z], fontsize=9); ax.set_xlim(0, 85); ax.set_xlabel("4ポイント以内に戻るまでの減り（割れた片の%）"); ax.set_title("場の決まりを変える", fontsize=12); fig.tight_layout(); save(fig, "a3737_lines_rules.png", SRC)


if __name__ == "__main__":
    main()
