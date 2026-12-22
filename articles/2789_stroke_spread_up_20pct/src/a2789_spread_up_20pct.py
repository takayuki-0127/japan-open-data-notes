"""2789 1打で進む距離のばらつきを2割大きくすると、平均の打数は何打増え、合計の打数の散らばりは何割広がるのか？（打数の数え方）

企画166の共通の場（場の種2781）。全員の σ（遠くの打のばらつき）に倍率を掛けて、同じ乱数で打ち直す。
確かめの場の作り直しは seed 278901〜278905。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c

R = lambda x, n=4: c.round_half_up(x, n)
TEAL = "#3aa07a"          # common.py の GREEN は転がす打の境（20）に使われているので、緑の色はここで置く
SRC = "出典：作成者が置いた架空のデータ（記事2789）"


def topk_by_total(tot, k):
    """合計の少ない順（同じなら記号の若い順）に k 人の選手番号"""
    key = tot.astype(np.int64) * 1000 + np.arange(tot.shape[1])[None, :]
    return np.argsort(key, axis=1)[:, :k]


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def start():
    got = c.field_check()
    assert got == c.FIELD_EXPECTED
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}


def dump(out):
    with open(c.RES / "a2789_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def stat(S, order):
    """1日の平均、選手ごとの4日の合計の標準偏差（60人の平均）、全部まぜた標準偏差"""
    tot = S.sum(axis=(1, 3))
    sd_p = tot.std(axis=0); mean_p = S.sum(axis=3).mean(axis=(0, 1))
    return {"round_mean": S.sum(axis=3).mean(), "sd_within": sd_p.mean(), "sd_all": tot.std(),
            "round_sd_within": S.sum(axis=3).std(axis=(0, 1)).mean(),
            "sd_p": sd_p, "mean_p": mean_p,
            "sd_means4": tot.mean(axis=0).std(),
            "top10": (mean_p[order[:10]].mean(), sd_p[order[:10]].mean()),
            "bot10": (mean_p[order[-10:]].mean(), sd_p[order[-10:]].mean())}


def comp(a, b):
    return {"round_mean_before": R(a["round_mean"]), "round_mean_after": R(b["round_mean"]),
            "round_plus": R(b["round_mean"] - a["round_mean"]), "total4_plus": R(4 * (b["round_mean"] - a["round_mean"])),
            "sd_within_before": R(a["sd_within"]), "sd_within_after": R(b["sd_within"]),
            "sd_within_up_pct": R((b["sd_within"] / a["sd_within"] - 1) * 100),
            "sd_all_before": R(a["sd_all"]), "sd_all_after": R(b["sd_all"]),
            "sd_all_up_pct": R((b["sd_all"] / a["sd_all"] - 1) * 100)}


def run_with(pl_change, seed=c.FIELD_SEED, sig_mul=1.0):
    """選手の値を一部だけ置きかえて、共通の場と同じ乱数で打つ"""
    holes, pl, rng = c.make_field(seed)
    pl = dict(pl); pl.update(pl_change)
    return c.play(holes, pl, c.N_TOUR, rng, sig_mul=sig_mul)


def main():
    t0 = time.time()
    out = start()
    holes, pl, S0 = c.simulate_field()
    order = np.argsort(-pl["a"], kind="stable")
    st = {1.0: stat(S0, order)}
    tot0 = S0.sum(axis=(1, 3))
    for m in (1.1, 1.2, 1.5):
        S = c.simulate_field(sig_mul=m)[2]
        st[m] = stat(S, order)
        if m == 1.2:
            tot12 = S.sum(axis=(1, 3))
            par = holes["par"]
            dist_over = [[R(((X - par) == k).mean() * 100) for k in range(-2, 4)] + [R(((X - par) >= 4).mean() * 100)] for X in (S0, S)]
        del S
        print("mul", m, round(time.time() - t0, 1), flush=True)
    a, b = st[1.0], st[1.2]
    d_sd = b["sd_p"] / a["sd_p"] - 1
    out["main"] = comp(a, b)
    out["main"].update({
        "sd_round_within_before": R(a["round_sd_within"]), "sd_round_within_after": R(b["round_sd_within"]),
        "sd_round_within_up_pct": R((b["round_sd_within"] / a["round_sd_within"] - 1) * 100),
        "sd_of_player_means4_before": R(a["sd_means4"]), "sd_of_player_means4_after": R(b["sd_means4"]),
        "sd_of_player_means4_up_pct": R((b["sd_means4"] / a["sd_means4"] - 1) * 100),
        "players_sd_up": int((d_sd > 0).sum()), "players_mean_up": int((b["mean_p"] > a["mean_p"]).sum()),
        "share_player_tour_total_up_pct": R((tot12 > tot0).mean() * 100),
        "over_par_share_pct_-2_to_3_4plus": {"before": dist_over[0], "after": dist_over[1]}})
    groups = []
    for key, name in (("top10", "腕前の上位10人"), ("bot10", "腕前の下位10人")):
        groups.append({"group": name, "round_mean_before": R(a[key][0]), "round_mean_after": R(b[key][0]), "round_plus": R(b[key][0] - a[key][0]),
                       "sd_within_before": R(a[key][1]), "sd_within_after": R(b[key][1]), "sd_within_up_pct": R((b[key][1] / a[key][1] - 1) * 100)})
    out["groups"] = groups
    mult = []
    for m in (1.0, 1.1, 1.2, 1.5):
        x = comp(a, st[m]); mult.append({"sig_mul": m, "round_mean": x["round_mean_after"], "round_plus": x["round_plus"],
                                         "sd_within": x["sd_within_after"], "sd_within_up_pct": x["sd_within_up_pct"],
                                         "sd_all": x["sd_all_after"], "sd_all_up_pct": x["sd_all_up_pct"]})
    out["multipliers"] = mult

    # 合計の散らばりのもとを1つずつ消す（σ は1.0倍のまま）
    one, zero = np.ones(c.N_PLAYER), np.zeros(c.N_PLAYER)
    src = [{"case": "そのまま", "sd_within": R(a["sd_within"]), "variance": R(a["sd_p"].__pow__(2).mean()), "variance_share_pct": 100.0}]
    v0 = (a["sd_p"] ** 2).mean()
    for name, ch in (("打ちそこないをなくす（w＝0）", {"w": zero}), ("近くから必ず入る（p＝1）", {"p": one}),
                     ("両方（w＝0・p＝1）", {"w": zero, "p": one})):
        x = stat(run_with(ch), order); v = (x["sd_p"] ** 2).mean()
        src.append({"case": name, "sd_within": R(x["sd_within"]), "variance": R(v), "variance_share_pct": R(v / v0 * 100)})
        print(name, round(time.time() - t0, 1), flush=True)
    out["sources"] = src

    rob = [dict(variant="共通の場（seed 2781）", **comp(a, b))]
    for k in range(1, 6):
        sd = 2789 * 100 + k
        x = stat(c.simulate_field(seed=sd)[2], order); y = stat(c.simulate_field(seed=sd, sig_mul=1.2)[2], order)
        rob.append(dict(variant=f"場を作り直す（seed {sd}）", **comp(x, y)))
        print(sd, round(time.time() - t0, 1), flush=True)
    out["robust"] = rob
    dump(out)
    wcsv(c.RES / "multipliers.csv", mult); wcsv(c.RES / "robust.csv", rob); wcsv(c.RES / "sources.csv", src)
    wcsv(c.DATA / "players.csv", [{"player": f"P{i+1:02d}", "skill_a": R(pl["a"][i]), "round_mean_x1.0": R(a["mean_p"][i]), "round_mean_x1.2": R(b["mean_p"][i]),
                                   "sd_total4_x1.0": R(a["sd_p"][i]), "sd_total4_x1.2": R(b["sd_p"][i])} for i in range(60)])

    # 図1：平均と散らばりの前後
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for x, k1, k2, tt, yl in ((ax[0], "round_mean_before", "round_mean_after", "1日の打数の平均", "打（縦の軸は70から）"),
                              (ax[1], "sd_within_before", "sd_within_after", "選手ごとの4日の合計の標準偏差", "打（60人の平均）")):
        v = [out["main"][k1], out["main"][k2]]
        base = 70 if k1.startswith("round") else 0
        if base:
            x.plot([0, 1], v, "o-", color=c.BLUE, ms=9, lw=2); x.set_ylim(70, 82)
        else:
            x.bar([0, 1], v, color=[c.GRAY, c.ORANGE], width=0.55); x.set_ylim(0, 9.5)
        for i, vv in enumerate(v):
            x.text(i, vv + (0.5 if base else 0.15), f"{vv:.4f}", ha="center", fontsize=10)
        x.set_xlim(-0.6, 1.6); x.set_xticks([0, 1]); x.set_xticklabels(["そのまま", "ばらつき1.2倍"]); x.set_ylabel(yl); x.set_title(tt, fontsize=12)
    fig.suptitle(f"平均は1日{R(out['main']['round_plus'],2):.2f}打増え、散らばりは{R(out['main']['sd_within_up_pct'],3):.3f}%しか広がらない", y=0.99)
    fig.tight_layout()
    c.save(fig, "a2789_before_after.png", SRC)

    # 図2：倍率と増え方
    fig, ax = plt.subplots(figsize=(8, 4.4))
    xs = [(m["sig_mul"] - 1) * 100 for m in mult]
    ax.plot(xs, xs, "--", color=c.GRAY, lw=1.3, label="ばらつきと同じ割合なら")
    ax.plot(xs, [m["sd_all_up_pct"] for m in mult], "s-", color=c.BLUE, label="全部の選手・大会をまぜた標準偏差")
    ax.plot(xs, [m["sd_within_up_pct"] for m in mult], "o-", color=c.ORANGE, label="選手ごとの標準偏差（60人の平均）")
    for x, m in list(zip(xs, mult))[1:]:
        ax.text(x, m["sd_all_up_pct"] + 1.3, f"{R(m['sd_all_up_pct'],3):.3f}%", ha="center", fontsize=9, color=c.BLUE)
        ax.text(x, m["sd_within_up_pct"] - 3.2, f"{R(m['sd_within_up_pct'],3):.3f}%", ha="center", fontsize=9, color=c.ORANGE)
    ax.set_xlim(0, 53); ax.set_ylim(-4, 53); ax.set_xlabel("1打のばらつきを大きくした割合（%）"); ax.set_ylabel("4日の合計の標準偏差の増え（%）")
    ax.legend(frameon=False, fontsize=9); ax.set_title("1打のばらつきほどには、合計の散らばりは広がらない")
    c.save(fig, "a2789_multipliers.png", SRC)

    # 図3：散らばりのもとを1つずつ消す
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    y = np.arange(len(src))[::-1]
    ax.barh(y, [s["variance"] for s in src], color=[c.GRAY, c.BLUE, c.BLUE, TEAL], height=0.6)
    for yy, s in zip(y, src):
        ax.text(s["variance"] + 0.6, yy, f"{R(s['variance'],2):.2f}（{R(s['variance_share_pct'],1):.1f}%）", va="center", fontsize=9.5)
    ax.set_yticks(y); ax.set_yticklabels([s["case"] for s in src]); ax.set_xlim(0, 72)
    ax.set_xlabel("選手ごとの4日の合計の分散（標準偏差の2乗、60人の平均）")
    ax.set_title("打ちそこないと近くの外れを消すと、散らばりがどれだけ残るか")
    c.save(fig, "a2789_sources.png", SRC, y=-0.05)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
