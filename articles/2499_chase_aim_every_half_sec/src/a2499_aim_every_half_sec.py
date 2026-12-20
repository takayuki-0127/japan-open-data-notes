"""2499 向きを毎刻みでなく0.5秒ごとにしか直さないと、追いつく時間は何%延びるのか？（追いかける敵）

企画142の共通の場（場の種2493）の1,000通りで、相手の方を向く決まり・曲がり放題・速さの比1.5 のまま、
向きを直す間隔だけを毎刻み（0.01秒）から0.5秒ごと（50刻みごと。その間は同じ向きで進む）に変える。
追いついたかは毎刻み見る（刻み0.01秒は変えない）。
確かめ：0.1・0.25・1秒ごと、曲がれる速さ15度/秒、基本の置き方。
この場面は新しい乱数を使わない（場面の種2499 は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, one_path, chase, field_check, q_inv, FIELD_EXPECTED, KINDS, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2499
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の平らな面、共通の場（1,000通り、乱数 seed 2493）"
UPDATES = [0.1, 0.25, 0.5, 1.0]


def summary(t, base, kind):
    ok = ~np.isnan(t) & ~np.isnan(base)
    r = t[ok] / base[ok]
    return {"n_both": int(ok.sum()), "not_caught": int(np.isnan(t).sum()), "not_caught_base": int(np.isnan(base).sum()),
            "mean": float(np.mean(t[ok])), "mean_base": float(np.mean(base[ok])),
            "pct": float((np.mean(t[ok]) / np.mean(base[ok]) - 1) * 100),
            "mean_of_ratio_pct": float((np.mean(r) - 1) * 100), "median_ratio": float(q_inv(r, 0.5)),
            "share_longer_pct": float(100 * np.mean(r > 1)), "share_same_pct": float(100 * np.mean(r == 1)),
            "share_shorter_pct": float(100 * np.mean(r < 1)),
            "pct_by_kind": [float((np.mean(t[ok & (kind == k)]) / np.mean(base[ok & (kind == k)]) - 1) * 100) for k in range(3)]}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    P = make_field(); kind = P["kind"]
    base = chase(P)["T"]
    Tu = {}
    for u in UPDATES:
        Tu[u] = chase(P, update=u)["T"]
        print("update", u, round(time.time() - t0, 1))
    out["main"] = summary(Tu[0.5], base, kind)
    out["main"]["update_sec"] = 0.5
    dd = Tu[0.5] - base
    out["main"]["diff_sec"] = {"min": float(dd.min()), "q10": float(q_inv(dd, 0.1)), "q50": float(q_inv(dd, 0.5)),
                               "q90": float(q_inv(dd, 0.9)), "max": float(dd.max()), "mean": float(dd.mean())}
    out["by_update"] = [dict(update_sec=u, **{k: v for k, v in summary(Tu[u], base, kind).items() if k != "pct_by_kind"},
                             pct_straight=summary(Tu[u], base, kind)["pct_by_kind"][0],
                             pct_circle=summary(Tu[u], base, kind)["pct_by_kind"][1],
                             pct_zigzag=summary(Tu[u], base, kind)["pct_by_kind"][2]) for u in UPDATES]

    # ---- 確かめ：曲がれる速さ15度/秒（毎刻みと0.5秒ごと） ----
    b15 = chase(P, turn=15)["T"]; u15 = chase(P, turn=15, update=0.5)["T"]
    out["turn15"] = summary(u15, b15, kind)
    print("turn15", round(time.time() - t0, 1))

    # ---- 確かめ：基本の置き方（横に10、まっすぐ横切る） ----
    B = one_path()
    bb = chase(B)["T"][0]
    out["basic"] = [{"update_sec": u, "T": float(chase(B, update=u)["T"][0])} for u in [None] + UPDATES]
    for r in out["basic"]:
        r["pct"] = float((r["T"] / bb - 1) * 100)

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    rows = [{"update_sec": 0.01, "mean": float(np.mean(base)), "pct": 0.0, "mean_of_ratio_pct": 0.0,
             "pct_straight": 0.0, "pct_circle": 0.0, "pct_zigzag": 0.0, "basic_T": float(bb)}]
    for r, b in zip(out["by_update"], out["basic"][1:]):
        rows.append({"update_sec": float(r["update_sec"]), "mean": r["mean"], "pct": r["pct"], "mean_of_ratio_pct": r["mean_of_ratio_pct"],
                     "pct_straight": r["pct_straight"], "pct_circle": r["pct_circle"], "pct_zigzag": r["pct_zigzag"], "basic_T": b["T"]})
    wcsv(RES / "by_update.csv", rows)
    with open(DATA / "paths_update.csv", "w", encoding="utf-8") as f:
        f.write("path,kind,D,T_every_step," + ",".join(f"T_update_{u:g}s" for u in UPDATES) + "\n")
        for i in range(len(base)):
            f.write(f"{i + 1},{int(kind[i])},{P['D'][i]:.6f},{base[i]:.2f}," + ",".join(f"{Tu[u][i]:.2f}" for u in UPDATES) + "\n")

    # ---- 図1：直す間隔ごとの延び ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    xs = [0.01] + UPDATES
    ys = [0.0] + [r["pct"] for r in out["by_update"]]
    ax.plot(xs, ys, "o-", color=BLUE, label="1,000通りの平均どうし")
    ax.plot(xs, [0.0] + [b["pct"] for b in out["basic"][1:]], "s--", color=ORANGE, label="基本の置き方（横に10、まっすぐ横切る）")
    for x, y in zip(xs, ys):
        ax.text(x, y - 0.55, f"{y:+.2f}%", ha="center", fontsize=8.5, color=BLUE)
    ax.set_xticks(xs); ax.set_xticklabels(["毎刻み\n0.01", "0.1", "0.25", "0.5", "1"])
    ax.set_xlabel("向きを直す間隔（秒）"); ax.set_ylabel("毎刻みと比べた延び（%）")
    ax.set_ylim(min(-1.0, min(ys) - 1), max(max(ys), max(b["pct"] for b in out["basic"])) * 1.15)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("0.5秒ごとに直すと、1,000通りの平均では1%に届かない延び")
    save(fig, f"a{NO}_by_update.png", SRC + "。速さの比1.5・相手の方を向く・曲がり放題", y=-0.06)

    # ---- 図2：形ごと ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    x = np.arange(3); w = 0.2
    for j, (u, c) in enumerate(zip(UPDATES, [LIGHT, GREEN, BLUE, ORANGE])):
        r = out["by_update"][j]
        v = [r["pct_straight"], r["pct_circle"], r["pct_zigzag"]]
        ax.bar(x + (j - 1.5) * w, v, width=w, color=c, label=f"{u:g}秒ごと")
    ax.set_xticks(x); ax.set_xticklabels([f"{k}（{int((kind == i).sum())}本）" for i, k in enumerate(KINDS)])
    ax.set_ylabel("毎刻みと比べた延び（%、平均どうし）"); ax.axhline(0, color=GRAY, lw=0.8)
    ax.legend(frameon=False, fontsize=9, ncol=4, loc="upper left")
    ymax = max(max(r["pct_straight"], r["pct_circle"], r["pct_zigzag"]) for r in out["by_update"])
    ax.set_ylim(0, ymax * 1.25)
    ax.set_title("逃げ道の形ごとの延び（円の道がいちばん延びる）")
    save(fig, f"a{NO}_by_kind.png", SRC)

    # ---- 図3：道ごとの延び（0.5秒ごと） ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    d = Tu[0.5] - base
    bins = np.arange(-0.025, d.max() + 0.05, 0.05)
    ax.hist(d, bins=bins, color=BLUE, edgecolor="white")
    ax.set_xlabel("0.5秒ごとに直したときの追いついた時刻 − 毎刻み（秒）"); ax.set_ylabel("道の数（1,000通りのうち）")
    ax.set_title(f"道ごとの延び：縮む道はなく、いちばん大きくても{d.max():.2f}秒")
    save(fig, f"a{NO}_per_path.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
