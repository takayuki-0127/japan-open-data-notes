"""3878：何段ごとに、いちばん下の真上へ戻すと、30段までに崩れる割合は減るか増えるか"""
import csv, json
from common import *

S = SPREAD
NO = int(Path(__file__).name[1:5])
REMAKE = [(i, FIELD_SEED * 100 + i, NO * 100 + i) for i in range(1, 6)]     # 作り直し5通りの種


def other_draws(kind, seed=FIELD_SEED):
    """ずれの形を変えたもと（標準偏差1）。flat：平らな散らばり、far：10段に1段ほどだけ3倍ずれる"""
    rng = np.random.default_rng([seed, 2 if kind == "flat" else 3])
    def f(shape):
        if kind == "flat":
            return rng.uniform(-3 ** .5, 3 ** .5, shape)
        g = rng.standard_normal(shape); far = rng.random(shape[:2] + (1,)) < 0.1
        return g * np.where(far, 3, 1) / 1.8 ** .5
    z = f((TOWERS, 19, 2)); return z, np.concatenate([z[:HIGH_TOWERS], f((HIGH_TOWERS, 130, 2))], 1)


def changed_fields(z, zh):
    """決まりを1つ変えた8通り：（名前、20段のもと、150段のもと、1辺の半分に掛ける前の引き分mm、積み終わりだけで見るか）"""
    up = lambda a: a * (0.8 + 0.02 * np.arange(2, a.shape[1] + 2))[None, :, None]
    hand = np.where(np.arange(TOWERS) % 2 == 0, 2 / 3, 4 / 3)[:, None, None]
    yield "ずれを全部0.8倍", z * .8, zh * .8, 0, False
    yield "ずれを全部1.25倍", z * 1.25, zh * 1.25, 0, False
    yield "平らな散らばり", *other_draws("flat"), 0, False
    yield "10段に1段ほどだけ3倍ずれる", *other_draws("far"), 0, False
    yield "上の段ほど大きくずれる", up(z), up(zh), 0, False
    yield "手元の確かさが塔で違う", z * hand, zh * hand[:HIGH_TOWERS], 0, False
    yield "ふちから1mmは支えない", z, zh, 1, False
    yield "積み終わった形だけで見る", z, zh, 0, True


def r4(v):
    """四捨五入で小数4桁（入れ子も）"""
    if isinstance(v, dict): return {str(k): r4(a) for k, a in v.items()}
    if isinstance(v, (list, tuple)): return [r4(a) for a in v]
    if isinstance(v, (bool, np.bool_)): return bool(v)
    if isinstance(v, (int, np.integer)): return int(v)
    if isinstance(v, (float, np.floating)): return round_half_up(v, 4)
    return v


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([r4(list(r)) for r in rows])


def low_high(main, vals):
    """作り直し5通りの最小〜最大と、主な値がその外に出るか"""
    a, b = r4(float(min(vals))), r4(float(max(vals))); return {"min": a, "max": b, "main_outside": not a <= r4(float(main)) <= b}


def check():
    got = rounded(field_check()); return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def finish(out):
    (RES / f"a{NO}_main.json").write_text(json.dumps(r4(out), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def ended_out(p, half):
    """積み終わった形だけで見て、どこかの境目が外へ出ているか"""
    return (room(p, half=half) < 0).any(1)


EVERY = (1, 2, 3, 4, 5, 7, 10, 15)
KEEP = (1, 2, 5, 10)
L = 30


def out_by(p, half=HALF, end=False):
    return ended_out(p, half) if end else collapse(p, half=half)[0] <= p.shape[1]


def main():
    out = {"field_check": check()}
    z, zh = draws(); out["towers"] = len(zh)
    rows = []; keep = {}
    out["main"], out["joint"], out["step"], out["heal"] = {}, {}, {}, {}
    for s in (3, 4):
        e = s * zh[:, :L - 1]; p0 = place_on_last(e); lv0, wh0 = collapse(p0); base = lv0 <= L; end0 = ended_out(p0, HALF); keep[s, 0] = base
        o = {"none": {"share": share_band(base), "count": int(base.sum()), "end_only": share_band(end0)}}
        out["heal"][f"{s}mm_none"] = {"out_on_the_way_but_in_at_end": int((base & ~end0).sum()), "fallen": int(base.sum())}
        rows.append((s, "戻さない", *share_band(base), "", "", "", share_band(end0)[0], "", ""))
        for ev in EVERY:
            p = place_pull_back(e, ev); lv, wh = collapse(p); a = lv <= L; en = ended_out(p, HALF); keep[s, ev] = a
            o[f"every{ev}"] = {"share": share_band(a), "count": int(a.sum()), "gap": gap_band(a, base), "end_only": share_band(en), "end_only_gap": gap_band(en, end0)}
            under = [k for k in range(1, L) if k % ev == 0]                 # 戻した積み木のすぐ下の境目
            out["joint"][f"{s}mm_every{ev}"] = {"joints_under_returned": len(under), "pct_of_fallen": share_band(np.isin(wh[a], under)) if a.any() else None,
                                                "same_joints_without_return_pct_of_fallen": share_band(np.isin(wh0[base], under)),
                                                "fell_when_the_returned_block_was_put_pct": share_band((wh[a] % ev == 0) & (lv[a] == wh[a] + 1)) if a.any() else None}
            d = np.abs(np.diff(p, axis=1)); i = np.array(under) - 1; r = np.setdiff1d(np.arange(L - 1), i)
            out["step"][f"{s}mm_every{ev}"] = {"mean_gap_to_block_below_returned_mm": float(d[:, i].mean()), "mean_gap_other_mm": float(d[:, r].mean()) if len(r) else None,
                                               "gap_over_20mm_returned_pct": float((d[:, i].max(2) > HALF).mean() * 100)}
            out["heal"][f"{s}mm_every{ev}"] = {"out_on_the_way_but_in_at_end": int((a & ~en).sum()), "fallen": int(a.sum())}
            rows.append((s, f"{ev}段ごと", *share_band(a), *gap_band(a, base), share_band(en)[0], out["joint"][f"{s}mm_every{ev}"]["pct_of_fallen"][0] if a.any() else "", out["step"][f"{s}mm_every{ev}"]["mean_gap_to_block_below_returned_mm"]))
        out["main"][f"{s}mm"] = o
    # 戻す幅の上限・戻す割合
    ways = []
    for s in (3, 4):
        e = s * zh[:, :L - 1]
        for nm, part, reach in (("10mmまで", 1, 10), ("12mmまで", 1, 12), ("15mmまで", 1, 15), ("上限なし", 1, 1000), ("半分だけ（15mmまで）", .5, 15)):
            for ev in (5, 10):
                lv, wh = collapse(place_pull_back(e, ev, part, reach)); a = lv <= L
                ways.append((s, nm, ev, *share_band(a), *gap_band(a, keep[s, 0]), share_band(wh[a] % ev == 0)[0]))
    out["ways"] = {f"{w[0]}mm_{w[1]}_every{w[2]}": {"share": w[3:6], "gap": w[6:9], "joint_under_returned_pct_of_fallen": w[9]} for w in ways}
    # 積む段を変える
    lvs = {}
    for s in (3, 4):
        e = s * zh[:, :59]; lvs[s, 0] = collapse(place_on_last(e))[0]
        for ev in (5, 10): lvs[s, ev] = collapse(place_pull_back(e, ev))[0]
    H = (15, 20, 25, 30, 35, 40, 50, 60)
    out["by_height"] = {f"{s}mm": {str(n): {"none": share_band(lvs[s, 0] <= n), **{f"every{ev}": share_band(lvs[s, ev] <= n) for ev in (5, 10)}, **{f"gap{ev}": gap_band(lvs[s, ev] <= n, lvs[s, 0] <= n) for ev in (5, 10)}} for n in H} for s in (3, 4)}
    out["first_level_none_above"] = {f"{s}mm_every{ev}": next(n for n in range(12, 61) if (lvs[s, 0] <= n).mean() > (lvs[s, ev] <= n).mean()) for s in (3, 4) for ev in (5, 10)}
    write_csv(DATA / "fallen_by_level.csv", ["level"] + [f"sd{s}mm_{'none' if ev == 0 else f'every{ev}'}_pct" for s in (3, 4) for ev in (0, 5, 10)],
              [(n, *[float((lvs[s, ev] <= n).mean() * 100) for s in (3, 4) for ev in (0, 5, 10)]) for n in range(5, 61)])
    # 作り直し
    names = [(s, ev) for s in (3, 4) for ev in (0, 1, 2, 4, 5, 7, 10)]; re = {k: [] for k in names}; gp = {k: [] for k in names if k[1]}; half = {(s, ev): [] for s in (3, 4) for ev in (5, 10)}
    r10 = {k: [] for k in half}; egap = {3: [], 4: []}
    for _, seed, _ in REMAKE:
        _, h = draws(seed)
        for s in (3, 4):
            e = s * h[:, :L - 1]; p0 = place_on_last(e); b = float(out_by(p0).mean() * 100); re[s, 0].append(b); b0 = float(ended_out(p0, HALF).mean() * 100)
            for ev in (1, 2, 4, 5, 7, 10):
                p = place_pull_back(e, ev); v = float(out_by(p).mean() * 100); re[s, ev].append(v); gp[s, ev].append(v - b)
                if ev == 10: egap[s].append(float(ended_out(p, HALF).mean() * 100) - b0)
            for ev in (5, 10):
                half[s, ev].append(float(out_by(place_pull_back(e, ev, .5)).mean() * 100)); r10[s, ev].append(float(out_by(place_pull_back(e, ev, 1, 10)).mean() * 100) - b)
    M = lambda s, ev: out["main"][f"{s}mm"]["none" if ev == 0 else f"every{ev}"]
    nm = lambda s, ev: f"{s}mm_" + ("none" if ev == 0 else f"every{ev}")
    out["remake_share"] = {nm(*k): low_high(M(*k)["share"][0], v) for k, v in re.items()}
    out["remake_gap"] = {nm(*k): low_high(M(*k)["gap"][0], v) for k, v in gp.items()}
    out["remake_half_return"] = {nm(*k): low_high(out["ways"][f"{k[0]}mm_半分だけ（15mmまで）_every{k[1]}"]["share"][0], v) for k, v in half.items()}
    out["remake_reach10_gap"] = {nm(*k): low_high(out["ways"][f"{k[0]}mm_10mmまで_every{k[1]}"]["gap"][0], v) for k, v in r10.items()}
    out["remake_end_only_gap10"] = {f"{s}mm": low_high(M(s, 10)["end_only_gap"][0], v) for s, v in egap.items()}
    out["remake_every1_3mm_count_of_100000"] = int(round(sum(re[3, 1]) / 100 * len(zh)))
    # 決まりを1つ変える
    ch = {}
    def one(h, half_, end):
        r = {}
        for s in (3, 4):
            e = s * h[:, :L - 1]; b = out_by(place_on_last(e), half_, end); r[f"{s}mm_none"] = share_band(b)
            for ev in (5, 10):
                a = out_by(place_pull_back(e, ev), half_, end); r[f"{s}mm_every{ev}"] = share_band(a); r[f"{s}mm_gap{ev}"] = gap_band(a, b)
        return r
    ch["共通の場"] = one(zh, HALF, False)
    for n_, _, h, cut, end in changed_fields(z, zh): ch[n_] = one(h, HALF - cut, end)
    out["changed"] = ch
    write_csv(RES / "every_n.csv", ["sd_mm", "return", "fallen_pct", "fallen_low95", "fallen_high95", "gap_to_none_pt", "gap_low95", "gap_high95", "end_only_pct", "fell_at_joint_under_returned_pct", "mean_gap_returned_to_below_mm"], rows)
    write_csv(RES / "ways_to_return.csv", ["sd_mm", "way", "every", "fallen_pct", "fallen_low95", "fallen_high95", "gap_to_none_pt", "gap_low95", "gap_high95", "fell_at_joint_under_returned_pct"], ways)
    k = list(ch["共通の場"]); write_csv(RES / "changed_rules.csv", ["rule"] + k, [(n_, *[v[a][0] for a in k]) for n_, v in ch.items()])
    finish(out); figures(zh, out)


def figures(zh, out):
    src = "出典：作成者が置いた架空の積み木の塔（乱数の種 3873、20,000本）"
    r1 = lambda v: f"{round_half_up(r4(v), 1)}"
    # 図1
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6)); X = ["none", "every1", "every2", "every5", "every10"]
    for ax, s, c in zip(axs, (3, 4), (BLUE, ORANGE)):
        m = out["main"][f"{s}mm"]; v = [m[k]["share"][0] for k in X]
        ax.bar(range(5), v, color=[c] + [PURPLE] * 4, width=.66); ax.axhline(v[0], color=INK, ls=":", lw=1.1)
        for i, y in enumerate(v): ax.text(i, y + max(v) * .015, f"{m[X[i]]['count']}本" if y < .1 else r1(y) + "%", ha="center")
        ax.set_xticks(range(5), ["戻さない", "1段ごと", "2段ごと", "5段ごと", "10段ごと"]); ax.set_ylim(0, max(v) * 1.13); ax.set_title(f"ずれ{s}mm（置く途中も見る・戻す幅は15mmまで）", loc="left", fontsize=11.5)
    axs[0].set_ylabel("30段までに崩れた塔（%）"); fig.tight_layout(); save(fig, "a3878_by_every.png", src)
    # 図2：10段ごとの差が、決め方で動く
    g = lambda a: a[:3]; w, m = out["ways"], out["main"]
    items = [("この場（15mmまで・途中も見る）", *[m[f"{s}mm"]["every10"]["gap"] for s in (3, 4)]), ("戻す幅の上限なし", *[w[f"{s}mm_上限なし_every10"]["gap"] for s in (3, 4)]), ("戻す幅を12mmまで", *[w[f"{s}mm_12mmまで_every10"]["gap"] for s in (3, 4)]),
             ("戻す幅を10mmまで", *[w[f"{s}mm_10mmまで_every10"]["gap"] for s in (3, 4)]), ("半分だけ戻す", *[w[f"{s}mm_半分だけ（15mmまで）_every10"]["gap"] for s in (3, 4)]), ("積み終わった形だけで見る", *[m[f"{s}mm"]["every10"]["end_only_gap"] for s in (3, 4)])]
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    for j, (c, s) in enumerate(((BLUE, 3), (ORANGE, 4))):
        for i, it in enumerate(items):
            a = it[1 + j]; y = -i - (j - .5) * .3; ax.plot(a[1:], [y, y], color=c, lw=2); ax.plot(a[0], y, "o", color=c, ms=7, label=f"ずれ{s}mm" if i == 0 else None)
    ax.axvline(0, color=INK, lw=1); ax.set_yticks([-i for i in range(len(items))], [i[0] for i in items]); ax.set_xlim(-16, 18); ax.set_ylim(-5.6, .9)
    ax.set_xlabel("10段ごとに戻す − 戻さない（30段までに崩れる割合の差、ポイント。線は95%の幅）"); ax.text(-15.5, .55, "← 減る", color=INK); ax.text(17.5, .55, "増える →", ha="right"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("10段ごとに戻して増えるか減るかは、決め方で変わる", loc="left"); save(fig, "a3878_ten_by_rule.png", src)
    # 図3：積む段を変える
    d = list(csv.DictReader(open(DATA / "fallen_by_level.csv", encoding="utf-8"))); n = [int(r["level"]) for r in d]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    for ax, s, c in zip(axs, (3, 4), (BLUE, ORANGE)):
        for k, col, ls, lb in (("none", c, "-", "戻さない"), ("every10", PURPLE, "-", "10段ごと"), ("every5", PURPLE, "--", "5段ごと")): ax.plot(n, [float(r[f"sd{s}mm_{k}_pct"]) for r in d], color=col, ls=ls, lw=2, label=lb)
        ax.axvline(30, color=GRAY, lw=1); ax.text(30.6, 101, "30段", color=GRAY, fontsize=9); ax.set_ylim(0, 106); ax.set_xlim(5, 60); ax.set_xlabel("積んだ段"); ax.set_title(f"ずれ{s}mm", loc="left"); ax.legend(frameon=False, loc="upper left")
    axs[0].set_ylabel("その段までに崩れた塔（%）"); fig.tight_layout(); save(fig, "a3878_by_level.png", src)
    # 図4：塔の絵（戻さないと30段で立ち、10段ごとに戻すと30段までに崩れる塔のうち、番号がいちばん若いもの）
    e = 3 * zh[:, :L - 1]; p0, p1 = place_on_last(e), place_pull_back(e, 10); a, _ = collapse(p0); b, wh = collapse(p1); i = int(np.flatnonzero((a > L) & (b <= L) & (wh % 10 == 0))[0])
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 6), sharey=True)
    for ax, p, n_, t in ((axs[0], p0, L, "戻さない：30段まで立っている"), (axs[1], p1, int(b[i]), f"10段ごとに戻す：{int(b[i])}段目で崩れる")):
        for k in range(n_):
            back = ax is axs[1] and k and k % 10 == 0; ax.add_patch(plt.Rectangle((p[i, k, 0] - 20, k), 40, 1, fc=PURPLE if back else "white", ec=BROWN, lw=.9, alpha=.75 if back else 1))
        ax.set_xlim(-60, 82); ax.set_xticks([-40, 0, 40]); ax.set_ylim(0, 31); ax.set_title(t, loc="left", fontsize=11); ax.set_xlabel("横の場所（mm）")
    out_j = int(wh[i]); axs[1].annotate("ここの境目で外れた", xy=(p1[i, out_j, 0] + 20, out_j), xytext=(28, out_j - 4), fontsize=9, arrowprops=dict(arrowstyle="->", color=INK))
    axs[0].set_ylabel("段"); fig.suptitle("同じずれの塔（ずれ3mm。戻さなければ30段で立ち、10段ごとに戻すと\n戻した積み木の下で崩れた塔のうち、番号がいちばん若い塔。紫は戻した積み木）", fontsize=10.5, y=1.02); fig.tight_layout(); save(fig, "a3878_one_tower.png", src)


if __name__ == "__main__":
    main()
