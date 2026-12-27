"""3937：4つの型を30回投げ続け、一度も受けそこなわない割合を、ずれの置き方を変えて比べる"""
import csv, json
from common import *

NO, RUNS, THROWS = 3937, 200_000, 30
REMAKE = [393701, 393702, 393703, 393704, 393705]
NAMES = list(FOUR)
R = lambda x, nd=4: round_half_up(x, nd)
SRC = "作成者が置いた架空のデータ（記事3937）"


def table(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def by_formula(**k):
    return {a: R(100 * keep_by_formula(s, **k)) for a, s in FOUR.items()}


def low_one(sd1):
    """高さ1だけずれを sd1 にし、ほかは高さに比例"""
    out = {}
    for a, s in FOUR.items():
        p = 1.0
        for i in range(THROWS):
            h = s[i % len(s)]
            p *= inside(CATCH, sd1 if h == 1 else float(spread_of(h)))
        out[a] = R(100 * p)
    return out


def share(ok):
    p = float(ok.mean())
    return [R(100 * p), R(196 * sqrt(p * (1 - p) / len(ok)))]


def main():
    raw = field_check(); now = rounded(raw)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": now, "all_equal": now == FIELD_EXPECTED}}

    # ---- 1投ごとの割合（式） ----
    out["one_throw_pct"] = {str(h): {"spread": R(float(spread_of(h))), "inside_pct": R(100 * inside(CATCH, float(spread_of(h))))} for h in (1, 3, 4, 5)}
    out["throws_by_height"] = {a: {str(h): sum(s[i % len(s)] == h for i in range(THROWS)) for h in (1, 3, 4, 5)} for a, s in FOUR.items()}

    # ---- 主な値と、数えた値 ----
    out["formula"] = {"by_height": by_formula(), "same": by_formula(power=0)}
    cnt, first = {}, {}
    for seed in [NO] + REMAKE:
        z = np.random.default_rng([seed, 1]).standard_normal((RUNS, THROWS))
        cnt[seed] = {}
        for a, s in FOUR.items():
            cnt[seed][a] = share(keep_by_count(s, z))
            if seed == NO:
                h = np.array([s[i % len(s)] for i in range(THROWS)])
                miss = np.abs(z * spread_of(h)) >= CATCH
                bad = miss.any(axis=1); at = h[miss[bad].argmax(axis=1)]
                first[a] = {"missed_runs": int(bad.sum()), "first_miss_pct_by_height": {str(v): R(100 * float((at == v).mean())) for v in sorted(set(s))}}
        cnt[seed]["same"] = share(keep_by_count(FOUR["3"], z, 0.0))
    out["count"] = cnt[NO]
    out["remake"] = {a: [min(cnt[s][a][0] for s in REMAKE), max(cnt[s][a][0] for s in REMAKE)] for a in NAMES}
    out["first_miss"] = first

    # ---- 決まりを変える（式） ----
    var = [("主な場（線0.4拍・高さ3のずれ0.12拍・30投）", by_formula())]
    var += [(f"線{v}拍", by_formula(line=v)) for v in (0.3, 0.35, 0.5)]
    var += [(f"高さ3のずれ{v}拍", by_formula(spread=v)) for v in (0.08, 0.1, 0.15, 0.2)]
    var += [("高さによらない", by_formula(power=0)), ("高さの平方根に比例", by_formula(power=0.5)), ("高さの2乗に比例", by_formula(power=2)),
            ("低いほどずれる（高さに反比例）", by_formula(power=-1)), ("高さ1だけ0.2拍、ほかは比例", low_one(0.2))]
    var += [(f"{v}投", by_formula(throws=v)) for v in (10, 100)]
    out["variants"] = {k: v for k, v in var}
    out["order_kept"] = {k: bool(v["3"] > v["441"] > v["531"] > v["51"]) for k, v in var}
    out["line_and_spread_doubled"] = by_formula(line=0.8, spread=0.24)      # 線とずれを同じ倍にする
    out["start_changed"] = {str(N): {a: [R(100 * f([keep_by_formula(t, N) for t in turns(s)])) for f in (min, max)] for a, s in FOUR.items()} for N in (10, 30, 100)}
    same = {f"{k}": by_formula(power=0, **{k.split("=")[0]: float(k.split("=")[1])})["3"] for k in ("line=0.3", "line=0.5", "spread=0.08", "spread=0.2")}
    out["same_field_other_values"] = same

    # ---- 3〜5拍の42の型を60投 ----
    T = [s for n in (3, 4, 5) for s in types(n)]
    rows = [["".join(map(str, s)), len(s), max(s), R(100 * s.count(5) / len(s)), R(100 * keep_by_formula(s, 60)), R(100 * keep_by_formula(s, 60, 0.0))] for s in T]
    g = {}
    for k, pick in (("no5", lambda r: r[2] < 5), ("has5", lambda r: r[2] == 5)):
        for j, nm in ((4, "by_height"), (5, "same")):
            v = [r[j] for r in rows if pick(r)]
            g[f"{k}_{nm}"] = [len(v), min(v), max(v)]
    share5 = {}
    for r in rows:
        share5.setdefault(r[3], []).append(r[4])
    g["by_share_of_5"] = {str(k): [len(v), min(v), max(v)] for k, v in sorted(share5.items())}
    out["all_types_60"] = g

    with open(RES / "a3937_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    table(RES / "variants.csv", ["置き方"] + NAMES, [[k] + [v[a] for a in NAMES] for k, v in var])
    table(DATA / "types_60_throws.csv", ["型", "拍", "いちばん高い投げ", "高さ5の割合_pct", "比例する場_pct", "よらない場_pct"], rows)

    # ---- 図1 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.4)); x = np.arange(4)
    for d, k, c, l in ((-0.2, "by_height", BLUE, "ずれが高さに比例する場"), (0.2, "same", GRAY, "ずれが高さによらない場")):
        v = [out["formula"][k][a] for a in NAMES]
        ax.bar(x + d, v, 0.38, color=c, label=l)
        for xi, vv in zip(x + d, v): ax.text(xi, vv + 1.2, f"{vv:.1f}", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels(["3だけ", "4・4・1", "5・3・1", "5・1"]); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("30回とも線の中に落ちる割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right", ncol=2)
    ax.set_title("高さに比例する場では順に下がり、よらない場では4つとも同じ")
    save(fig, "a3937_two_fields.png", SRC + "。式の値。線は0.4拍、高さ3のずれは0.12拍（標準偏差）")

    # ---- 図2 ----
    show = [v for v in var if v[0] not in ("線0.35拍", "高さ3のずれ0.1拍", "高さ3のずれ0.15拍", "高さによらない")]
    fig, ax = plt.subplots(figsize=(8.6, 5.4)); y = np.arange(len(show))[::-1]
    mk = {"3": "o", "441": "s", "531": "^", "51": "D"}; lab = {"3": "3だけ", "441": "4・4・1", "531": "5・3・1", "51": "5・1"}
    for yi, (k, v) in zip(y, show):
        c = BLUE if yi == y[0] else GRAY
        ax.plot([min(v.values()), max(v.values())], [yi, yi], color=c, lw=1, zorder=1)
        for a in NAMES: ax.plot(v[a], yi, mk[a], ms=8, color=c, mec=INK, mew=0.6, zorder=3)
    for a in NAMES: ax.plot([], [], mk[a], ms=8, color="white", mec=INK, label=lab[a])
    ax.set_yticks(y); ax.set_yticklabels([k.replace("（線0.4拍・高さ3のずれ0.12拍・30投）", "") for k, _ in show], fontsize=9.5)
    ax.set_xlim(-2, 102); ax.set_xlabel("一度も受けそこなわない割合（%）"); ax.grid(axis="x", color="#e5e5e2", lw=0.7); ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=4, fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title("並ぶ順は保たれても、値は決まりしだいで大きく動く")
    save(fig, "a3937_other_rules.png", SRC + "。式の値。青が主な場、灰色は決まりを1つだけ変えた場", y=-0.08)

    # ---- 図3 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.6)); key = sorted({r[3] for r in rows}); pos = {k: i for i, k in enumerate(key)}
    for k in key:
        rr = sorted([r for r in rows if r[3] == k], key=lambda r: r[4]); w = np.linspace(-0.22, 0.22, len(rr)) if len(rr) > 1 else [0]
        for d, r in zip(w, rr):
            hit = r[0] in ("441", "531"); ax.plot(pos[k] + d, r[4], "o", ms=8 if hit else 6.5, color=BLUE if hit else LIGHT, mec=INK if hit else BLUE, mew=0.7, zorder=4 if hit else 3)
            if hit: ax.annotate(r[0], (pos[k] + d, r[4]), xytext=(-36, 3), textcoords="offset points", fontsize=10)
    ax.set_xticks(range(len(key))); ax.set_xticklabels([f"{k:.0f}%\n（{len(share5[k])}の型）" for k in key], fontsize=9.5)
    ax.set_xlim(-0.9, len(key) - 0.4); ax.set_ylim(0, 100); ax.set_xlabel("型の中で、高さ5の投げが占める割合"); ax.set_ylabel("60回とも線の中に落ちる割合（%）")
    ax.set_title("高さ5の投げが多い型は低めだが、となりの列とは重なる")
    save(fig, "a3937_all_types.png", SRC + "。式の値。3〜5拍の42の型。ずれが高さに比例する場", y=-0.07)


if __name__ == "__main__":
    main()
