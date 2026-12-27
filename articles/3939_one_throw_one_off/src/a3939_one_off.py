"""3939：高さ0のある型で、1回だけ高さを1つ間違えたとき、ほかの玉と同じ拍に落ちずに済む割合と、元の型へ戻せるかを数える"""
import csv, json
from common import *

R = lambda x, nd=4: round_half_up(x, nd)
P = lambda a, b: R(100 * a / b) if b else None
name = lambda s: "".join(map(str, s))
SRC = "作成者が置いた架空のデータ（記事3939）"


def table(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def by_rule(s, i, d):
    """型 s の i 拍目を d だけ間違えたとき、ほかの玉と同じ拍に落ちずに済むか。済み方は2つ：
    2=落ちる拍が高さ0の拍（玉のない拍）、1=落ちる拍が、その玉自身が型どおりならあとで来るはずだった拍（遅れて来るので、間の投げは起きない）、0=済まない"""
    n = len(s); to = i + s[i] + d
    if s[to % n] == 0: return 2
    b = i + s[i]                                # その玉が型どおりに来るはずだった拍をたどる
    while b < to: b += s[b % n]
    return int(d > 0 and b == to)


def by_play(s, i, d, fix=None):
    """玉を1個ずつ区別し、1拍ずつ投げて確かめる。i 拍目だけ高さを d 間違える。玉の来ない拍は投げない。
    fix=None：間違えた玉が落ちる拍に、ほかの玉が来ないか（真偽）
    fix=高さ：間違えた玉が来た拍でその高さを1回投げ、あとは型どおりに続けて、一度もぶつからず、もとの型の落ち方に戻るか（真偽）"""
    n = len(s); start = 4 * n + i; to = start + s[i] + d; end = start + 10 * n
    fall = {}                                   # 落ちる拍 → 来る玉の番号
    for b in range(-4 * n, 0):                  # 型どおりに投げ続けている所から始める
        if s[b % n] and b + s[b % n] >= 0: fall[b + s[b % n]] = [b + s[b % n]]
    wrong = None
    for b in range(end):
        here = fall.pop(b, [])
        if b == start: wrong = here[0]
        if b == to and fix is None: return here == [wrong]
        if len(here) > 1: return False
        if not here: continue
        h = s[i] + d if b == start else fix if b == to else s[b % n]
        if h == 0: return False                 # 型では玉のない拍に玉が来た
        fall.setdefault(b + h, []).append(here[0])
    want = {b + s[b % n] for b in range(end) if s[b % n] and b + s[b % n] >= end}
    return set(fall) == want and all(len(v) == 1 for v in fall.values())


def count(n, top, d):
    """1つの向きの間違いを、型の全部の投げる拍で1回ずつ試す"""
    rows = []
    for s in types(n, top=top):
        if 0 not in s: continue
        for i in range(n):
            if s[i] and s[i] + d > 0:
                rows.append((s, i, by_rule(s, i, d)))
    per = {}
    for s, _, ok in rows: per.setdefault(s, []).append(ok > 0)
    good = sum(r[2] > 0 for r in rows)
    return rows, {"types": len(per), "tries": len(rows), "ok": good, "ok_empty_beat": sum(r[2] == 2 for r in rows), "ok_own_beat": sum(r[2] == 1 for r in rows), "pct": P(good, len(rows)),
                  "mean_of_types_pct": R(100 * float(np.mean([np.mean(v) for v in per.values()])))}, per


def main():
    raw = field_check(); now = rounded(raw)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": now, "all_equal": now == FIELD_EXPECTED}}
    main_, back, diff, checked, lines = {}, {}, 0, 0, []
    for n in (3, 4, 5, 6):
        T = [s for s in types(n) if 0 in s]; runs = {s: sum(s[j] == 0 and s[j - 1] != 0 for j in range(n)) for s in T}
        o = {"types_all": len(types(n)), "types_with_0": len(T)}
        for d, k in ((1, "high"), (-1, "low")):
            rows, o[k], per = count(n, 5, d)
            diff += sum(by_play(s, i, d) != (ok > 0) for s, i, ok in rows); checked += len(rows)
            hit = [(s, i) for s, i, ok in rows if ok]
            fix = [[a for a in range(1, 6) if by_play(s, i, d, a)] for s, i in hit]
            back[f"{n}_{k}"] = {"ok": len(hit), "back_by_one_throw": sum(bool(a) for a in fix), "back_as_the_type_says": sum(s[(i + s[i] + d) % n] in a for (s, i), a in zip(hit, fix)), "back_by_height_1": sum(1 in a for a in fix),
                                "back_without_height_1": sum(any(x > 1 for x in a) for a in fix)}
            o[k]["rule"] = [sum(runs.values()) + (sum(s.count(1) for s in T) if d > 0 else 0), sum(sum(1 for h in s if h and h + d > 0) for s in T)]
            for s, i, ok in rows: lines.append([n, name(s), i + 1, s[i], "1つ高い" if d > 0 else "1つ低い", ("落ちる", "済む（自分が次に来るはずだった拍）", "済む（玉のない拍）")[ok]])
            o[k]["per_type"] = {name(s): [int(sum(v)), len(v), P(sum(v), len(v))] for s, v in per.items()}
        o["both"] = [o["high"]["ok"] + o["low"]["ok"], o["high"]["tries"] + o["low"]["tries"], P(o["high"]["ok"] + o["low"]["ok"], o["high"]["tries"] + o["low"]["tries"])]
        main_[str(n)] = o
    out["main"] = main_; out["back"] = back
    var = {}
    for top in (5, 6, 7):
        for d, k in ((1, "1つ高い"), (-1, "1つ低い"), (2, "2つ高い"), (-2, "2つ低い")):
            var[f"上限{top}・{k}"] = {}
            for n in (3, 4, 5, 6):
                rows, c, _ = count(n, top, d); var[f"上限{top}・{k}"][str(n)] = [c["ok"], c["tries"], c["pct"]]
                if (top, abs(d)) != (5, 1): diff += sum(by_play(s, i, d) != (ok > 0) for s, i, ok in rows); checked += len(rows)
    out["variants"] = var; out["rule_and_play"] = {"checked": checked, "differ": diff}
    # 高さ0のない型
    out["types_without_0"] = {}
    for n in (3, 4, 5, 6):
        T = [s for s in types(n) if 0 not in s]; o = {"types": len(T)}
        for d, k in ((1, "high"), (-1, "low")):
            tr = [(s, i) for s in T for i in range(n) if s[i] + d > 0]
            ok = [by_play(s, i, d) for s, i in tr]; o[k] = [sum(ok), len(tr), P(sum(ok), len(tr))]
            o[k + "_differ"] = sum(a != (by_rule(s, i, d) > 0) for (s, i), a in zip(tr, ok))
        out["types_without_0"][str(n)] = o

    with open(RES / "a3939_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    table(RES / "variants.csv", ["置き方"] + [f"{n}拍_{w}" for n in (3, 4, 5, 6) for w in ("済む", "試した", "pct")], [[k] + [x for n in "3456" for x in v[n]] for k, v in var.items()])
    table(DATA / "every_mistake.csv", ["拍", "型", "間違えた拍", "もとの高さ", "間違い", "結果"], lines)

    # ---- 図1：間違えた玉が落ちる拍を弧で ----
    A, B = (5, 3, 4, 0), (5, 5, 1, 4, 0); fig, axes = plt.subplots(4, 1, figsize=(9, 11.4)); fig.subplots_adjust(hspace=0.55)
    cases = ((A, 1, 1, "型5340の高さ3を1つ高く投げる"), (A, 2, 1, "型5340の高さ4を1つ高く投げる"), (A, 1, -1, "型5340の高さ3を1つ低く投げる"), (B, 3, 1, "型55140の高さ4を1つ高く投げる"))
    word = {0: "：ほかの玉と同じ拍に落ちる", 1: "：自分が高さ1のあとに来るはずだった拍に落ちて済む", 2: "：玉のない拍に落ちて済む"}
    for ax, (s, i, d, t) in zip(axes, cases):
        ok = by_rule(s, i, d); t += word[ok]; n = len(s)
        c = BLUE if d > 0 else PURPLE
        for b in range(12):
            h = s[b % n]; bad = b == i or (ok == 1 and b == i + s[i])
            ax.plot(b, 0, "o", ms=8, color=INK, mfc=INK if h else "white", zorder=4); ax.text(b, -0.6, str(h), ha="center", va="center")
            if h:
                a = np.linspace(0, np.pi, 50)
                ax.plot(b + h / 2 - np.cos(a) * h / 2, np.sin(a) * h / 2, color=GRAY, lw=1.3, ls="--" if bad else "-")
                if b == i:
                    g = h + d; ax.plot(b + g / 2 - np.cos(a) * g / 2, np.sin(a) * g / 2, color=c, lw=2.8, zorder=3)
                    if not ok: ax.plot(b + g, 0, "x", ms=15, mew=3.2, color=BROWN, zorder=5)
        ax.set_xlim(-0.5, 11.5); ax.set_ylim(-0.95, 3.2); ax.set_yticks([]); ax.set_xticks([]); ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False); ax.set_title(t, fontsize=12)
    H = [plt.Line2D([], [], color=GRAY, lw=1.3, label="型どおりの投げ"), plt.Line2D([], [], color=GRAY, lw=1.3, ls="--", label="型どおりなら投げた分"), plt.Line2D([], [], color=BLUE, lw=2.8, label="1つ高い間違い"), plt.Line2D([], [], color=PURPLE, lw=2.8, label="1つ低い間違い"),
         plt.Line2D([], [], color=BROWN, marker="x", ms=10, mew=3, ls="", label="同じ拍に2つ落ちる"), plt.Line2D([], [], color=INK, marker="o", mfc="white", ms=8, ls="", label="投げる玉のない拍")]
    fig.legend(handles=H, ncol=3, frameon=False, fontsize=9.5, loc="lower center", bbox_to_anchor=(0.5, 0.03))
    save(fig, "a3939_where_it_lands.png", SRC + "。下の数字は型の高さ", y=0.0)

    # ---- 図2 ----
    fig, ax = plt.subplots(figsize=(9.6, 4.4)); x = np.arange(4)
    for off, k, c, l in ((-0.2, "high", BLUE, "1つ高い間違い"), (0.2, "low", PURPLE, "1つ低い間違い")):
        for xi, n in zip(x + off, "3456"):
            v = main_[n][k]; ax.bar(xi, v["pct"], 0.38, color=c, label=l if n == "3" else None)
            ax.text(xi, v["pct"] + 1, f"{v['pct']:.1f}%\n{v['tries']}のうち{v['ok']}", ha="center", fontsize=8.3)
    ax.set_xticks(x); ax.set_xticklabels([f"{n}拍\n（{main_[n]['types_with_0']}の型）" for n in "3456"]); ax.set_ylim(0, 65); ax.set_ylabel("同じ拍に落ちずに済む割合（%）"); ax.legend(frameon=False)
    ax.set_title("5拍と6拍では、高い間違いの方が済みやすい（上限5）")
    save(fig, "a3939_high_and_low.png", SRC + "。高さの上限5。玉のない拍がある型の全部")

    # ---- 図3 ----
    per = main_["5"]; ks = list(per["high"]["per_type"]); y = np.arange(len(ks))[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    for off, k, c, l in ((0.2, "high", BLUE, "1つ高い間違い"), (-0.2, "low", PURPLE, "1つ低い間違い")):
        v = [per[k]["per_type"][t][2] for t in ks]; ax.barh(y + off, v, 0.38, color=c, label=l)
        for yi, t, vv in zip(y + off, ks, v): ax.text(vv + 0.8, yi, f"{per[k]['per_type'][t][1]}のうち{per[k]['per_type'][t][0]}", va="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels(ks); ax.set_xlim(0, 80); ax.set_xlabel("同じ拍に落ちずに済む割合（%）"); ax.set_ylabel("5拍の型"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("5拍の13の型：型によって済みやすさが違う")
    save(fig, "a3939_by_type.png", SRC + "。高さの上限5")


if __name__ == "__main__":
    main()
