"""共通：フォント・保存先・鍵と扉の共通の場（場の種2961）"""
from pathlib import Path
import logging, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
warnings.filterwarnings("ignore")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "NotoSans-CJK" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "IPAexGothic", "Yu Gothic", "Meiryo", "sans-serif"],
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 11, "axes.titlesize": 13,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
ROOT = Path(__file__).resolve().parents[1]
DATA, SQL, FIG, RES = ROOT / "data", ROOT / "src", ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
BLUE, ORANGE, GRAY, INK, LIGHT, GREEN = "#2a78d6", "#eb6834", "#a3a29c", "#0b0b0b", "#a9c9ef", "#3aa07a"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 鍵と扉の共通の場（場の種2961） ----------------
# 架空の面。部屋が枝分かれの形でつながり、通り道のいくつかに扉がある。鍵は部屋に落ちていて、着いた部屋の鍵は全部拾う。
# 扉を1枚開けると鍵が1本なくなる。開けた扉は開いたままで、何度でも通れる。出口の部屋に着いたら終わり。
# 開けた扉の組み合わせ S が決まれば、着ける所も手持ちの鍵も決まるので、S（2の扉の数乗とおり）を全部調べる。
FIELD_SEED = 2961
LEVELS = 100_000               # 作る面の数
CHUNK = 10_000                 # 一度に調べる面の数
ROOMS, DOORS, KEYS = 20, 8, 8
C_TRAP, C_SAFE, C_NOSOL = ORANGE, BLUE, GRAY      # 詰む面・詰まない面・出口に着けない面（12本で同じ色）
C_FRONT, C_REKEY, C_END, C_FORMULA = GREEN, LIGHT, "#8a5fbf", INK   # 手前に置く決まり・鍵だけ置き直す・開ける扉がなくなった所・式
KEY_DRAW = 14                  # 鍵の乱数は1枚の面に14本ぶん引き、前から使う

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    'parent1': [0, 0, 2, 3, 4, 4, 6, 6, 6, 1, 9, 3, 5, 3, 5, 15, 11, 10, 4],
    'door_rooms1': [1, 2, 7, 8, 9, 10, 11, 15],
    'key_rooms1': [10, 8, 7, 3, 5, 5, 2, 6],
    'exit1': 17,
    'exit_first5': [17, 15, 17, 8, 15],
    'need_first5': [3, 1, 3, 0, 2],
    'ok_first10': [0, 1, 0, 1, 1, 1, 1, 1, 0, 0],
    'trap_first10': [0, 1, 0, 0, 0, 1, 1, 0, 0, 0],
    'n_nodoor': 5147,
    'n_nosol': 15243,
    'n_use': 79610,
    'n_trap': 55242,
    'trap_share': 69.3908,
    'depth_mean': 4.9978,
    'need_mean': 2.1653,
    'start_keys_mean': 2.8947,
    'p_mean': 39.3815,
    'lost_mean': 3.0301,
    'orders_mean': 1794.415,
    'states_mean': 86.4224,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """面ごとの値 v の平均と、散らばりの幅（平均±1.96×標準偏差÷√面の数）。0と1の並びなら割合の幅になる"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def diff_band(a, b):
    """別々の面の集まりの平均の差 a−b と幅"""
    a, b = np.asarray(a, float), np.asarray(b, float); d = a.mean() - b.mean()
    h = 1.96 * np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return float(d), float(d - h), float(d + h)


def ratio_band(a, b):
    """別々の面の集まりの平均の比 a÷b と幅（比の対数の標準誤差から）"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.mean() / b.mean()
    s = np.sqrt(a.var(ddof=1) / len(a) / a.mean() ** 2 + b.var(ddof=1) / len(b) / b.mean() ** 2)
    return float(r), float(r * np.exp(-1.96 * s)), float(r * np.exp(1.96 * s))


def sum_ratio_band(x, y):
    """同じ面から出した2つの値の、合計の比 Σx÷Σy と幅（面を1つの単位にする）"""
    x, y = np.asarray(x, float), np.asarray(y, float); r = x.sum() / y.sum()
    h = 1.96 * (x - r * y).std(ddof=1) / y.mean() / np.sqrt(len(x))
    return float(r), float(r - h), float(r + h)


# ---- 面を作る ----
def make_levels(seed=FIELD_SEED, n=LEVELS, rooms=ROOMS, doors=DOORS, keys=KEYS, colors=1, place="random",
                exit_rule="far", loops=0, layout=None):
    """面を n 枚作る。種 [seed, 0]〜[seed, 6] を、部屋のつながり・扉の場所・鍵の場所・色・一方通行・輪・出口の順に使う。
    place: "random"＝鍵を出口でない部屋にでたらめに置く、"front"＝扉を開ける順を1つ決め、開ける前に着ける部屋に1本ずつ置く
    exit_rule: "far"＝入口からいちばん遠い部屋（同じ遠さなら番号の小さい部屋）、"any"＝入口でない部屋からでたらめ
    loops: 扉のない通り道を足す本数。layout: 前に作った面のつながりと扉と出口をそのまま使う
    返り値：parent（つながる先の部屋）、region（部屋がどの区画か）、ea・eb（扉の両側の区画）、dcol・kcol（色）、
    kroom・kreg（鍵の部屋・区画）、links（足した通り道の両端）、exit・xreg（出口の部屋・区画）、need（出口までに必ず通る扉の数。輪なしのとき）、oneway（一方通行にする扉）"""
    g = [np.random.default_rng([seed, k]) for k in range(7)]
    ar = np.arange(n)
    if layout is None:
        parent = np.zeros((n, rooms), np.int16)                       # 部屋 i は、番号が i より小さい部屋の1つにつながる
        parent[:, 1:] = np.floor(g[0].random((n, rooms - 1)) * np.arange(1, rooms))
        rank = np.argsort(np.argsort(g[1].random((n, rooms - 1)), axis=1), axis=1)
        is_door = np.zeros((n, rooms), bool); is_door[:, 1:] = rank < doors
        depth = np.zeros((n, rooms), np.int16); need = np.zeros((n, rooms), np.int16)
        region = np.zeros((n, rooms), np.int16); did = np.cumsum(is_door, axis=1)      # 扉 j の向こうが区画 j+1
        for i in range(1, rooms):
            p = parent[:, i]
            depth[:, i] = depth[ar, p] + 1; need[:, i] = need[ar, p] + is_door[:, i]
            region[:, i] = np.where(is_door[:, i], did[:, i], region[ar, p])
        if exit_rule == "far":
            ex = depth.argmax(1)
        else:
            ex = 1 + np.floor(g[6].random(n) * (rooms - 1)).astype(int)
        child = np.nonzero(is_door)[1].reshape(n, doors)              # 扉 j の向こう側の部屋
        links = np.zeros((n, loops, 2), int)                          # 足した通り道の両端の部屋
        for q in range(loops):
            u = g[5].random((n, 2)); x = np.floor(u[:, 0] * rooms).astype(int)
            y = (x + 1 + np.floor(u[:, 1] * (rooms - 1)).astype(int)) % rooms
            links[:, q] = np.stack([x, y], 1)
            lo = np.minimum(region[ar, x], region[ar, y]); hi = np.maximum(region[ar, x], region[ar, y])
            region = np.where(region == hi[:, None], lo[:, None], region)
        ea = region[ar[:, None], parent[ar[:, None], child]]; eb = region[ar[:, None], child]
        L = dict(parent=parent, region=region, child=child, ea=ea, eb=eb, exit=ex, xreg=region[ar, ex],
                 need=need[ar, ex], depth=depth[ar, ex], links=links, rooms=rooms, doors=doors)
    else:
        L = dict(layout); region, ea, eb, ex = L["region"], L["ea"], L["eb"], L["exit"]; rooms, doors = L["rooms"], L["doors"]
    u = g[2].random((n, KEY_DRAW))
    if place == "random":
        kroom = np.floor(u[:, :keys] * (rooms - 1)).astype(int); kroom += kroom >= ex[:, None]
    else:
        v = g[2].random((n, KEY_DRAW)); kroom = np.zeros((n, keys), int)
        got = np.zeros((n, doors + 1), bool); got[:, 0] = True; order = np.zeros((n, doors), int)
        for j in range(doors):
            room_ok = got[ar[:, None], region]; room_ok[ar, ex] = False
            kroom[:, j] = pick(room_ok, u[:, j])
            side = got[ar[:, None], ea] ^ got[ar[:, None], eb]
            d = pick(side, v[:, j]); order[:, j] = d
            got[ar, ea[ar, d]] = True; got[ar, eb[ar, d]] = True
        L["order"] = order
    c = g[3].random((n, 2, KEY_DRAW))
    dcol = np.argsort(c[:, 0, :doors], axis=1) % colors               # 色の数をそろえてでたらめに割り当てる
    kcol = np.tile(np.arange(keys) % colors, (n, 1)) if place == "random" else np.take_along_axis(dcol, L["order"], 1)
    L.update(kroom=kroom, kreg=region[ar[:, None], kroom], kcol=kcol, dcol=dcol, keys=keys, colors=colors,
             oneway=np.floor(g[4].random(n) * doors).astype(int))
    return L


def pick(ok, u):
    """1枚ごとに、ok の列の中から u で1つ選ぶ"""
    c = ok.cumsum(1); return (c > np.floor(u * c[:, -1])[:, None]).argmax(1)


def take(L, i):
    """面 i だけを取り出す"""
    return {k: (v[i] if isinstance(v, np.ndarray) else v) for k, v in L.items()}


# ---- 全部の開け方を調べる ----
def solve(L, oneway=False, play=True, count=False):
    """1枚ごとに全部の開け方を調べる。oneway＝True なら扉 L["oneway"] を、通ると戻れない扉にする（輪なしの面だけ）。
    返り値：ok（出口に着ける開け方がある）、trap（詰む開け方がある）。
    play＝True なら、開けられる扉から同じ割合で1枚ずつ選ぶ遊び方の、p（詰む割合）、
    lost（t枚目を開けて、もう出口に着けなくなった割合［面×扉の数+1］）、end（t枚開けた所で開けられる扉がなくなった割合）、
    same（もう出口に着けなくなったのと同時に、開けられる扉もなくなった割合）。
    count＝True なら、orders（終わるまでの開ける順の数）、states（着ける S の数）"""
    n = len(L["exit"]); parts = [solve_part(take(L, slice(i, i + CHUNK)), oneway, play, count) for i in range(0, n, CHUNK)]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def solve_part(L, oneway, play, count):
    n, D, C = len(L["exit"]), L["doors"], L["colors"]; ar = np.arange(n); full = 1 << D
    ea, eb = (1 << L["ea"].astype(np.int32)).T, (1 << L["eb"].astype(np.int32)).T
    xb = 1 << L["xreg"].astype(np.int32)
    inkey = np.zeros((C, D + 1, n), np.int8)                          # 色・区画ごとの鍵の数
    for k in range(L["keys"]):
        inkey[L["kcol"][:, k], L["kreg"][:, k], ar] += 1
    dcol = L["dcol"].T; w = L["oneway"]
    behind = np.zeros((D, n), bool)                                   # 扉 d が一方通行の扉の向こうにあるか
    if oneway:
        par = np.zeros((D + 1, n), int); par[1:] = L["ea"].T
        for d in range(D):
            behind[d] = (par[d + 1] == w + 1) | ((par[d + 1] > 0) & behind[np.maximum(par[d + 1] - 1, 0), ar])
    reach = np.zeros((full, n), bool); reach[0] = True
    seen = np.zeros((full, n), np.int32); seen[0] = 1                 # 着いた区画の印
    goal = np.zeros((full, n), bool); mv = np.zeros((full, n), np.int32)      # mv＝次に開けられる扉の印
    for S in range(full):
        r = reach[S]
        if not r.any():
            continue
        got = seen[S]; goal[S] = r & ((got & xb) != 0); live = r & ~goal[S]
        have = np.zeros((C, n), np.int8)
        for a in range(D + 1):
            on = (got >> a) & 1
            for c in range(C):
                have[c] += (inkey[c, a] * on).astype(np.int8)
        for d in range(D):
            if S >> d & 1:
                have[dcol[d], ar] -= 1
        for d in range(D):
            if S >> d & 1:
                continue
            can = live & (((got & ea[d]) != 0) ^ ((got & eb[d]) != 0)) & (have[dcol[d], ar] > 0)
            if oneway:
                can &= behind[d] | ((S >> w) & 1 == 0)
            T = S | 1 << d; mv[S] |= can.astype(np.int32) << d
            seen[T] = np.where(can, got | ea[d] | eb[d], seen[T]); reach[T] |= can
    can_goal = goal.copy()
    for S in range(full - 1, -1, -1):
        for d in range(D):
            if not S >> d & 1:
                can_goal[S] |= ((mv[S] >> d) & 1).astype(bool) & can_goal[S | 1 << d]
    out = dict(ok=can_goal[0], trap=(reach & ~can_goal).any(0) & can_goal[0])
    if play:
        P = np.zeros((full, n)); P[0] = 1; lost = np.zeros((n, D + 1)); end = np.zeros((n, D + 1)); same = np.zeros(n)
        for S in range(full):
            m = mv[S]; t = bin(S).count("1"); k = np.zeros(n)
            for d in range(D):
                k += (m >> d) & 1
            end[:, t] += np.where((k == 0) & ~goal[S], P[S], 0)
            q = P[S] / np.maximum(k, 1)
            for d in range(D):
                if not S >> d & 1:
                    x = q * ((m >> d) & 1); T = S | 1 << d; P[T] += x
                    now = np.where(can_goal[S] & ~can_goal[T], x, 0)
                    lost[:, t + 1] += now; same += np.where(mv[T] == 0, now, 0)
        out.update(p=end.sum(1), lost=lost, end=end, same=same)
    if count:
        W = np.zeros((full, n), np.int64); W[0] = 1; tot = np.zeros(n, np.int64)
        for S in range(full):
            tot += np.where(mv[S] == 0, W[S], 0)
            for d in range(D):
                if not S >> d & 1:
                    W[S | 1 << d] += W[S] * ((mv[S] >> d) & 1)
        out.update(orders=tot, states=reach.sum(0))
    return out


def usable(L, R):
    """この場で「面」と数えるもの：出口までに扉が1つ以上あり、出口に着ける開け方が1つはある"""
    return (L["xreg"] != 0) & R["ok"]


def field_check():
    """共通の場の確かめの値を出す"""
    L = make_levels(); R = solve(L, count=True); u = usable(L, R); t = u & R["trap"]; a = np.arange(DOORS + 1)
    return dict(parent1=L["parent"][0, 1:].tolist(), door_rooms1=L["child"][0].tolist(), key_rooms1=L["kroom"][0].tolist(),
                exit1=int(L["exit"][0]), exit_first5=L["exit"][:5].tolist(), need_first5=L["need"][:5].tolist(),
                ok_first10=R["ok"][:10].astype(int).tolist(), trap_first10=t[:10].astype(int).tolist(),
                n_nodoor=int((L["xreg"] == 0).sum()), n_nosol=int(((L["xreg"] != 0) & ~R["ok"]).sum()),
                n_use=int(u.sum()), n_trap=int(t.sum()), trap_share=float(R["trap"][u].mean() * 100),
                depth_mean=float(L["depth"].mean()), need_mean=float(L["need"][u].mean()),
                start_keys_mean=float((L["kreg"][u] == 0).sum(1).mean()), p_mean=float(R["p"][t].mean() * 100),
                lost_mean=float((R["lost"][t] * a).sum() / R["lost"][t].sum()),
                orders_mean=float(R["orders"][u].mean()), states_mean=float(R["states"][u].mean()))


def rounded(d):
    return {k: (round_half_up(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


if __name__ == "__main__":
    got = field_check(); r = rounded(got)
    for k, v in got.items():
        print(k, v, "→", r[k])
    print("all_equal", r == FIELD_EXPECTED)
