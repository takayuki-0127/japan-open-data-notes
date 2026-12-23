"""共通：フォント・保存先・合奏のそろいの共通の場（場の種3393）"""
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
PURPLE, BROWN = "#7b5ea7", "#7a5a2f"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 共通の場（場の種3393） ----------------
# 架空の合奏。1拍に1回ずつ、全員が音を出す。時刻は「本来の時刻」（ずれのない拍の時刻）からのずれをミリ秒で持つ（＋は遅い）。
#   次の拍の時刻 ＝ いまの拍の時刻 ＋ 直す割合 ×（合わせる相手の時刻 − 自分の時刻）＋ 自分のぶれ
# 0拍目は全員そろっている（ずれ0）。本来の時刻はだれにも分からない（合わせる相手は人だけ）。
FIELD_SEED = 3393
RUNS = 4000                              # 回の数（どの決まりでも同じ回は同じぶれを使う）
BEATS = 300                              # 1回の拍の数
FIRST = 101                              # 数え始める拍（1〜100拍は、広がりきるまでとして除く。101〜300拍の200拍を数える）
PEOPLE = 12                              # 主な人数（番号は1から。並びの順でもある）
SHAKE = 10.0                             # 1拍ごとの自分のぶれの標準偏差（ミリ秒）
SHARE = 0.4                              # 主な直す割合

FIELD_EXPECTED = {             # field_check() の値を四捨五入で小数4桁にしたもの
    "run1_beat1_first4_noise": [0.4166, 1.4989, -0.9789, 0.4028],
    "run1_person1_first4_noise": [0.4166, -0.8936, 0.6959, 2.0098],
    "noise_sd": 0.9995,
    "all_run1_beat2_first3": [-6.4259, 30.99, -8.7156],
    "all_gap": 40.6972,
    "front_run1_beat2_first3": [-4.7706, 32.6453, -2.7312],
    "front_gap": 75.9016,
    "ring_run1_beat2_first3": [-4.2669, 29.8544, -4.9233],
    "ring_gap": 53.8331,
    "lead_gap": 40.6972,
    "lead_beat200_off": 137.7137,
    "all_beat200_off": 40.6873,
    "all_share10_gap": 74.6614,
    "all_2people_gap": 14.0932,
    "front_4people_gap": 32.7322,
    "slow_beat200_sec": 1.6162,
    "rule_range12": 3.2585,
    "rule_gap12": 40.7307,
    "rule_gap2": 14.1047,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def mean_band(v):
    """回ごとの値 v の平均と、確かさの幅（平均±1.96×標準偏差÷√回数）"""
    v = np.asarray(v, float); m = v.mean(); h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def ratio_band(a, b):
    """同じ回で対にした値 a・b の、平均どうしの割り算と幅。回を1つの単位にする"""
    a, b = np.asarray(a, float), np.asarray(b, float); r = a.sum() / b.sum()
    h = 1.96 * (a - r * b).std(ddof=1) / abs(b.mean()) / np.sqrt(len(a))
    return float(r), float(r - h), float(r + h)


def boot_band(fn, *cols, reps=1000):
    """回ごとの値の列 cols から fn(選んだ列...) で出す値と、回を選び直した引き直しの幅（2.5〜97.5%、引き直しの種1）"""
    c = [np.asarray(x) for x in cols]; g = np.random.default_rng(1); n = len(c[0]); r = np.empty(reps)
    for b in range(reps):
        i = g.integers(0, n, n); r[b] = fn(*[x[i] for x in c])
    return float(fn(*c)), float(np.quantile(r, .025)), float(np.quantile(r, .975))


# ---- 乱数 ----
def make_noise(seed=FIELD_SEED, beats=BEATS, runs=RUNS, people=PEOPLE, shape="hill", part=0):
    """自分のぶれ［拍×人×回］。平均0・標準偏差1（ミリ秒にするときは play が 10 を掛ける）。人数の少ない場は頭の人から使う。
    hill：左右対称の山の形（主）。確かめ用に、flat：±√3 の間で均しい、tails：10回に1回は散らばりが3倍、
    alike：同じ人の前の拍のぶれとの相関が0.5、shared：同じ拍のほかの人のぶれとの相関が0.5。どれも標準偏差は1"""
    g = np.random.default_rng([seed, part]); size = (beats, people, runs)
    if shape == "flat":
        return (np.random.default_rng([seed, 5]).random(size) * 2 - 1) * np.sqrt(3)
    z = g.standard_normal(size)
    if shape == "tails":
        big = np.random.default_rng([seed, 6]).random(size) < 0.1
        return z * np.where(big, 3, 1) / np.sqrt(1.8)
    if shape == "alike":
        for k in range(1, beats):
            z[k] = 0.5 * z[k - 1] + np.sqrt(0.75) * z[k]
    if shape == "shared":
        z = np.sqrt(0.5) * z + np.sqrt(0.5) * np.random.default_rng([seed, 7]).standard_normal((beats, 1, runs))
    return z


# ---- 合わせる相手 ----
def partner(x, to):
    """合わせる相手の時刻［人×回］。x は聞いた時刻［人×回］
    all：全員の平均（自分も入れる）　others：自分を除いた平均　lead：1人目（1人目はだれにも合わせない）
    front：並びの1つ前の人（1人目はだれにも合わせない）　ring：輪の両隣の2人の平均　slow・fast：いちばん遅い人・早い人
    two：半分ずつの2組。組の1人目どうしは相手の組の1人目に、ほかの人は自分の組の平均（1人目も自分も入れる）に合わせる
    two_both：two と同じで、組の1人目は「自分の組の平均」と「相手の組の1人目」の真ん中に合わせる
    apart：2組が自分の組の平均だけに合わせる（組どうしは合わせない）"""
    n = len(x)
    if to == "all":
        return x.mean(0, keepdims=True)
    if to == "others":
        return (x.sum(0, keepdims=True) - x) / (n - 1)
    if to == "lead":
        return x[:1]
    if to == "front":
        return np.concatenate([x[:1], x[:-1]])
    if to == "ring":
        return (np.roll(x, 1, 0) + np.roll(x, -1, 0)) / 2
    if to == "slow":
        return x.max(0, keepdims=True)
    if to == "fast":
        return x.min(0, keepdims=True)
    h = n // 2; a, b = x[:h].mean(0), x[h:].mean(0); p = np.empty_like(x); p[:h] = a; p[h:] = b
    if to == "two":
        p[0] = x[h]; p[h] = x[0]
    elif to == "two_both":
        p[0] = (a + x[h]) / 2; p[h] = (b + x[0]) / 2
    elif to != "apart":
        raise ValueError(to)
    return p


# ---- 合奏を流す ----
def play(noise, to="all", share=SHARE, people=None, back=1, own_now=False, scale=None, late=None, hand=None, beats=None):
    """noise［拍×人×回］：自分のぶれ　　share：直す割合。数か、人ごとの列［人］
    people：頭から何人を使うか　　back：何拍前のずれを見て直すか（1＝いまの拍。2＝その1つ前の拍）
    own_now：True なら、相手だけ back 拍前の時刻で、自分はいまの拍の時刻（どちらも本来の拍の長さは引いてある）
    scale：人ごとのぶれの倍率［人］　　late＝(拍, 人の番号, ミリ秒)：その拍だけ、その人の時刻に足す（次の拍はその時刻から進む）
    hand［拍×人×回］：その拍の音だけに付くぶれ（ミリ秒。次の拍へは残らない）。渡すと、聞く時刻も数える時刻もこの分を足したもの
    返り値：時刻［拍＋1×人×回］（0番目が0拍目）"""
    z = noise[:beats, :people]; beats, n, runs = z.shape
    g = np.reshape(share, (-1, 1)) if np.ndim(share) else share
    s = SHAKE * (1 if scale is None else np.reshape(scale, (-1, 1)))
    x = np.zeros((beats + 1, n, runs)); out = x if hand is None else np.zeros_like(x)
    for k in range(beats):
        if k + 1 - back >= 0:
            seen = out[k + 1 - back]; x[k + 1] = x[k] + g * (partner(seen, to) - (out[k] if own_now else seen)) + s * z[k]
        else:
            x[k + 1] = x[k] + s * z[k]
        if late is not None and k + 1 == late[0]:
            x[k + 1, late[1] - 1] += late[2]
        if hand is not None:
            out[k + 1] = x[k + 1] + hand[k, :n]
    return out


# ---- 数える ----
def width(x):
    """拍ごとの、最初の音と最後の音の差［拍＋1×回］（ミリ秒）"""
    return x.max(1) - x.min(1)


def gap(x, first=FIRST):
    """最初と最後の音の差の、101拍目から終わりまでの平均［回］（ミリ秒）"""
    return width(x[first:]).mean(0)


# ---- 式 ----
def normal_range(n, ahead=0.0):
    """左右対称の山の形（標準偏差1）で互いに関わりなくばらつく n 個の、最大−最小の平均。ahead を渡すと、うち1個だけがその分だけ大きい側へずれている"""
    from math import erf
    v = np.linspace(-10, 10 + ahead, 40001); F = lambda c: 0.5 * (1 + np.array([erf((a - c) / 2 ** 0.5) for a in v]))
    p, q = F(0.0), F(float(ahead)); y = 1 - p ** (n - 1) * q - (1 - p) ** (n - 1) * (1 - q)
    return float(((y[1:] + y[:-1]) / 2).sum() * (v[1] - v[0]))


def gap_by_rule(people=PEOPLE, share=SHARE, back=1):
    """全員の平均（か1人目）に合わせるときの、最初と最後の音の差の平均（長く続けたとき）。back は1か2"""
    g = share; v = 1 / (g * (2 - g)) if back == 1 else (1 + g) / ((1 - g) * g * (2 + g))
    return float(SHAKE * v ** 0.5 * normal_range(people))


def cov_by_rule(to="all", people=PEOPLE, share=SHARE, beats=200, scale=None):
    """1拍前だけを見る決まり（slow・fast を除く）の、beats 拍目の時刻のばらつきの表［人×人］（ミリ秒の2乗。式で決まる）"""
    I = np.eye(people); g = np.reshape(share, (-1, 1)) if np.ndim(share) else share
    A = (1 - g) * I + g * partner(I, to); N = np.diag((SHAKE * np.ones(people) * (1 if scale is None else np.asarray(scale))) ** 2)
    C = np.zeros((people, people))
    for _ in range(beats):
        C = A @ C @ A.T + N
    return C


def field_check():
    """共通の場の確かめの値（丸める前）"""
    z = make_noise(); g = {"run1_beat1_first4_noise": z[0, :4, 0].tolist(), "run1_person1_first4_noise": z[:4, 0, 0].tolist(),
                           "noise_sd": float(z.std())}
    for name, to in (("all", "all"), ("front", "front"), ("ring", "ring")):
        x = play(z, to); g[f"{name}_run1_beat2_first3"] = x[2, :3, 0].tolist(); g[f"{name}_gap"] = float(gap(x).mean())
    x = play(z, "lead"); g["lead_gap"] = float(gap(x).mean()); g["lead_beat200_off"] = float(np.sqrt((x[200].mean(0) ** 2).mean()))
    x = play(z); g["all_beat200_off"] = float(np.sqrt((x[200].mean(0) ** 2).mean())); g["all_share10_gap"] = float(gap(play(z, share=0.1)).mean())
    g["all_2people_gap"] = float(gap(play(z, people=2)).mean()); g["front_4people_gap"] = float(gap(play(z, "front", people=4)).mean())
    g["slow_beat200_sec"] = float(play(z, "slow", beats=200)[200].mean() / 1000)
    g["rule_range12"] = normal_range(12); g["rule_gap12"] = gap_by_rule(); g["rule_gap2"] = gap_by_rule(2)
    return g


def rounded(g, nd=4):
    f = lambda z: round_half_up(z, nd) if isinstance(z, float) else z
    return {k: [f(z) for z in v] if isinstance(v, list) else f(v) for k, v in g.items()}


if __name__ == "__main__":
    import json
    raw = field_check(); got = rounded(raw)
    print(json.dumps({"raw": raw, "got": got, "all_equal": got == FIELD_EXPECTED}, ensure_ascii=False, indent=1))
