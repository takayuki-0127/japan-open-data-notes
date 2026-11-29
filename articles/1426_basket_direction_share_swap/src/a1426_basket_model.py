"""架空のスーパーの買い物のかご（作成者が置いた売れやすさ・結びついた組からの乱数）"""
import numpy as np

# 売れやすさの順（1番目がいちばん売れやすい）。名前は架空の店の一般の品名
NAMES = ["牛乳", "卵", "食パン", "バナナ", "豆腐", "シリアル", "納豆", "玉ねぎ", "にんじん", "じゃがいも",
         "鶏肉", "ジャム", "豚肉", "キャベツ", "トマト", "お茶", "ひき肉", "しょうゆ", "もやし", "ねぎ",
         "きゅうり", "パスタ", "りんご", "チーズ", "レタス", "米", "みそ", "カレールー", "ハム", "ピーマン",
         "ツナ缶", "鮭", "ポテトチップス", "炭酸水", "そば", "マヨネーズ", "コーヒー豆", "しめじ", "冷凍うどん", "バター",
         "大根", "オレンジジュース", "ちくわ", "アイス", "パスタソース", "ほうれん草", "えのき", "コーヒーフィルター", "せんべい", "福神漬け",
         "ごま", "かまぼこ", "さつまいも", "わかめ", "天かす", "れんこん", "紅茶", "はちみつ", "たこ焼き粉", "レモン"]
NAMES = NAMES + [f"品{k:03d}" for k in range(len(NAMES) + 1, 201)]  # 61番目からは名前を付けない品
K = len(NAMES)
# 本当に結びついた組（売れやすさの順の番号、前→後）。前の品が入ったかごに後の品がなければ、確率 q で後の品を足す
PAIRS = [(1, 6), (3, 12), (5, 20), (10, 40), (15, 25), (22, 45), (28, 50), (35, 55), (37, 48), (57, 60), (80, 150), (120, 190)]


SMAX = 30  # 1つのかごの品数の上限


def popularity(s):
    w = 1.0 / np.arange(1, K + 1) ** s
    return w / w.sum()


def make_baskets(rng, N, s=1.0, lam=3.0, q=0.2, pairs=PAIRS, reverse=False):
    """N 個のかご。品を 1＋（平均 lam の数の乱数）回、売れやすさに比例して選ぶ（同じ品が重なれば1つと数える）。"""
    p = popularity(s)
    sizes = np.minimum(1 + rng.poisson(lam, N), SMAX)
    items = rng.choice(K, sizes.sum(), p=p)
    X = np.zeros((N, K), bool)
    X[np.repeat(np.arange(N), sizes), items] = True
    for a, b in pairs:
        a, b = a - 1, b - 1
        if reverse:
            a, b = b, a
        add = X[:, a] & ~X[:, b] & (rng.random(N) < q)
        X[:, b] |= add
    return X


def counts(X):
    Xf = X.astype(np.float64)
    co = np.rint(Xf.T @ Xf).astype(np.int64)
    n = np.diag(co).copy()
    return co, n
