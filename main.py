# ソシャゲのガチャを引いて、星4のカードを作るために必要なガチャの引く回数を求める

# ガチャ1回あたりの該当カードを引く確率
# 星3: 2.00%
# 星2: 3.00%
# 星1: 10.00%
# ガチャを50回引くごとに1回、以下の特別枠からカードを引く
# 星3: 100.00%

# 星Nが5枚そろうと星N+1を1枚に交換できる。
# ガチャを引いて、星4のカードを1枚作りたい

# X回引いた場合にY%の確率で星4が1枚(以上)できるかを、x-yのグラフで表示してほしい
# 再利用性向上のため、各カードの引く確率は定数として定義しておく

# - 50.0%: 107回
# - 90.0%: 150回
# - 95.0%: 157回
# - 99.0%: 200回

from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Dict, List, Tuple

# 通常枠の排出率
PROB_STAR3 = 0.02
PROB_STAR2 = 0.03
PROB_STAR1 = 0.10

# 特別枠の仕様
SPECIAL_PULL_INTERVAL = 50
SPECIAL_PROB_STAR3 = 1.00

# 星Nを星N+1へ交換するために必要な枚数
UPGRADE_COUNT = 5

# 実行時のデフォルト設定
DEFAULT_MAX_PULLS = 1000
DEFAULT_OUTPUT_PATH = "star4_probability_curve.png"

State = Tuple[int, int, int]
Curve = List[Tuple[int, float]]


def validate_probabilities() -> None:
    """確率定数の整合性を確認する。"""
    normal_total = PROB_STAR1 + PROB_STAR2 + PROB_STAR3
    if not (0.0 <= normal_total <= 1.0):
        raise ValueError(
            "通常枠の確率合計が0.0〜1.0の範囲外です: "
            f"{normal_total:.6f}"
        )
    if not (0.0 <= SPECIAL_PROB_STAR3 <= 1.0):
        raise ValueError(
            "特別枠の星3確率が0.0〜1.0の範囲外です: "
            f"{SPECIAL_PROB_STAR3:.6f}"
        )


def normalize_state(star1: int, star2: int, star3: int) -> Tuple[State, bool]:
    """
    下位レアを自動で上位レアへ交換し、状態を正規化する。
    交換後に星4を1枚以上作れた場合は成功扱いにする。
    """
    star2 += star1 // UPGRADE_COUNT
    star1 %= UPGRADE_COUNT

    star3 += star2 // UPGRADE_COUNT
    star2 %= UPGRADE_COUNT

    if star3 >= UPGRADE_COUNT:
        return (0, 0, 0), True

    return (star1, star2, star3), False


def transition_distribution(pull_count: int) -> Dict[int, float]:
    """
    指定回数目のガチャで出るカード種別の確率分布を返す。

    戻り値のキー:
    - 0: 該当カードなし
    - 1: 星1
    - 2: 星2
    - 3: 星3
    """
    if pull_count % SPECIAL_PULL_INTERVAL == 0:
        return {
            3: SPECIAL_PROB_STAR3,
            0: 1.0 - SPECIAL_PROB_STAR3,
        }

    normal_other = 1.0 - (PROB_STAR1 + PROB_STAR2 + PROB_STAR3)
    return {
        1: PROB_STAR1,
        2: PROB_STAR2,
        3: PROB_STAR3,
        0: normal_other,
    }


def apply_card(state: State, card_tier: int) -> Tuple[State, bool]:
    """1枚カードを引いたときの次状態と成功有無を返す。"""
    if card_tier == 0:
        return state, False

    star1, star2, star3 = state
    if card_tier == 1:
        star1 += 1
    elif card_tier == 2:
        star2 += 1
    elif card_tier == 3:
        star3 += 1
    else:
        raise ValueError(f"不正なカードティア: {card_tier}")

    return normalize_state(star1, star2, star3)


def calculate_star4_probability_curve(max_pulls: int) -> Curve:
    """
    X回引いたときに星4を1枚以上作れる累積確率(%)を返す。

    DPで「未達成状態の確率質量」を更新し続けることで厳密に計算する。
    """
    if max_pulls <= 0:
        raise ValueError("max_pullsは1以上で指定してください。")

    states: Dict[State, float] = {(0, 0, 0): 1.0}
    success_probability = 0.0
    curve: Curve = []

    for pull_count in range(1, max_pulls + 1):
        dist = transition_distribution(pull_count)
        next_states: Dict[State, float] = defaultdict(float)

        for state, state_prob in states.items():
            for card_tier, card_prob in dist.items():
                if card_prob == 0.0:
                    continue

                branch_prob = state_prob * card_prob
                next_state, success = apply_card(state, card_tier)
                if success:
                    success_probability += branch_prob
                else:
                    next_states[next_state] += branch_prob

        states = dict(next_states)
        curve.append((pull_count, success_probability * 100.0))

    return curve


def find_required_pulls(curve: Curve, target_percent: float) -> int | None:
    """指定確率以上に到達する最小ガチャ回数を返す。"""
    for pulls, probability in curve:
        if probability >= target_percent:
            return pulls
    return None


def plot_curve(curve: Curve, output_path: str) -> None:
    """x-yグラフを画像として保存する。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x_values = [x for x, _ in curve]
    y_values = [y for _, y in curve]

    plt.figure(figsize=(10, 6))
    plt.plot(x_values, y_values, linewidth=2)
    plt.title("Probability of Obtaining >=1 Star4 vs Pull Count")
    plt.xlabel("Pull Count")
    plt.ylabel("Probability (%)")
    plt.ylim(0, 100)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ガチャ回数ごとの星4作成確率カーブを計算して可視化する"
    )
    parser.add_argument(
        "--max-pulls",
        type=int,
        default=DEFAULT_MAX_PULLS,
        help=f"計算する最大ガチャ回数 (default: {DEFAULT_MAX_PULLS})",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_PATH,
        help=f"出力グラフ画像パス (default: {DEFAULT_OUTPUT_PATH})",
    )
    args = parser.parse_args()

    validate_probabilities()
    curve = calculate_star4_probability_curve(args.max_pulls)
    plot_curve(curve, args.output)

    print(f"グラフを出力しました: {args.output}")

    for target in (50.0, 90.0, 95.0, 99.0):
        required = find_required_pulls(curve, target)
        if required is None:
            print(
                f"{target:.1f}%に到達するには、"
                f"{args.max_pulls}回を超えるガチャが必要です。"
            )
        else:
            print(f"{target:.1f}%到達に必要な最小回数: {required}回")


if __name__ == "__main__":
    main()
