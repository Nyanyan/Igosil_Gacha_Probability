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

State = Tuple[int, int, int]
Curve = List[Tuple[int, float, float]]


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


def validate_initial_count(value: int, name: str) -> None:
    """初期所持数が妥当か確認する。"""
    if value < 0:
        raise ValueError(f"{name}は0以上で指定してください。")


def calculate_star4_probability_curve(max_pulls: int, initial_state: State) -> Curve:
    """
    X回引いたときに星4を1枚以上作れる累積確率(%)と、
    星3を1枚以上獲得できる累積確率(%)を返す。

    DPで「未達成状態の確率質量」を更新し続けることで厳密に計算する。
    """
    if max_pulls <= 0:
        raise ValueError("max_pullsは1以上で指定してください。")

    normalized_initial_state, initial_success = normalize_state(*initial_state)
    if initial_success:
        return [(pull_count, 100.0, 100.0) for pull_count in range(1, max_pulls + 1)]

    states: Dict[State, float] = {normalized_initial_state: 1.0}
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
        star3_probability = success_probability + sum(
            state_prob for (_, _, star3), state_prob in states.items() if star3 > 0
        )
        curve.append(
            (
                pull_count,
                success_probability * 100.0,
                star3_probability * 100.0,
            )
        )

    return curve


def find_required_pulls(curve: Curve, target_percent: float, value_index: int) -> int | None:
    """指定確率以上に到達する最小ガチャ回数を返す。"""
    for row in curve:
        pulls = row[0]
        probability = row[value_index]
        if probability >= target_percent:
            return pulls
    return None


def plot_curve(curve: Curve, output_path: str | None = None) -> None:
    """x-yグラフを表示し、指定があれば画像として保存する。"""
    import matplotlib.pyplot as plt

    x_values = [x for x, _, _ in curve]
    star4_values = [star4 for _, star4, _ in curve]
    star3_values = [star3 for _, _, star3 in curve]

    plt.figure(figsize=(10, 6))
    plt.plot(x_values, star4_values, linewidth=2, label=">=1 Star4")
    plt.plot(x_values, star3_values, linewidth=2, label=">=1 Star3")
    plt.title("Probability vs Pull Count")
    plt.xlabel("Pull Count")
    plt.ylabel("Probability (%)")
    plt.ylim(0, 100)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150)

    plt.show()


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
        help="出力グラフ画像パス。指定した場合のみ画像を保存します。",
    )
    parser.add_argument(
        "--initial-star1",
        type=int,
        default=0,
        help="計算開始時点で所持している星1対象カード枚数 (default: 0)",
    )
    parser.add_argument(
        "--initial-star2",
        type=int,
        default=0,
        help="計算開始時点で所持している星2対象カード枚数 (default: 0)",
    )
    parser.add_argument(
        "--initial-star3",
        type=int,
        default=0,
        help="計算開始時点で所持している星3対象カード枚数 (default: 0)",
    )
    args = parser.parse_args()

    validate_probabilities()
    validate_initial_count(args.initial_star1, "--initial-star1")
    validate_initial_count(args.initial_star2, "--initial-star2")
    validate_initial_count(args.initial_star3, "--initial-star3")

    initial_state = (args.initial_star1, args.initial_star2, args.initial_star3)
    curve = calculate_star4_probability_curve(args.max_pulls, initial_state)

    for target in (50.0, 90.0, 95.0, 99.0):
        required = find_required_pulls(curve, target, 1)
        if required is None:
            print(
                f"星4 {target:.1f}%に到達するには、"
                f"{args.max_pulls}回を超えるガチャが必要です。"
            )
        else:
            print(f"星4 {target:.1f}%到達に必要な最小回数: {required}回")

    for target in (50.0, 90.0, 95.0, 99.0):
        required = find_required_pulls(curve, target, 2)
        if required is None:
            print(
                f"星3 {target:.1f}%に到達するには、"
                f"{args.max_pulls}回を超えるガチャが必要です。"
            )
        else:
            print(f"星3 {target:.1f}%到達に必要な最小回数: {required}回")

    if args.output:
        print(f"グラフを出力しました: {args.output}")

    plot_curve(curve, args.output)


if __name__ == "__main__":
    main()
