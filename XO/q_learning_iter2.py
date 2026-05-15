import argparse
import pickle
import random
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import gc

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


GRID_SHAPE = (4, 4)
WIN_LINE_LENGTH = 3
X_SIDE = 1
O_SIDE = -1
DRAW = 0
EMPTY = 0


@dataclass
class TrainConfig:
    episodes: int = 50_000
    alpha: float = 0.2
    epsilon: float = 0.15
    first_move_epsilon: float = 0.5
    gamma: float = 0.9
    seed: int = 42
    log_every: int = 1_000
    states_path: Path = Path("saved_states_by_result/possible_states_by_layer.npz")
    output_path: Path = Path("trained_q/q_s_a_iter2.parquet")
    metadata_path: Path = Path("trained_q/q_s_a_iter2_metadata.pkl")
    log_file: Path | None = None
    use_tqdm: bool = True


@dataclass
class EpisodeResult:
    winner: int | None
    length: int


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def parse_args() -> TrainConfig:
    default_base_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description="Train Q(s, a) for modified 4x4 XO without changing notebook learning logic."
    )
    parser.add_argument("--episodes", type=int, default=TrainConfig.episodes)
    parser.add_argument("--alpha", type=float, default=TrainConfig.alpha)
    parser.add_argument("--epsilon", type=float, default=TrainConfig.epsilon)
    parser.add_argument(
        "--first-move-epsilon",
        type=float,
        default=TrainConfig.first_move_epsilon,
    )
    parser.add_argument("--gamma", type=float, default=TrainConfig.gamma)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--log-every", type=int, default=TrainConfig.log_every)
    parser.add_argument(
        "--states-path",
        type=Path,
        default=default_base_dir / TrainConfig.states_path,
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=default_base_dir / TrainConfig.output_path,
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=default_base_dir / TrainConfig.metadata_path,
    )
    parser.add_argument("--log-file", type=Path, default=None)
    parser.add_argument("--no-tqdm", action="store_true")

    args = parser.parse_args()

    return TrainConfig(
        episodes=args.episodes,
        alpha=args.alpha,
        epsilon=args.epsilon,
        first_move_epsilon=args.first_move_epsilon,
        gamma=args.gamma,
        seed=args.seed,
        log_every=args.log_every,
        states_path=args.states_path,
        output_path=args.output_path,
        metadata_path=args.metadata_path,
        log_file=args.log_file,
        use_tqdm=not args.no_tqdm,
    )


def configure_output(config: TrainConfig) -> None:
    if config.log_file is None:
        return

    config.log_file.parent.mkdir(parents=True, exist_ok=True)
    log_stream = config.log_file.open("a", buffering=1)
    sys.stdout = Tee(sys.stdout, log_stream)
    sys.stderr = Tee(sys.stderr, log_stream)


def build_win_patterns(grid_shape=GRID_SHAPE, win_line_length=WIN_LINE_LENGTH):
    clear_grid = np.zeros(shape=grid_shape, dtype=np.int8)
    win_patterns = []

    for i in range(grid_shape[0]):
        for j in range(grid_shape[1]):
            for x_d, y_d in [(1, 0), (0, 1), (1, 1)]:
                if (
                    i + (win_line_length - 1) * x_d >= clear_grid.shape[0]
                    or j + (win_line_length - 1) * y_d >= clear_grid.shape[1]
                ):
                    continue

                win_grid = clear_grid.copy()
                for k in range(win_line_length):
                    win_grid[i + k * x_d, j + k * y_d] = 1

                win_patterns.append(win_grid)
                if x_d == 1 and y_d == 1:
                    win_patterns.append(np.fliplr(win_grid))

    return win_patterns


WIN_PATTERNS = build_win_patterns()
CLEAR_GRID = np.zeros(shape=GRID_SHAPE, dtype=np.int8)


def check_is_terminal_win(state, terminal_states_patterns):
    x_state = (state == X_SIDE).astype(np.int8)
    o_state = (state == O_SIDE).astype(np.int8)

    for pattern in terminal_states_patterns:
        pattern = np.asarray(pattern)
        if np.all(x_state[pattern == 1] == 1):
            return X_SIDE

    for pattern in terminal_states_patterns:
        pattern = np.asarray(pattern)
        if np.all(o_state[pattern == 1] == 1):
            return O_SIDE

    return None


def check_is_terminal_full(state):
    return bool(np.all(state != EMPTY))


def check_is_terminal(state, terminal_states_patterns=WIN_PATTERNS):
    winner = check_is_terminal_win(state, terminal_states_patterns)
    if winner in (X_SIDE, O_SIDE):
        return winner
    if check_is_terminal_full(state):
        return DRAW
    return None


def get_possible_moves(state):
    return [tuple(index) for index in np.argwhere(state == EMPTY)]


def load_state_layers(states_path: Path):
    loaded = np.load(states_path)
    return [loaded[f"layer_{idx}"] for idx in range(len(loaded.files))]


def print_layers_summary(state_layers):
    print("Loaded non-terminal state layers:")
    for idx, layer in enumerate(state_layers):
        print(f"  layer={idx:02d} shape={layer.shape}")


def init_q_s_a(state_layers, terminal_q_value=0):
    q_s_a = {}

    for layer_indx, state_layer in enumerate(state_layers):
        for state_indx, state in enumerate(state_layer):
            possible_moves = get_possible_moves(state)
            if len(possible_moves) == 0:
                break
            for possible_move in possible_moves:
                q_s_a[(layer_indx, state_indx, possible_move)] = terminal_q_value

    return q_s_a


def get_state_by_indx(state_layers, layer_indx, state_indx):
    return state_layers[layer_indx][state_indx]


def random_argmax(actions_value):
    max_value = max(actions_value.values())
    best_actions = [
        action
        for action, value in actions_value.items()
        if value == max_value
    ]
    return random.choice(best_actions)


def policy(state_layers, layer_indx, state_indx, q_s_a, epsilon=0.0):
    state = get_state_by_indx(state_layers, layer_indx, state_indx)
    possible_moves = get_possible_moves(state)

    actions_value = {
        move: q_s_a[(layer_indx, state_indx, move)]
        for move in possible_moves
    }

    if random.random() < epsilon:
        return random.choice(possible_moves)

    return random_argmax(actions_value)


def get_index_by_state(state_layers, layer_indx, state, board_orientation):
    states_for_lookup = state_layers[layer_indx]
    matches = np.where(
        np.all(states_for_lookup == state * board_orientation, axis=(1, 2))
    )[0]

    if len(matches) == 0:
        raise ValueError(f"State not found in layer {layer_indx}")

    return matches[0]


def update_q_value(q_s_a, key, target, alpha):
    q_s_a[key] += alpha * (target - q_s_a[key])


def update_terminal_result(
    q_s_a,
    current_key,
    previous_key,
    current_reward,
    previous_reward,
    alpha,
):
    update_q_value(q_s_a, current_key, current_reward, alpha)
    update_q_value(q_s_a, previous_key, previous_reward, alpha)


def update_bootstrap(
    q_s_a,
    previous_key,
    next_key,
    reward,
    gamma,
    alpha,
):
    target = reward + gamma * q_s_a[next_key]
    update_q_value(q_s_a, previous_key, target, alpha)


def get_unlucky_probability(board_state, move_side, board_orientation):
    if move_side != board_orientation:
        return 0

    return 1 / (len(get_possible_moves(board_state)) + 1)


def apply_move_or_unlucky(
    board_state,
    action,
    move_side,
    board_orientation,
    layer_index,
):
    p_unlucky_move = get_unlucky_probability(
        board_state,
        move_side,
        board_orientation,
    )

    if random.random() >= p_unlucky_move:
        board_state[action] = move_side
        winner = check_is_terminal(board_state, WIN_PATTERNS)
        layer_index += 1
    else:
        board_orientation *= -1
        winner = None

    return board_orientation, layer_index, winner


def run_episode(q_s_a, state_layers, config: TrainConfig) -> EpisodeResult:
    layers_count = len(state_layers)
    reward_win, reward_lose, reward_draw = 1, -1, 0

    board_orientation = 1
    layer_index = 0
    board_state = CLEAR_GRID.copy()
    move_side = X_SIDE

    action = policy(
        state_layers,
        0,
        0,
        q_s_a,
        epsilon=config.first_move_epsilon,
    )
    q_s_a_key = (0, 0, action)

    board_orientation, layer_index, winner = apply_move_or_unlucky(
        board_state=board_state,
        action=action,
        move_side=move_side,
        board_orientation=board_orientation,
        layer_index=layer_index,
    )

    q_s_a_key_previous = q_s_a_key
    move_side *= -1

    next_state_index = get_index_by_state(
        state_layers,
        layer_index,
        board_state,
        board_orientation,
    )

    while layer_index < layers_count:
        episode_states_index = next_state_index

        action = policy(
            state_layers,
            layer_index,
            episode_states_index,
            q_s_a,
            config.epsilon,
        )

        q_s_a_key = (layer_index, episode_states_index, action)

        board_orientation, layer_index, winner = apply_move_or_unlucky(
            board_state=board_state,
            action=action,
            move_side=move_side,
            board_orientation=board_orientation,
            layer_index=layer_index,
        )

        if winner == move_side:
            update_terminal_result(
                q_s_a=q_s_a,
                current_key=q_s_a_key,
                previous_key=q_s_a_key_previous,
                current_reward=reward_win,
                previous_reward=reward_lose,
                alpha=config.alpha,
            )
            break

        elif winner == DRAW:
            update_terminal_result(
                q_s_a=q_s_a,
                current_key=q_s_a_key,
                previous_key=q_s_a_key_previous,
                current_reward=reward_draw,
                previous_reward=reward_draw,
                alpha=config.alpha,
            )
            break

        elif winner is None:
            next_state_index = get_index_by_state(
                state_layers,
                layer_index,
                board_state,
                board_orientation,
            )

            greedy_action = policy(
                state_layers,
                layer_index,
                next_state_index,
                q_s_a,
                epsilon=0,
            )

            q_s_a_key_next = (
                layer_index,
                next_state_index,
                greedy_action,
            )

            update_bootstrap(
                q_s_a=q_s_a,
                previous_key=q_s_a_key_previous,
                next_key=q_s_a_key_next,
                reward=reward_draw,
                gamma=config.gamma,
                alpha=config.alpha,
            )

        else:
            raise ValueError(f"Unexpected winner value: {winner}")

        q_s_a_key_previous = q_s_a_key
        move_side *= -1

    return EpisodeResult(winner=winner, length=layer_index)


def q_values_sum(q_s_a):
    return float(sum(q_s_a.values()))


def q_values_stats(q_s_a):
    values = q_s_a.values()
    total = 0.0
    below_min_count = 0
    above_max_count = 0
    min_value = float("inf")
    max_value = float("-inf")

    for value in values:
        total += value
        if value < -1.1:
            below_min_count += 1
        if value > 1.1:
            above_max_count += 1
        if value < min_value:
            min_value = value
        if value > max_value:
            max_value = value

    return {
        "sum": float(total),
        "below_minus_1_1_count": below_min_count,
        "above_1_1_count": above_max_count,
        "min": float(min_value),
        "max": float(max_value),
    }


def format_rate(count, total):
    if total == 0:
        return 0.0
    return count / total


def log_window_stats(
    episode,
    window_results,
    window_lengths,
    q_stats,
    previous_q_sum,
    window_started_at,
):
    games_count = sum(window_results.values())
    elapsed = time.perf_counter() - window_started_at
    avg_length = float(np.mean(window_lengths)) if window_lengths else 0.0
    q_sum = q_stats["sum"]
    q_delta = q_sum - previous_q_sum

    print(
        " | ".join(
            [
                f"episode={episode:,}",
                f"X_win_rate={format_rate(window_results[X_SIDE], games_count):.4f}",
                f"O_win_rate={format_rate(window_results[O_SIDE], games_count):.4f}",
                f"draw_rate={format_rate(window_results[DRAW], games_count):.4f}",
                f"avg_len_last_{games_count}={avg_length:.2f}",
                f"q_sum={q_sum:.6f}",
                f"q_sum_delta={q_delta:.6f}",
                f"q_min={q_stats['min']:.6f}",
                f"q_max={q_stats['max']:.6f}",
                f"q_lt_-1.1={q_stats['below_minus_1_1_count']:,}",
                f"q_gt_1.1={q_stats['above_1_1_count']:,}",
                f"time_last_{games_count}={elapsed:.2f}s",
            ]
        )
    )


def train(q_s_a, state_layers, config: TrainConfig):
    previous_q_sum = q_values_stats(q_s_a)["sum"]
    window_started_at = time.perf_counter()
    window_results = Counter()
    window_lengths = []
    started_at = time.perf_counter()

    episodes_iter = range(1, config.episodes + 1)
    if tqdm is not None and config.use_tqdm:
        episodes_iter = tqdm(episodes_iter, desc="Training")

    for episode in episodes_iter:
        result = run_episode(q_s_a, state_layers, config)
        window_results[result.winner] += 1
        window_lengths.append(result.length)

        if episode % config.log_every == 0:
            current_q_stats = q_values_stats(q_s_a)
            log_window_stats(
                episode=episode,
                window_results=window_results,
                window_lengths=window_lengths,
                q_stats=current_q_stats,
                previous_q_sum=previous_q_sum,
                window_started_at=window_started_at,
            )
            previous_q_sum = current_q_stats["sum"]
            window_started_at = time.perf_counter()
            window_results = Counter()
            window_lengths = []

    total_elapsed = time.perf_counter() - started_at
    if window_lengths:
        current_q_stats = q_values_stats(q_s_a)
        log_window_stats(
            episode=config.episodes,
            window_results=window_results,
            window_lengths=window_lengths,
            q_stats=current_q_stats,
            previous_q_sum=previous_q_sum,
            window_started_at=window_started_at,
        )

    final_q_stats = q_values_stats(q_s_a)
    return {
        "episodes": config.episodes,
        "elapsed_seconds": total_elapsed,
        "final_q_sum": final_q_stats["sum"],
        "final_q_min": final_q_stats["min"],
        "final_q_max": final_q_stats["max"],
        "final_q_lt_minus_1_1": final_q_stats["below_minus_1_1_count"],
        "final_q_gt_1_1": final_q_stats["above_1_1_count"],
    }



def q_s_a_to_dataframe_destructive(q_s_a, chunk_size=100_000):

    chunks = []

    while q_s_a:
        n = min(chunk_size, len(q_s_a))

        layers = np.empty(n, dtype=np.int8)
        positions = np.empty(n, dtype=np.int32)
        move_i = np.empty(n, dtype=np.int8)
        move_j = np.empty(n, dtype=np.int8)
        values = np.empty(n, dtype=np.float32)

        for i in range(n):
            (layer, position, move), value = q_s_a.popitem()

            layers[i] = layer
            positions[i] = position
            move_i[i] = move[0]
            move_j[i] = move[1]
            values[i] = value

        chunk_df = pd.DataFrame({
            "layer": layers,
            "position": positions,
            "move_i": move_i,
            "move_j": move_j,
            "value": values,
        })

        chunks.append(chunk_df)

        gc.collect()

    result_df = pd.concat(chunks, ignore_index=True)

    return result_df


def save_result(q_s_a, config: TrainConfig, training_summary):
    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    config.metadata_path.parent.mkdir(parents=True, exist_ok=True)

    q_s_a_df = q_s_a_to_dataframe_destructive(q_s_a)
    tmp_output_path = config.output_path.with_suffix(
        config.output_path.suffix + ".tmp"
    )
    q_s_a_df.to_parquet(tmp_output_path, index=False)
    tmp_output_path.replace(config.output_path)

    metadata = {
        "training_summary": training_summary,
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(config).items()
        },
        "q_s_a_rows": len(q_s_a_df),
        "q_s_a_columns": list(q_s_a_df.columns),
    }

    tmp_metadata_path = config.metadata_path.with_suffix(
        config.metadata_path.suffix + ".tmp"
    )
    with tmp_metadata_path.open("wb") as f:
        pickle.dump(metadata, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_metadata_path.replace(config.metadata_path)

    print(f"Saved q_s_a parquet to: {config.output_path.resolve()}")
    print(f"Saved training metadata to: {config.metadata_path.resolve()}")


def main():
    config = parse_args()
    configure_output(config)

    random.seed(config.seed)
    np.random.seed(config.seed)

    print("Training config:")
    for key, value in asdict(config).items():
        print(f"  {key}: {value}")

    state_layers = load_state_layers(config.states_path)
    print_layers_summary(state_layers)

    q_s_a = init_q_s_a(state_layers)
    print(f"Initialized q_s_a pairs: {len(q_s_a):,}")
    print(f"Initial q_s_a values sum: {q_values_sum(q_s_a):.6f}")

    training_summary = train(q_s_a, state_layers, config)
    print("Training summary:")
    for key, value in training_summary.items():
        print(f"  {key}: {value}")
    del state_layers
    gc.collect()
    save_result(q_s_a, config, training_summary)


if __name__ == "__main__":
    main()
