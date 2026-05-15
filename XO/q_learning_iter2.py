import argparse
import math
import pickle
import random
import sys
import time
from collections import Counter, deque
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train tabular Q-learning self-play bot for modified 4x4 XO."
    )
    parser.add_argument("--base-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--artifact-name", default="q_learning_iter2_modified_game.pkl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-episodes", type=int, default=2_000_000)
    parser.add_argument("--min-episodes", type=int, default=300_000)
    parser.add_argument("--progress-every", type=int, default=10_000)
    parser.add_argument("--eval-every", type=int, default=50_000)
    parser.add_argument("--eval-games", type=int, default=3_000)
    parser.add_argument("--final-eval-games", type=int, default=20_000)
    parser.add_argument("--final-eval-games-light", type=int, default=10_000)
    parser.add_argument("--checkpoint-every", type=int, default=100_000)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--epsilon-start", type=float, default=0.40)
    parser.add_argument("--epsilon-end", type=float, default=0.01)
    parser.add_argument("--epsilon-decay-episodes", type=int, default=1_500_000)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--alpha0", type=float, default=0.55)
    parser.add_argument("--alpha-min", type=float, default=0.02)
    parser.add_argument("--alpha-visit-scale", type=float, default=40.0)
    parser.add_argument("--stop-delta-window", type=int, default=50_000)
    parser.add_argument("--stop-delta-threshold", type=float, default=5e-5)
    parser.add_argument("--stop-stable-evals", type=int, default=5)
    parser.add_argument("--stop-metric-tolerance", type=float, default=0.01)
    parser.add_argument("--log-file", type=Path, default=None)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Small smoke-test run that exercises the full pipeline quickly.",
    )
    return parser.parse_args()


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


args = parse_args()

try:
    import numpy as np
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: numpy. Install it in the Python environment used to run this script."
    ) from exc

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable=None, **kwargs):
        return iterable if iterable is not None else range(0)

if args.quick:
    args.max_episodes = 1_000
    args.min_episodes = 1_000
    args.progress_every = 100
    args.eval_every = 500
    args.eval_games = 100
    args.final_eval_games = 300
    args.final_eval_games_light = 150
    args.checkpoint_every = 500

SEED = args.seed
random.seed(SEED)
np.random.seed(SEED)

BASE_DIR = args.base_dir if args.base_dir is not None else Path.cwd()
if not (BASE_DIR / "saved_states_by_result").exists() and (BASE_DIR / "XO").exists():
    BASE_DIR = BASE_DIR / "XO"
BASE_DIR = BASE_DIR.resolve()

SAVED_STATES_DIR = BASE_DIR / "saved_states"
SAVED_STATES_BY_RESULT_DIR = BASE_DIR / "saved_states_by_result"
OUTPUT_DIR = args.output_dir if args.output_dir is not None else BASE_DIR / "trained_q"
OUTPUT_DIR = OUTPUT_DIR.resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if args.log_file is not None:
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    log_stream = args.log_file.open("a", buffering=1)
    sys.stdout = Tee(sys.stdout, log_stream)
    sys.stderr = Tee(sys.stderr, log_stream)
    print(f"Logging to: {args.log_file.resolve()}")

print(f"BASE_DIR: {BASE_DIR.resolve()}")
print(f"OUTPUT_DIR: {OUTPUT_DIR.resolve()}")


grid_shape = (4, 4)
clear_grid = np.zeros(shape=grid_shape, dtype=np.int8)
win_line_length = 3

WIN_PATTERNS = []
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

            WIN_PATTERNS.append(win_grid)
            if x_d == 1 and y_d == 1:
                WIN_PATTERNS.append(np.fliplr(win_grid))


def check_is_terminal_win(state, terminal_states_patterns):
    X_state = (state == 1).astype(np.int8)
    O_state = (state == -1).astype(np.int8)

    for pattern in terminal_states_patterns:
        pattern = np.asarray(pattern)
        if np.all(X_state[pattern == 1] == 1):
            return 1

    for pattern in terminal_states_patterns:
        pattern = np.asarray(pattern)
        if np.all(O_state[pattern == 1] == 1):
            return -1

    return None


def check_is_terminal_full(state):
    return bool(np.all(state != 0))


def check_is_terminal(state, terminal_states_patterns=WIN_PATTERNS):
    winner = check_is_terminal_win(state, terminal_states_patterns)
    if winner in (1, -1):
        return winner
    if check_is_terminal_full(state):
        return 0
    return None


def get_possible_moves(state):
    return [tuple(index) for index in np.argwhere(state == 0)]


def side_name(side):
    if side == 1:
        return "X"
    if side == -1:
        return "O"
    raise ValueError(f"Invalid side: {side}")


def render_board(board):
    symbols = {1: "X", -1: "O", 0: "."}
    for row in board:
        print(" ".join(symbols[int(x)] for x in row))
    print()


def load_layers(path):
    loaded = np.load(path)
    return [loaded[f"layer_{idx}"].astype(np.int8) for idx in range(len(loaded.files))]


saved_by_result_path = SAVED_STATES_BY_RESULT_DIR / "possible_states_by_layer.npz"
saved_plain_path = SAVED_STATES_DIR / "possible_states_by_layer.npz"

possible_states_layers_by_result = load_layers(saved_by_result_path)
possible_states_layers_plain = load_layers(saved_plain_path) if saved_plain_path.exists() else None

print("saved_states_by_result layers:")
for idx, layer in enumerate(possible_states_layers_by_result):
    print(f"  layer {idx:02d}: {layer.shape}")

if possible_states_layers_plain is not None:
    print("\nsaved_states layers:")
    for idx, layer in enumerate(possible_states_layers_plain):
        print(f"  layer {idx:02d}: {layer.shape}")

possible_win_states = np.load(SAVED_STATES_BY_RESULT_DIR / "possible_win_states.npy")
possible_lose_states = np.load(SAVED_STATES_BY_RESULT_DIR / "possible_lose_states.npy")
possible_draw_states = np.load(SAVED_STATES_BY_RESULT_DIR / "possible_draw_states.npy")

print("\nterminal states by result:")
print("  X wins:", possible_win_states.shape)
print("  O wins:", possible_lose_states.shape)
print("  draws :", possible_draw_states.shape)


def state_to_key(state):
    return np.asarray(state, dtype=np.int8).tobytes()


def stack_unique_states(states, grid_shape=grid_shape):
    unique = []
    seen = set()
    for state in states:
        state = np.asarray(state, dtype=np.int8)
        key = state_to_key(state)
        if key in seen:
            continue
        seen.add(key)
        unique.append(state)

    if not unique:
        return np.empty((0, *grid_shape), dtype=np.int8)

    return np.stack(unique).astype(np.int8)


def augment_layers_for_modified_game(layers):
    augmented_layers = []
    for layer_idx, layer in enumerate(layers):
        candidates = []
        for state in layer:
            if check_is_terminal(state) is None:
                candidates.append(state)
            inverted = -state
            if check_is_terminal(inverted) is None:
                candidates.append(inverted)

        augmented = stack_unique_states(candidates)
        augmented_layers.append(augmented)
        print(
            f"layer {layer_idx:02d}: original={len(layer):7d}, "
            f"modified_nonterminal={len(augmented):7d}"
        )

    return augmented_layers


POSSIBLE_NONTERMINAL_STATES_LAYERS = augment_layers_for_modified_game(
    possible_states_layers_by_result
)

np.savez_compressed(
    OUTPUT_DIR / "possible_nonterminal_states_layers_modified.npz",
    **{f"layer_{idx}": layer for idx, layer in enumerate(POSSIBLE_NONTERMINAL_STATES_LAYERS)},
)

STATE_INDEX_BY_LAYER = [
    {state_to_key(state): idx for idx, state in enumerate(layer)}
    for layer in POSSIBLE_NONTERMINAL_STATES_LAYERS
]

print(f"\nSaved augmented non-terminal layers to {OUTPUT_DIR / 'possible_nonterminal_states_layers_modified.npz'}")


def get_state_by_indx(layer_indx, state_indx):
    return POSSIBLE_NONTERMINAL_STATES_LAYERS[layer_indx][state_indx]


def get_index_by_state(layer_indx, state):
    key = state_to_key(state)
    try:
        return STATE_INDEX_BY_LAYER[layer_indx][key]
    except KeyError as exc:
        raise ValueError(f"State not found in layer {layer_indx}:\n{state}") from exc


def get_q_dict_by_side(side, Q_s_a_X, Q_s_a_0):
    if side == 1:
        return Q_s_a_X
    if side == -1:
        return Q_s_a_0
    raise ValueError(f"Invalid side: {side}")


def random_argmax(actions_value):
    max_value = max(actions_value.values())
    best_actions = [
        action
        for action, value in actions_value.items()
        if value == max_value
    ]
    return random.choice(best_actions)


def policy(layer_indx, state_indx, q_table, epsilon=0.0):
    state = get_state_by_indx(layer_indx, state_indx)
    possible_moves = get_possible_moves(state)
    if not possible_moves:
        raise ValueError("policy() called for a state without legal moves")

    actions_value = {
        move: q_table[(layer_indx, state_indx, move)]
        for move in possible_moves
    }

    if random.random() < epsilon:
        return random.choice(possible_moves)

    return random_argmax(actions_value)


def max_q_value(layer_indx, state_indx, q_table):
    state = get_state_by_indx(layer_indx, state_indx)
    moves = get_possible_moves(state)
    if not moves:
        return 0.0
    return max(q_table[(layer_indx, state_indx, move)] for move in moves)


def legal_q_key(layer_indx, state_indx, action):
    return (layer_indx, state_indx, tuple(action))


def init_q_table(initial_value=0.0):
    q_table = {}
    for layer_indx, state_layer in enumerate(POSSIBLE_NONTERMINAL_STATES_LAYERS):
        for state_indx, state in enumerate(state_layer):
            for possible_move in get_possible_moves(state):
                q_table[(layer_indx, state_indx, possible_move)] = float(initial_value)
    return q_table


Q_s_a_X = init_q_table(initial_value=0.0)
Q_s_a_0 = init_q_table(initial_value=0.0)

print("Q table sizes:")
print("  Q_s_a_X:", len(Q_s_a_X))
print("  Q_s_a_0:", len(Q_s_a_0))


reward_win = 1.0
reward_lose = -1.0
reward_draw = 0.0
gamma = args.gamma

alpha0 = args.alpha0
alpha_min = args.alpha_min
alpha_visit_scale = args.alpha_visit_scale

epsilon_start = args.epsilon_start
epsilon_end = args.epsilon_end
epsilon_decay_episodes = args.epsilon_decay_episodes

max_episodes = args.max_episodes
min_episodes = args.min_episodes
progress_every = args.progress_every
eval_every = args.eval_every
eval_games = args.eval_games
final_eval_games = args.final_eval_games
final_eval_games_light = args.final_eval_games_light
checkpoint_every = args.checkpoint_every
stop_delta_window = args.stop_delta_window
stop_delta_threshold = args.stop_delta_threshold
stop_stable_evals = args.stop_stable_evals
stop_metric_tolerance = args.stop_metric_tolerance

visit_counts_X = Counter()
visit_counts_0 = Counter()
training_start_episode = 1
initial_result_stats = {}
initial_metrics_history = []
initial_elapsed_seconds = 0.0

if args.resume_checkpoint is not None:
    with args.resume_checkpoint.open("rb") as f:
        checkpoint = pickle.load(f)

    Q_s_a_X = checkpoint["Q_s_a_X"]
    Q_s_a_0 = checkpoint["Q_s_a_0"]
    visit_counts_X = Counter(checkpoint.get("visit_counts_X", {}))
    visit_counts_0 = Counter(checkpoint.get("visit_counts_0", {}))
    training_start_episode = int(checkpoint["episode"]) + 1
    initial_result_stats = checkpoint.get("training_result_counts", {})
    initial_metrics_history = checkpoint.get("metrics_history", [])
    initial_elapsed_seconds = float(checkpoint.get("elapsed_seconds", 0.0))
    print(
        f"Resumed checkpoint {args.resume_checkpoint.resolve()} "
        f"from episode {training_start_episode - 1:,}"
    )


def epsilon_by_episode(episode_idx):
    frac = min(1.0, episode_idx / epsilon_decay_episodes)
    return epsilon_start + frac * (epsilon_end - epsilon_start)


def alpha_for_key(key, visit_counts):
    visits = visit_counts[key]
    return max(alpha_min, alpha0 / math.sqrt(1.0 + visits / alpha_visit_scale))


def modified_skip_probability(board_state):
    free_cells = len(get_possible_moves(board_state))
    if free_cells <= 0:
        return 0.0
    return 1.0 / free_cells


def q_learning_update(q_table, visit_counts, key, target):
    visit_counts[key] += 1
    alpha = alpha_for_key(key, visit_counts)
    old_value = q_table[key]
    td_error = target - old_value
    q_table[key] = old_value + alpha * td_error
    return abs(td_error), q_table[key]


def terminal_update(q_table, visit_counts, key, reward):
    return q_learning_update(q_table, visit_counts, key, reward)


def bootstrap_update(q_table, visit_counts, key, next_layer, next_state_idx):
    target = reward_draw + gamma * max_q_value(next_layer, next_state_idx, q_table)
    return q_learning_update(q_table, visit_counts, key, target)


# In[ ]:


def play_training_episode(
    Q_s_a_X,
    Q_s_a_0,
    epsilon,
    max_attempts=128,
):
    board_state = clear_grid.copy()
    move_side = 1
    debuff_side = 1
    last_key_by_side = {1: None, -1: None}
    total_td_delta = 0.0
    updates_n = 0
    skips_n = 0
    moves_n = 0
    consecutive_skips = 0

    for attempt_idx in range(max_attempts):
        winner = check_is_terminal(board_state)
        if winner in (1, -1, 0):
            return winner, moves_n, skips_n, total_td_delta, updates_n

        layer_indx = int(np.count_nonzero(board_state))
        state_indx = get_index_by_state(layer_indx, board_state)

        q_move = get_q_dict_by_side(move_side, Q_s_a_X, Q_s_a_0)
        q_wait = get_q_dict_by_side(-move_side, Q_s_a_X, Q_s_a_0)
        visits_move = visit_counts_X if move_side == 1 else visit_counts_0
        visits_wait = visit_counts_X if -move_side == 1 else visit_counts_0

        must_check_skip = move_side == debuff_side
        if must_check_skip and random.random() < modified_skip_probability(board_state):
            skips_n += 1
            consecutive_skips += 1

            previous_wait_key = last_key_by_side[-move_side]
            if previous_wait_key is not None:
                td_delta, _ = bootstrap_update(
                    q_wait,
                    visits_wait,
                    previous_wait_key,
                    next_layer=layer_indx,
                    next_state_idx=state_indx,
                )
                total_td_delta += td_delta
                updates_n += 1
                last_key_by_side[-move_side] = None

            debuff_side = -move_side
            move_side = -move_side

            if consecutive_skips >= 2 and len(get_possible_moves(board_state)) <= 1:
                for side in (1, -1):
                    previous_key = last_key_by_side[side]
                    if previous_key is None:
                        continue
                    q_table = get_q_dict_by_side(side, Q_s_a_X, Q_s_a_0)
                    visits = visit_counts_X if side == 1 else visit_counts_0
                    td_delta, _ = terminal_update(q_table, visits, previous_key, reward_draw)
                    total_td_delta += td_delta
                    updates_n += 1
                return 0, moves_n, skips_n, total_td_delta, updates_n

            continue

        consecutive_skips = 0
        action = policy(layer_indx, state_indx, q_move, epsilon=epsilon)
        if board_state[action] != 0:
            raise ValueError(f"Illegal action {action} for state:\n{board_state}")

        current_key = legal_q_key(layer_indx, state_indx, action)
        board_state[action] = move_side
        moves_n += 1

        winner = check_is_terminal(board_state)
        previous_wait_key = last_key_by_side[-move_side]

        if winner == move_side:
            td_delta, _ = terminal_update(q_move, visits_move, current_key, reward_win)
            total_td_delta += td_delta
            updates_n += 1

            if previous_wait_key is not None:
                td_delta, _ = terminal_update(q_wait, visits_wait, previous_wait_key, reward_lose)
                total_td_delta += td_delta
                updates_n += 1

            return winner, moves_n, skips_n, total_td_delta, updates_n

        if winner == 0:
            td_delta, _ = terminal_update(q_move, visits_move, current_key, reward_draw)
            total_td_delta += td_delta
            updates_n += 1

            if previous_wait_key is not None:
                td_delta, _ = terminal_update(q_wait, visits_wait, previous_wait_key, reward_draw)
                total_td_delta += td_delta
                updates_n += 1

            return winner, moves_n, skips_n, total_td_delta, updates_n

        if winner is None:
            next_layer = int(np.count_nonzero(board_state))
            next_state_indx = get_index_by_state(next_layer, board_state)

            if previous_wait_key is not None:
                td_delta, _ = bootstrap_update(
                    q_wait,
                    visits_wait,
                    previous_wait_key,
                    next_layer=next_layer,
                    next_state_idx=next_state_indx,
                )
                total_td_delta += td_delta
                updates_n += 1
                last_key_by_side[-move_side] = None

            last_key_by_side[move_side] = current_key
            move_side = -move_side
            continue

        raise ValueError(f"Unexpected winner value: {winner}")

    for side in (1, -1):
        previous_key = last_key_by_side[side]
        if previous_key is None:
            continue
        q_table = get_q_dict_by_side(side, Q_s_a_X, Q_s_a_0)
        visits = visit_counts_X if side == 1 else visit_counts_0
        td_delta, _ = terminal_update(q_table, visits, previous_key, reward_draw)
        total_td_delta += td_delta
        updates_n += 1
    return 0, moves_n, skips_n, total_td_delta, updates_n


def choose_action_for_eval(layer_indx, state_indx, q_s_a, mode="greedy", epsilon=0.05):
    if mode == "greedy":
        return policy(layer_indx, state_indx, q_s_a, epsilon=0.0)
    if mode == "epsilon":
        return policy(layer_indx, state_indx, q_s_a, epsilon=epsilon)
    if mode == "random":
        state = get_state_by_indx(layer_indx, state_indx)
        return random.choice(get_possible_moves(state))
    raise ValueError(f"Unknown mode: {mode}")


def play_one_game_modified(
    Q_s_a_X,
    Q_s_a_0,
    x_mode="greedy",
    o_mode="greedy",
    verbose=False,
    max_attempts=128,
):
    board_state = clear_grid.copy()
    move_side = 1
    debuff_side = 1
    skips_n = 0
    moves_n = 0
    consecutive_skips = 0

    if verbose:
        print("Initial board:")
        render_board(board_state)

    for attempt_idx in range(max_attempts):
        winner = check_is_terminal(board_state)
        if winner in (1, -1, 0):
            return winner, board_state.copy(), moves_n, skips_n

        layer_indx = int(np.count_nonzero(board_state))
        state_indx = get_index_by_state(layer_indx, board_state)
        free_cells = len(get_possible_moves(board_state))

        if move_side == debuff_side:
            p_skip = modified_skip_probability(board_state)
            if random.random() < p_skip:
                skips_n += 1
                consecutive_skips += 1
                if verbose:
                    print(
                        f"Attempt {attempt_idx + 1}: {side_name(move_side)} skipped "
                        f"with p={p_skip:.3f}; debuff -> {side_name(-move_side)}"
                    )

                debuff_side = -move_side
                move_side = -move_side

                if consecutive_skips >= 2 and free_cells <= 1:
                    if verbose:
                        print("Draw: repeated forced skips near full board")
                    return 0, board_state.copy(), moves_n, skips_n

                continue

        consecutive_skips = 0
        q_s_a = get_q_dict_by_side(move_side, Q_s_a_X, Q_s_a_0)
        mode = x_mode if move_side == 1 else o_mode
        action = choose_action_for_eval(layer_indx, state_indx, q_s_a, mode=mode)
        q_key = legal_q_key(layer_indx, state_indx, action)
        q_value = q_s_a[q_key]

        if board_state[action] != 0:
            raise ValueError(f"Illegal action {action} for state:\n{board_state}")

        board_state[action] = move_side
        moves_n += 1
        winner = check_is_terminal(board_state)

        if verbose:
            print(
                f"Move {moves_n}: {side_name(move_side)} -> {action}, "
                f"state_idx={state_indx}, Q={q_value:.4f}, "
                f"debuff={side_name(debuff_side)}"
            )
            render_board(board_state)

        if winner in (1, -1, 0):
            return winner, board_state.copy(), moves_n, skips_n

        move_side = -move_side

    return 0, board_state.copy(), moves_n, skips_n


def evaluate_policy_modified(
    Q_s_a_X,
    Q_s_a_0,
    n_games=2000,
    x_mode="greedy",
    o_mode="greedy",
    desc=None,
):
    stats = Counter()
    game_lengths = []
    skip_counts = []

    if desc is None:
        desc = f"Eval X={x_mode}, O={o_mode}"

    for _ in tqdm(range(n_games), desc=desc, leave=False):
        winner, _, moves_n, skips_n = play_one_game_modified(
            Q_s_a_X=Q_s_a_X,
            Q_s_a_0=Q_s_a_0,
            x_mode=x_mode,
            o_mode=o_mode,
            verbose=False,
        )

        if winner == 1:
            stats["X_win"] += 1
        elif winner == -1:
            stats["O_win"] += 1
        elif winner == 0:
            stats["draw"] += 1
        else:
            stats[f"unknown_{winner}"] += 1

        game_lengths.append(moves_n)
        skip_counts.append(skips_n)

    return {
        "games": n_games,
        "X_win": stats["X_win"],
        "O_win": stats["O_win"],
        "draw": stats["draw"],
        "X_win_rate": stats["X_win"] / n_games,
        "O_win_rate": stats["O_win"] / n_games,
        "draw_rate": stats["draw"] / n_games,
        "avg_game_length": float(np.mean(game_lengths)),
        "avg_skips": float(np.mean(skip_counts)),
        "max_skips": int(np.max(skip_counts)),
    }


def metrics_are_stable(metrics_history, stable_evals=stop_stable_evals, tolerance=stop_metric_tolerance):
    if len(metrics_history) < stable_evals:
        return False

    recent = metrics_history[-stable_evals:]
    for key in ["X_win_rate", "O_win_rate", "draw_rate"]:
        values = [item[key] for item in recent]
        if max(values) - min(values) > tolerance:
            return False
    return True


def save_checkpoint(episode_idx, result_stats, metrics_history, elapsed_seconds):
    checkpoint = {
        "version": "q_learning_iter2_modified_game_checkpoint_v1",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "episode": episode_idx,
        "elapsed_seconds": elapsed_seconds,
        "training_result_counts": dict(result_stats),
        "metrics_history": metrics_history,
        "Q_s_a_X": Q_s_a_X,
        "Q_s_a_0": Q_s_a_0,
        "visit_counts_X": dict(visit_counts_X),
        "visit_counts_0": dict(visit_counts_0),
        "state_layers_file": "possible_nonterminal_states_layers_modified.npz",
    }
    checkpoint_path = OUTPUT_DIR / "q_learning_iter2_checkpoint_latest.pkl"
    with checkpoint_path.open("wb") as f:
        pickle.dump(checkpoint, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"checkpoint saved at episode={episode_idx:,}: {checkpoint_path.resolve()}")


def train_q_learning_modified():
    result_stats = Counter(initial_result_stats)
    td_delta_window = deque(maxlen=stop_delta_window)
    metrics_history = list(initial_metrics_history)
    started_at = time.time()

    last_episode_idx = training_start_episode - 1
    progress = tqdm(range(training_start_episode, max_episodes + 1), desc="Training")
    for episode_idx in progress:
        last_episode_idx = episode_idx
        epsilon = epsilon_by_episode(episode_idx)
        winner, moves_n, skips_n, total_td_delta, updates_n = play_training_episode(
            Q_s_a_X=Q_s_a_X,
            Q_s_a_0=Q_s_a_0,
            epsilon=epsilon,
        )

        if winner == 1:
            result_stats["X_win"] += 1
        elif winner == -1:
            result_stats["O_win"] += 1
        elif winner == 0:
            result_stats["draw"] += 1
        else:
            result_stats[f"unknown_{winner}"] += 1

        if updates_n > 0:
            td_delta_window.append(total_td_delta / updates_n)

        if episode_idx % progress_every == 0:
            avg_td_delta = float(np.mean(td_delta_window)) if td_delta_window else 0.0
            elapsed = time.time() - started_at
            print(
                f"episode={episode_idx:,} eps={epsilon:.4f} "
                f"X={result_stats['X_win']:,} O={result_stats['O_win']:,} "
                f"D={result_stats['draw']:,} avg_td_delta={avg_td_delta:.6f} "
                f"last_moves={moves_n} last_skips={skips_n} elapsed={elapsed:.1f}s"
            )
            progress.set_postfix(
                eps=f"{epsilon:.3f}",
                x=result_stats["X_win"],
                o=result_stats["O_win"],
                d=result_stats["draw"],
                td=f"{avg_td_delta:.5f}",
            )

        if checkpoint_every > 0 and episode_idx % checkpoint_every == 0:
            save_checkpoint(
                episode_idx=episode_idx,
                result_stats=result_stats,
                metrics_history=metrics_history,
                elapsed_seconds=initial_elapsed_seconds + time.time() - started_at,
            )

        if episode_idx % eval_every == 0:
            metrics = evaluate_policy_modified(
                Q_s_a_X,
                Q_s_a_0,
                n_games=eval_games,
                x_mode="greedy",
                o_mode="greedy",
                desc=f"Eval at {episode_idx:,}",
            )
            metrics["episode"] = episode_idx
            metrics_history.append(metrics)
            print("greedy eval:", metrics)

            avg_td_delta = float(np.mean(td_delta_window)) if td_delta_window else float("inf")
            can_stop = (
                episode_idx >= min_episodes
                and avg_td_delta < stop_delta_threshold
                and metrics_are_stable(metrics_history)
            )
            if can_stop:
                print(
                    f"Stopping at episode {episode_idx:,}: "
                    f"avg_td_delta={avg_td_delta:.6f}, metrics stable"
                )
                break

    return {
        "episodes_run": last_episode_idx,
        "training_result_counts": dict(result_stats),
        "metrics_history": metrics_history,
        "elapsed_seconds": initial_elapsed_seconds + time.time() - started_at,
    }


training_summary = train_q_learning_modified()

final_metrics = {
    "greedy_vs_greedy": evaluate_policy_modified(
        Q_s_a_X,
        Q_s_a_0,
        n_games=final_eval_games,
        x_mode="greedy",
        o_mode="greedy",
    ),
    "greedy_x_vs_random_o": evaluate_policy_modified(
        Q_s_a_X,
        Q_s_a_0,
        n_games=final_eval_games_light,
        x_mode="greedy",
        o_mode="random",
    ),
    "random_x_vs_greedy_o": evaluate_policy_modified(
        Q_s_a_X,
        Q_s_a_0,
        n_games=final_eval_games_light,
        x_mode="random",
        o_mode="greedy",
    ),
}

for name, metrics in final_metrics.items():
    print(name)
    print(metrics)
    print()


winner, final_board, moves_n, skips_n = play_one_game_modified(
    Q_s_a_X,
    Q_s_a_0,
    x_mode="greedy",
    o_mode="greedy",
    verbose=True,
)

print("Final result:")
if winner == 1:
    print(f"X won in {moves_n} moves, skips={skips_n}")
elif winner == -1:
    print(f"O won in {moves_n} moves, skips={skips_n}")
elif winner == 0:
    print(f"Draw in {moves_n} moves, skips={skips_n}")
else:
    print(f"Unfinished / unknown result: {winner}")


def build_greedy_policy(q_table):
    greedy_policy = {}
    for layer_indx, state_layer in enumerate(POSSIBLE_NONTERMINAL_STATES_LAYERS):
        for state_indx, state in enumerate(state_layer):
            moves = get_possible_moves(state)
            if not moves:
                continue
            actions_value = {
                move: q_table[(layer_indx, state_indx, move)]
                for move in moves
            }
            greedy_policy[(layer_indx, state_indx)] = random_argmax(actions_value)
    return greedy_policy


greedy_policy_X = build_greedy_policy(Q_s_a_X)
greedy_policy_0 = build_greedy_policy(Q_s_a_0)

artifact = {
    "version": "q_learning_iter2_modified_game_v1",
    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    "rules": {
        "grid_shape": grid_shape,
        "win_line_length": win_line_length,
        "X": 1,
        "O": -1,
        "empty": 0,
        "debuff_skip_probability": "p = 1 / free_cells for current debuff side",
        "initial_move_side": 1,
        "initial_debuff_side": 1,
        "repeated_forced_skip_resolution": "draw after repeated skips with <=1 free cell",
    },
    "training_config": {
        "seed": SEED,
        "gamma": gamma,
        "alpha0": alpha0,
        "alpha_min": alpha_min,
        "alpha_visit_scale": alpha_visit_scale,
        "epsilon_start": epsilon_start,
        "epsilon_end": epsilon_end,
        "epsilon_decay_episodes": epsilon_decay_episodes,
        "max_episodes": max_episodes,
        "min_episodes": min_episodes,
        "progress_every": progress_every,
        "eval_every": eval_every,
        "eval_games": eval_games,
        "final_eval_games": final_eval_games,
        "final_eval_games_light": final_eval_games_light,
        "checkpoint_every": checkpoint_every,
        "stop_delta_window": stop_delta_window,
        "stop_delta_threshold": stop_delta_threshold,
        "stop_stable_evals": stop_stable_evals,
        "stop_metric_tolerance": stop_metric_tolerance,
    },
    "state_layers_file": "possible_nonterminal_states_layers_modified.npz",
    "Q_s_a_X": Q_s_a_X,
    "Q_s_a_0": Q_s_a_0,
    "greedy_policy_X": greedy_policy_X,
    "greedy_policy_0": greedy_policy_0,
    "training_summary": training_summary,
    "final_metrics": final_metrics,
}

artifact_path = OUTPUT_DIR / args.artifact_name
with artifact_path.open("wb") as f:
    pickle.dump(artifact, f, protocol=pickle.HIGHEST_PROTOCOL)

print(f"Saved trained bot artifact to: {artifact_path.resolve()}")
print(f"Saved augmented states to: {(OUTPUT_DIR / 'possible_nonterminal_states_layers_modified.npz').resolve()}")


def load_trained_bot(artifact_path=OUTPUT_DIR / args.artifact_name):
    with Path(artifact_path).open("rb") as f:
        return pickle.load(f)


# Приклад майбутнього використання:
# bot = load_trained_bot()
# Q_s_a_X_loaded = bot["Q_s_a_X"]
# Q_s_a_0_loaded = bot["Q_s_a_0"]
# greedy_policy_X_loaded = bot["greedy_policy_X"]
# greedy_policy_0_loaded = bot["greedy_policy_0"]
