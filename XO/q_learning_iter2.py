import math
import pickle
import random
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm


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

loaded = np.load("saved_states_by_result/possible_states_by_layer.npz")

possible_states_layers_3d = [
    loaded[f"layer_{idx}"]
    for idx in range(len(loaded.files))
]

POSSIBLE_NONTERMINAL_STATES_LAYERS = possible_states_layers_3d.copy()

for idx, layer in enumerate(POSSIBLE_NONTERMINAL_STATES_LAYERS):
    print(idx, layer.shape)

def get_possible_moves(state):
    return [tuple(index) for index in np.argwhere(state == 0)]


terminal_q_value = 0
q_s_a = {}

for layer_indx, state_layer in enumerate(POSSIBLE_NONTERMINAL_STATES_LAYERS):
    for state_indx, state in enumerate(state_layer):
        possible_moves = get_possible_moves(state)
        if len(possible_moves) == 0:
            break
        for possible_move in possible_moves:
            q_s_a[(layer_indx, state_indx, possible_move)] = terminal_q_value


def get_state_by_indx(layer_indx, state_indx):
    return POSSIBLE_NONTERMINAL_STATES_LAYERS[layer_indx][state_indx]


def random_argmax(actions_value):
    max_value = max(actions_value.values())
    best_actions = [
        action
        for action, value in actions_value.items()
        if value == max_value
    ]
    return random.choice(best_actions)

def policy(layer_indx, state_indx, q, epsilon=0.0):
    state = get_state_by_indx(layer_indx, state_indx)
    possible_moves = get_possible_moves(state)

    actions_value = {
        move: q[(layer_indx, state_indx, move)]
        for move in possible_moves
    }

    if random.random() < epsilon:
        return random.choice(possible_moves)

    return random_argmax(actions_value)


def get_index_by_state(layer_indx, state, board_orientation):
    states_for_lookup = POSSIBLE_NONTERMINAL_STATES_LAYERS[layer_indx]

    matches = np.where(np.all(states_for_lookup == state*board_orientation, axis=(1, 2)))[0]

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


layers_count = len(POSSIBLE_NONTERMINAL_STATES_LAYERS)

alpha = 0.2
epsilon = 0.15
first_move_epsilon = 0.5
gamma = 0.9

reward_win, reward_lose, reward_draw = 1, -1, 0

for _ in range(50_000):
    board_orientation = 1
    layer_index = 0
    board_state = clear_grid.copy()
    move_side = 1

    # -------------------------
    # First move
    # -------------------------
    action = policy(0, 0, q_s_a, epsilon=first_move_epsilon)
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
        layer_index,
        board_state,
        board_orientation,
    )

    # -------------------------
    # Main episode loop
    # -------------------------
    while layer_index < layers_count:
        episode_states_index = next_state_index

        action = policy(
            layer_index,
            episode_states_index,
            q_s_a,
            epsilon,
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
                alpha=alpha,
            )
            break

        elif winner == 0:
            update_terminal_result(
                q_s_a=q_s_a,
                current_key=q_s_a_key,
                previous_key=q_s_a_key_previous,
                current_reward=reward_draw,
                previous_reward=reward_draw,
                alpha=alpha,
            )
            break

        elif winner is None:
            next_state_index = get_index_by_state(
                layer_index,
                board_state,
                board_orientation,
            )

            greedy_action = policy(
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
                gamma=gamma,
                alpha=alpha,
            )

        else:
            raise ValueError(f"Unexpected winner value: {winner}")

        q_s_a_key_previous = q_s_a_key
        move_side *= -1