from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import q_learning_game as ql


APP_DIR = Path(__file__).resolve().parent
STATES_PATH = APP_DIR / "possible_states_by_layer.npz"
Q_TABLE_PATH = APP_DIR / "q_s_a_iter2_long.parquet"

SIDE_LABELS = {
    ql.X_SIDE: "X",
    ql.O_SIDE: "O",
    ql.EMPTY: "",
}


@st.cache_resource(show_spinner="Loading possible states...")
def load_state_layers():
    return ql.load_state_layers(STATES_PATH)


@st.cache_data(show_spinner=False)
def load_q_values(layer_index: int, state_index: int) -> dict[tuple[int, int], float]:
    q_values_df = pd.read_parquet(
        Q_TABLE_PATH,
        filters=[
            ("layer", "=", int(layer_index)),
            ("position", "=", int(state_index)),
        ],
        columns=["move_i", "move_j", "value"],
    )

    return {
        (int(row.move_i), int(row.move_j)): float(row.value)
        for row in q_values_df.itertuples(index=False)
    }


def new_game_state() -> dict:
    return {
        "board_state": ql.CLEAR_GRID.copy(),
        "board_orientation": ql.X_SIDE,
        "layer_index": 0,
        "move_side": ql.X_SIDE,
        "winner": None,
        "selected_action": None,
        "selected_q_value": None,
        "message": "New game started.",
        "move_log": [],
    }


def ensure_game_state() -> None:
    if "game" not in st.session_state:
        st.session_state.game = new_game_state()


def side_name(side: int) -> str:
    return SIDE_LABELS.get(side, str(side))


def result_text(winner: int | None) -> str:
    if winner == ql.X_SIDE:
        return "X won"
    if winner == ql.O_SIDE:
        return "O won"
    if winner == ql.DRAW:
        return "Draw"
    return "Game in progress"


def get_current_state_index(state_layers, game: dict) -> int | None:
    if game["winner"] is not None:
        return None

    return int(
        ql.get_index_by_state(
            state_layers=state_layers,
            layer_indx=game["layer_index"],
            state=game["board_state"],
            board_orientation=game["board_orientation"],
        )
    )


def get_current_q_values(state_layers, game: dict) -> tuple[int | None, dict[tuple[int, int], float]]:
    state_index = get_current_state_index(state_layers, game)
    if state_index is None:
        return None, {}

    return state_index, load_q_values(game["layer_index"], state_index)


def format_q_value(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.6f}"


def apply_gameplay_move(action: tuple[int, int], actor: str, q_value: float | None) -> None:
    game = st.session_state.game

    if game["winner"] is not None:
        game["message"] = f"Game is already finished: {result_text(game['winner'])}."
        return

    if game["board_state"][action] != ql.EMPTY:
        game["message"] = "This cell is already occupied."
        game["selected_action"] = None
        game["selected_q_value"] = None
        return

    move_side = game["move_side"]
    p_unlucky_move = ql.get_unlucky_probability(
        board_state=game["board_state"],
        move_side=move_side,
        board_orientation=game["board_orientation"],
    )

    was_unlucky = random.random() < p_unlucky_move
    if was_unlucky:
        game["board_orientation"] *= -1
        winner = None
        action_result = "debuff triggered, move skipped"
    else:
        game["board_state"][action] = move_side
        game["layer_index"] += 1
        winner = ql.check_is_terminal(game["board_state"], ql.WIN_PATTERNS)
        action_result = "move placed"

    game["winner"] = winner
    if winner is None:
        game["move_side"] *= -1

    q_text = format_q_value(q_value)
    log_line = (
        f"{actor}: {side_name(move_side)} -> ({action[0]}, {action[1]}), "
        f"q={q_text}, p_unlucky={p_unlucky_move:.4f}, {action_result}"
    )
    game["move_log"].insert(0, log_line)
    game["move_log"] = game["move_log"][:12]
    game["message"] = log_line if winner is None else f"{log_line}. {result_text(winner)}."
    game["selected_action"] = None
    game["selected_q_value"] = None


def handle_cell_click(action: tuple[int, int], q_values: dict[tuple[int, int], float]) -> None:
    game = st.session_state.game

    if game["winner"] is not None:
        game["message"] = f"Game is already finished: {result_text(game['winner'])}."
        return

    if game["board_state"][action] != ql.EMPTY:
        game["message"] = "This cell is already occupied."
        game["selected_action"] = None
        game["selected_q_value"] = None
        return

    q_value = q_values.get(action)
    if game["selected_action"] == action:
        apply_gameplay_move(action, actor="User", q_value=q_value)
        return

    game["selected_action"] = action
    game["selected_q_value"] = q_value
    game["message"] = (
        f"Selected ({action[0]}, {action[1]}) for {side_name(game['move_side'])}. "
        f"q(s, a) = {format_q_value(q_value)}. Click it again to commit."
    )


def make_bot_move(q_values: dict[tuple[int, int], float]) -> None:
    game = st.session_state.game

    if game["winner"] is not None:
        game["message"] = f"Game is already finished: {result_text(game['winner'])}."
        return

    legal_q_values = {
        action: value
        for action, value in q_values.items()
        if game["board_state"][action] == ql.EMPTY
    }
    if not legal_q_values:
        game["winner"] = ql.check_is_terminal(game["board_state"], ql.WIN_PATTERNS)
        game["message"] = result_text(game["winner"])
        return

    best_value = max(legal_q_values.values())
    best_actions = [
        action
        for action, value in legal_q_values.items()
        if value == best_value
    ]
    action = random.choice(best_actions)
    apply_gameplay_move(action, actor="Bot", q_value=best_value)


def render_board(q_values: dict[tuple[int, int], float]) -> None:
    game = st.session_state.game
    for row in range(ql.GRID_SHAPE[0]):
        cols = st.columns(ql.GRID_SHAPE[1])
        for col in range(ql.GRID_SHAPE[1]):
            action = (row, col)
            cell_value = int(game["board_state"][action])
            label = SIDE_LABELS[cell_value] or " "
            if game["selected_action"] == action:
                label = f"[{label or '.'}]"

            disabled = game["winner"] is not None or cell_value != ql.EMPTY
            if cols[col].button(
                label,
                key=f"cell_{row}_{col}_{game['layer_index']}_{cell_value}_{game['selected_action']}",
                disabled=disabled,
                width="stretch",
            ):
                handle_cell_click(action, q_values)
                st.rerun()


def render_q_table(q_values: dict[tuple[int, int], float]) -> None:
    game = st.session_state.game
    rows = []
    for action, value in sorted(q_values.items(), key=lambda item: item[1], reverse=True):
        rows.append(
            {
                "cell": f"({action[0]}, {action[1]})",
                "q(s, a)": value,
                "legal": game["board_state"][action] == ql.EMPTY,
            }
        )

    if rows:
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            height=280,
        )


def main() -> None:
    st.set_page_config(page_title="XO Q-learning demo", layout="centered")
    ensure_game_state()
    state_layers = load_state_layers()
    game = st.session_state.game
    state_index, q_values = get_current_q_values(state_layers, game)

    st.title("4x4 XO Q-learning")

    top_cols = st.columns(2)
    if top_cols[0].button("bot_move", width="stretch", disabled=game["winner"] is not None):
        make_bot_move(q_values)
        st.rerun()

    if top_cols[1].button("new game", width="stretch"):
        st.session_state.game = new_game_state()
        st.rerun()

    p_unlucky_move = (
        ql.get_unlucky_probability(
            board_state=game["board_state"],
            move_side=game["move_side"],
            board_orientation=game["board_orientation"],
        )
        if game["winner"] is None
        else 0.0
    )

    metric_cols = st.columns(4)
    metric_cols[0].metric("turn", side_name(game["move_side"]))
    metric_cols[1].metric("debuff side", side_name(game["board_orientation"]))
    metric_cols[2].metric("p_unlucky_move", f"{p_unlucky_move:.4f}")
    metric_cols[3].metric("layer", str(game["layer_index"]))

    st.caption(f"State index: {state_index if state_index is not None else 'terminal'}")
    st.info(game["message"])

    render_board(q_values)

    selected = game["selected_action"]
    if selected is not None:
        st.success(
            f"Selected cell: ({selected[0]}, {selected[1]}), "
            f"q(s, a) = {format_q_value(game['selected_q_value'])}"
        )

    st.subheader(result_text(game["winner"]))
    st.subheader("Current Q values")
    render_q_table(q_values)

    if game["move_log"]:
        st.subheader("Move log")
        for item in game["move_log"]:
            st.write(item)


if __name__ == "__main__":
    main()
