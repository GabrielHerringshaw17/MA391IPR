import pandas as pd
import chess
import random

# ============================================================
# USER SETTINGS
# ============================================================

CSV_PATH = r"C:\Users\flagn\Desktop\MA391 Chess Data\chess_clean_dataset.csv"  # <-- change this
MOVES_COLUMN = "AN"   # <-- change if your moves column has another name

# Normalization constants from your model
N_MAX = 40   # fixed normalization constant for number of legal moves
U_MAX = 16   # chosen normalization constant for contested occupied squares

# ============================================================
# MODEL FUNCTIONS
# ============================================================

def count_legal_checks(board: chess.Board) -> int:
    """
    h(p): number of legal checking moves in the position
    """
    count = 0
    for move in board.legal_moves:
        board.push(move)
        if board.is_check():
            count += 1
        board.pop()
    return count


def count_capture_moves(board: chess.Board) -> int:
    """
    c(p): number of legal capture moves in the position
    """
    count = 0
    for move in board.legal_moves:
        if board.is_capture(move):
            count += 1
    return count


def count_adjacent_king_attacks(board: chess.Board) -> int:
    """
    a(p): number of squares adjacent to the enemy king
          that are attacked by the side to move
    """
    enemy_king_square = board.king(not board.turn)
    if enemy_king_square is None:
        return 0

    adjacent_squares = chess.SquareSet(chess.BB_KING_ATTACKS[enemy_king_square])

    count = 0
    for sq in adjacent_squares:
        if board.is_attacked_by(board.turn, sq):
            count += 1

    return count


def count_contested_occupied_squares(board: chess.Board) -> int:
    """
    u(p): number of occupied squares attacked by both sides
    """
    count = 0
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if piece is not None:
            if board.is_attacked_by(chess.WHITE, sq) and board.is_attacked_by(chess.BLACK, sq):
                count += 1
    return count


def compute_model(board: chess.Board, n_max=N_MAX, u_max=U_MAX):
    """
    Computes your model:

    E(p) = 1 - [ min(n(p),Nmax)/Nmax
                 + (c(p)+h(p))/max(n(p),1)
                 + a(p)/8
                 + min(u(p),Umax)/Umax ]

    D(p) = 1 - E(p)

    IMPORTANT:
    As written, the bracketed sum can exceed 1, which can make E(p) negative.
    To keep E(p) in [0,1], this code clamps E(p) into [0,1].
    """
    n = board.legal_moves.count()
    c = count_capture_moves(board)
    h = count_legal_checks(board)
    a = count_adjacent_king_attacks(board)
    u = count_contested_occupied_squares(board)

    term1 = min(n, n_max) / n_max
    term2 = (c + h) / max(n, 1)
    term3 = a / 8
    term4 = min(u, u_max) / u_max

    raw_sum = term1 + term2 + term3 + term4
    E_raw = 1 - raw_sum

    # Clamp to [0,1] so it matches your stated range
    E = max(0.0, min(1.0, E_raw))
    D = 1 - E

    return {
        "n(p)": n,
        "c(p)": c,
        "h(p)": h,
        "a(p)": a,
        "u(p)": u,
        "term1_min_n_over_Nmax": term1,
        "term2_c_plus_h_over_n": term2,
        "term3_a_over_8": term3,
        "term4_min_u_over_Umax": term4,
        "raw_sum": raw_sum,
        "E_raw": E_raw,
        "E(p)": E,
        "D(p)": D,
    }


# ============================================================
# DATA LOADING AND RANDOM POSITION SELECTION
# ============================================================

def get_random_position_from_game(moves_text: str) -> chess.Board:
    """
    Takes a move string like:
    '1. e4 f5 2. exf5 Nf6 3. Nf3 d5 ...'
    and returns a board from one random legal ply in that game.
    """
    board = chess.Board()

    # Split tokens and remove move numbers / results
    tokens = moves_text.split()
    move_tokens = []
    for tok in tokens:
        # Skip move numbers like '1.' or '34...'
        if "." in tok:
            continue
        # Skip results
        if tok in {"1-0", "0-1", "1/2-1/2", "*"}:
            continue
        move_tokens.append(tok)

    if not move_tokens:
        raise ValueError("No moves found in the selected game.")

    # Build list of intermediate positions
    positions = []
    for san in move_tokens:
        try:
            move = board.parse_san(san)
            board.push(move)
            positions.append(board.copy())
        except Exception:
            # If one SAN token fails, stop at last valid position
            break

    if not positions:
        raise ValueError("Could not parse any moves from the selected game.")

    return random.choice(positions)


def main():
    df = pd.read_csv(CSV_PATH)

    if MOVES_COLUMN not in df.columns:
        raise ValueError(f"Column '{MOVES_COLUMN}' not found. Columns are: {list(df.columns)}")

    # Pick one random non-null game
    valid_games = df[MOVES_COLUMN].dropna()
    if valid_games.empty:
        raise ValueError(f"No non-empty games found in column '{MOVES_COLUMN}'.")

    moves_text = valid_games.sample(1, random_state=None).iloc[0]

    # Pick one random position from that game
    board = get_random_position_from_game(moves_text)

    # Compute model
    results = compute_model(board)

    # Print everything
    print("=" * 60)
    print("RANDOM POSITION SELECTED")
    print("=" * 60)
    print(board)
    print("\nFEN:")
    print(board.fen())

    print("\nModel components:")
    for k, v in results.items():
        print(f"{k}: {v}")

    print("\nSide to move:", "White" if board.turn == chess.WHITE else "Black")


if __name__ == "__main__":
    main()