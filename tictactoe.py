
def check_winner(board):
    """
    Check whether a player has won.

    Input
        board is a 3×3 grid.

    Returns "square" or "cross" for the winner, or None if there is no winner.
    """

    # Check the rows.
    for row in range(3):
        if (board[row][0] is not None
                and board[row][0] == board[row][1] == board[row][2]):
            return board[row][0]

    # Check the columns.
    for col in range(3):
        if (board[0][col] is not None
                and board[0][col] == board[1][col] == board[2][col]):
            return board[0][col]

    # Check the main diagonal.
    if (board[0][0] is not None
            and board[0][0] == board[1][1] == board[2][2]):
        return board[0][0]

    # Check the other diagonal.
    if (board[0][2] is not None
            and board[0][2] == board[1][1] == board[2][0]):
        return board[0][2]

    return None


def minimax(board, maximizing, depth=0):
    """
    Apply the classic minimax algorithm to 3x3 tic-tac-toe.

    Explore possible moves assuming both players play optimally.

    This implementation was generated with assistance from OpenAI.

    Reference
        Harvard CS50 AI — Tic-Tac-Toe
        https://cs50.harvard.edu/ai/projects/0/tictactoe/

    The square player maximizes the score, and the cross player minimizes it.
    """

    winner = check_winner(board)

    # Handle terminal positions.
    if winner == "square":
        return 10 - depth

    if winner == "cross":
        return depth - 10

    if all(cell is not None for row in board for cell in row):
        return 0

    # Maximize the score on the square player's turn.
    if maximizing:
        best_score = -float("inf")
        symbol = "square"

    # Minimize the score on the cross player's turn.
    else:
        best_score = float("inf")
        symbol = "cross"

    # Try every available move.
    for row in range(3):
        for col in range(3):

            if board[row][col] is None:

                # Make the move temporarily.
                board[row][col] = symbol

                # Evaluate the resulting position.
                score = minimax(board, not maximizing, depth + 1)

                # Undo the move.
                board[row][col] = None

                # Keep the best score.
                if maximizing:
                    best_score = max(best_score, score)
                else:
                    best_score = min(best_score, score)

    return best_score


def find_best_move(board):
    """
    Find the best move for the square player.

    Input
        board is a 3×3 grid containing "square", "cross", or None.

    Returns the best move as (row, col), or None if the game is over.
    """

    # Check whether the game is over.
    if check_winner(board) is not None:
        return None

    best_score = -float("inf")
    best_move = None

    # Try each empty cell.
    for row in range(3):
        for col in range(3):

            if board[row][col] is None:

                # Simulate placing a square.
                board[row][col] = "square"

                # Evaluate the position with the opponent to move.
                score = minimax(board, False, depth=1)

                # Undo the simulated move.
                board[row][col] = None

                # Keep the best move.
                if score > best_score:
                    best_score = score
                    best_move = (row, col)

    return best_move
