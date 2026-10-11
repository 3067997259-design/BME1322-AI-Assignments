"""GUI 与实验共用棋谱格式；导出后可独立重放并验证结果。"""
import hashlib
import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from .gomoku_game import GameState


def source_identity(path):
    p = Path(path).resolve()
    return {"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


def make_record(game, metadata):
    return {"schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
            "config": {"board": game.board_size, "win": game.win_length},
            "metadata": deepcopy(metadata), "moves": deepcopy(game.history),
            "outcome": {"winner": game.winner, "reason": game.end_reason,
                        "detail": game.end_detail}, "final_board": game.board_copy()}


def replay_record(record):
    if record.get("schema_version") != 1:
        raise ValueError("unsupported record schema")
    game = GameState(record["config"]["board"], record["config"]["win"])
    for i, entry in enumerate(record["moves"], 1):
        if entry["move_no"] != i:
            raise ValueError("invalid move sequence")
        game.place(entry["player"], tuple(entry["move"]),
                   elapsed_s=entry.get("elapsed_s"), search_info=entry.get("search_info"))
    outcome = record["outcome"]
    reason = outcome["reason"]
    if not game.game_over and reason in {"stopped", "timeout", "exception", "illegal_move"}:
        failed_player = record.get("metadata", {}).get("failure_player", game.current_player)
        if failed_player not in (1,2):
            raise ValueError("invalid failure player")
        expected = 0 if reason == "stopped" else 3-failed_player
        if outcome["winner"] != expected:
            raise ValueError("invalid failure winner")
        game.force_end(reason, winner=expected, detail=outcome.get("detail", ""))
    if (game.board != record["final_board"] or game.winner != outcome["winner"]
            or game.end_reason != reason):
        raise ValueError("record outcome does not match replay")
    return game


def save_record(path, record):
    replay_record(record)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="校验并重放导出的棋谱")
    parser.add_argument("path")
    game = replay_record(json.loads(Path(parser.parse_args().path).read_text(encoding="utf8")))
    print(f"Replay OK: {game.moves} moves, winner={game.winner}, reason={game.end_reason}")
