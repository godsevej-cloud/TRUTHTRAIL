import sqlite3
from datetime import datetime
from imagehash import hex_to_hash

DB_PATH = "truthtrail.db"


def init_db() -> None:
    """Create the reviewer_feedback table if it does not exist."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reviewer_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            phash TEXT NOT NULL,
            original_verdict TEXT NOT NULL,
            human_action TEXT NOT NULL,
            note TEXT DEFAULT '',
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def save_feedback(phash, original_verdict: str, human_action: str, note: str = "") -> None:
    """Save a reviewer Accept/Override decision into SQLite."""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        INSERT INTO reviewer_feedback (phash, original_verdict, human_action, note, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (str(phash), original_verdict, human_action, note.strip(), datetime.now().isoformat(timespec="seconds")),
    )
    conn.commit()
    conn.close()


def lookup_feedback(current_phash, max_distance: int = 6) -> dict | None:
    """
    Search SQLite feedback memory for a visually similar image.
    Returns the most recent matching human decision, or None.
    """
    init_db()
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        """
        SELECT phash, original_verdict, human_action, note, created_at
        FROM reviewer_feedback
        ORDER BY id DESC
        """
    ).fetchall()
    conn.close()

    current_hash_obj = hex_to_hash(current_phash) if isinstance(current_phash, str) else current_phash

    for saved_hash_str, orig_verdict, action, note, created_at in rows:
        try:
            distance = current_hash_obj - hex_to_hash(saved_hash_str)
        except Exception:
            continue

        if distance <= max_distance:
            return {
                "matched_phash": saved_hash_str,
                "distance": int(distance),
                "original_verdict": orig_verdict,
                "human_action": action,
                "note": note,
                "created_at": created_at,
            }

    return None
