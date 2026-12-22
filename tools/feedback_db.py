import sqlite3
from datetime import datetime
from imagehash import hex_to_hash

DB_PATH = "truthtrail.db"


def init_db():
    """Creates the feedback table if it doesn't exist yet."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reviewer_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            phash TEXT NOT NULL,
            original_verdict TEXT NOT NULL,
            human_action TEXT NOT NULL,
            note TEXT,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def save_feedback(phash_str: str, original_verdict: str, human_action: str, note: str = ""):
    """Stores a reviewer's Accept or Override decision."""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        INSERT INTO reviewer_feedback (phash, original_verdict, human_action, note, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (phash_str, original_verdict, human_action, note, datetime.now().isoformat(timespec="seconds")),
    )
    conn.commit()
    conn.close()


def lookup_feedback(current_phash, max_distance: int = 6) -> dict | None:
    """Checks if a visually similar image was previously reviewed by a human."""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT phash, original_verdict, human_action, note, created_at FROM reviewer_feedback ORDER BY id DESC"
    ).fetchall()
    conn.close()

    for saved_hash_str, orig_verdict, action, note, created_at in rows:
        distance = current_phash - hex_to_hash(saved_hash_str)
        if distance <= max_distance:
            return {
                "tool": "feedback_memory",
                "match_found": True,
                "distance": int(distance),
                "original_verdict": orig_verdict,
                "human_action": action,
                "note": note,
                "reviewed_at": created_at,
                "reason": (
                    f"Matched prior human review ({action}, distance {distance}/64) "
                    f"from {created_at}."
                ),
            }
    return None
