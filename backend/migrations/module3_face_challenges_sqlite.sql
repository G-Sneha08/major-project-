-- Module 3 active randomized face challenge additive migration for SQLite.
-- Run manually after a database backup. This migration does not recreate or alter existing tables.

CREATE TABLE IF NOT EXISTS face_challenges (
    challenge_id VARCHAR(64) PRIMARY KEY,
    user_id VARCHAR(64) NOT NULL,
    purpose VARCHAR(32) NOT NULL DEFAULT 'verification',
    actions_json VARCHAR(255) NOT NULL,
    created_at DATETIME NOT NULL,
    expires_at DATETIME NOT NULL,
    consumed_at DATETIME NULL,
    FOREIGN KEY(user_id) REFERENCES users(user_id)
);

CREATE INDEX IF NOT EXISTS ix_face_challenges_user_id
    ON face_challenges(user_id);
