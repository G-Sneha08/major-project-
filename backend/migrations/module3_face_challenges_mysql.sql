-- Module 3 active randomized face challenge additive migration for MySQL.
-- Run manually after a database backup. This migration does not recreate or alter existing tables.

CREATE TABLE IF NOT EXISTS face_challenges (
    challenge_id VARCHAR(64) PRIMARY KEY,
    user_id VARCHAR(64) NOT NULL,
    purpose VARCHAR(32) NOT NULL DEFAULT 'verification',
    actions_json VARCHAR(255) NOT NULL,
    created_at DATETIME NOT NULL,
    expires_at DATETIME NOT NULL,
    consumed_at DATETIME NULL,
    INDEX ix_face_challenges_user_id (user_id),
    CONSTRAINT fk_face_challenges_user
        FOREIGN KEY (user_id) REFERENCES users(user_id)
);
