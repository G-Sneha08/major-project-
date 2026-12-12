# Active Randomized Face Challenge Design (Blink / Head-Turn)

**Status:** Implemented. Server-side active face challenges include randomized prompts, user and purpose binding, expiry, movement validation, and one-time challenge consumption. Additive database migrations are provided.
**Precondition for Implementation:** Requires explicit approval for an additive database migration (`face_challenges` table).

---

## 1. Purpose
Complement passive single-frame/5-frame face PAD (ROSE-Youtu / MiniFASNetV2) with short-lived, randomized active facial challenges (`blink`, `turn_left`, `turn_right`, `nod`) to increase resistance against static printed photographs and unedited still-image presentation attacks, while preserving:
- Authenticated session & CSRF enforcement (`require_csrf`)
- Server-derived `user_id` (`resolve_target_user_id`)
- Circular face guide & quality gating (`validate_face_in_guide`)
- Strict fail-closed behavior before ArcFace identity extraction/matching.

---

## 2. Proposed Database Schema (Additive â€” Requires Approval)

Mirror `voice_challenges` in `backend/app/models/user.py` without modifying existing tables:

```sql
-- MySQL additive migration (proposed)
CREATE TABLE IF NOT EXISTS face_challenges (
    challenge_id VARCHAR(64) PRIMARY KEY,
    user_id VARCHAR(64) NOT NULL,
    purpose VARCHAR(32) NOT NULL DEFAULT 'verification',
    actions_json VARCHAR(255) NOT NULL,
    expires_at DATETIME NOT NULL,
    consumed_at DATETIME NULL,
    created_at DATETIME NOT NULL,
    INDEX ix_face_challenges_user_id (user_id),
    CONSTRAINT fk_face_challenges_user
        FOREIGN KEY (user_id) REFERENCES users(user_id)
);
```

- `actions_json`: JSON array of 1â€“2 randomized actions, e.g. `["blink", "turn_left"]`, drawn using `secrets.choice` / `secrets.randbelow` (never predictable client-side).
- `purpose`: `"enrollment"` or `"verification"` (prevents cross-purpose replay).
- `expires_at`: short TTL (e.g., `45` seconds from issuance).
- `consumed_at`: initially `NULL`; atomically stamped on consumption.

---

## 3. Challenge Lifecycle & Replay Protection

### A. Issuance (`GET /api/v1/face/challenge?purpose=verification|enrollment`)
- Protected by `Depends(get_current_user)`.
- Purges expired `face_challenges` rows (`expires_at <= utc_now()`).
- Generates a fresh UUID `challenge_id` and randomized action sequence (e.g., `blink` + one of `turn_left` / `turn_right` / `nod`).
- Stores `user_id = current_user.user_id`, `purpose`, `actions_json`, `expires_at`.
- Returns `{ challenge_id, actions, expires_in_seconds: 45, purpose }`.

### B. Submission (`POST /api/v1/face/enroll` and `POST /api/v1/face/verify`)
- Protected by `Depends(require_csrf)` and `resolve_target_user_id`.
- Accepts `challenge_id` plus a longer temporal sequence (e.g. `10â€“15` frames captured at `~150â€“200 ms` intervals covering `~2.0â€“3.0 s` so blink/turn motion is observable).
- **Ownership & Purpose Check (`_get_valid_face_challenge`):**
  - Missing `challenge_id` / unknown ID / wrong `purpose` â†’ `400`.
  - `challenge.user_id != target_user_id` â†’ `403` (does **not** consume owner's challenge).
  - `consumed_at is not None` or `expires_at <= utc_now()` â†’ `409`.
- **Atomic Single-Use Consumption (`_consume_face_challenge`):**
  - Conditional SQL `UPDATE face_challenges SET consumed_at = now WHERE challenge_id = :id AND user_id = :uid AND purpose = :purpose AND consumed_at IS NULL AND expires_at > now` verifying `rowcount == 1`.
  - For `/face/verify`, consume atomically before PAD/ArcFace so failed attempts cannot replay the same frame sequence.

---

## 4. Server-Side Temporal & Landmark Validation

Using the `InsightFace buffalo_l` models already present locally (`2d106det.onnx` for 106-point 2D landmarks including eye contours, and `1k3d68.onnx` for 3D landmarks/pose):

1. **Sequence Integrity & Anti-Static-Image Check:**
   - Verify frame count (`>= 10`), frame timestamps/order, and compute pixel/landmark frame-to-frame difference; reject near-identical static frames (`min_motion_delta` threshold) to stop identical-frame photo injection.
2. **Positioning & Quality Check:**
   - First and final (neutral) frames must pass `validate_face_in_guide(enforce_circle=True)` with single face (`len(faces) == 1`) and acceptable quality; intermediate turn frames allow yaw excursion while staying within the circular outer margin.
3. **Action Verifiers (Server-Side Only):**
   - **`blink`:** Compute Eye Aspect Ratio (EAR) from `2d106det` upper/lower eyelid landmarks for left and right eyes across frames:
     - Require baseline open EAR (`> EAR_OPEN_MIN`), a transient closed valley (`< EAR_CLOSED_MAX` lasting 1â€“4 frames), and recovery to open EAR (`> EAR_OPEN_MIN`).
   - **`turn_left` / `turn_right`:** Compute horizontal yaw proxy from nose-tip vs. left/right eye/cheek distances (or 3D pose yaw from `1k3d68`) across frames:
     - Require neutral start (`|yaw| < 8Â°`), peak excursion in the requested direction (`yaw <= -15Â°` or `yaw >= +15Â°` matching requested sign, accounting for unmirrored camera frame convention), and return toward neutral.
   - **`nod`:** Compute vertical pitch delta from nose-to-eye-line ratio / 3D pitch (`delta_pitch >= 10Â°`) returning to neutral.
4. **Action Ordering:**
   - When 2 actions are issued (`["blink", "turn_left"]`), verify the peak timestamp index of action 1 precedes action 2 (`idx_1 < idx_2`).
5. **Gating Order:**
   - Positioning & quality â†’ Active challenge compliance â†’ Passive Face PAD (`ROSE-Youtu` / evaluated PAD) â†’ ArcFace embedding extraction/matching (using neutral final frame) â†’ Result/Storage.
   - Failure or model unavailability at any step marks downstream `identity_matching` as `NOT_STARTED` and blocks ArcFace.

---

## 5. Known Limitations of Active Challenges
- Active blink/head-turn challenges resist static photos and still prints, **not** full video replays or real-time puppeted deepfakes unless combined with passive PAD, randomized unpredictable prompts, and (in Module 4) cross-modal AV synchronization.
- Lighting, glasses glare, and low-FPS webcams can increase BPCER on fast blinks (`~150 ms`), requiring real-webcam calibration of EAR thresholds and capture frame rate (`>= 8â€“10 FPS`) before enforcement.
