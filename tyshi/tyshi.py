from collections import defaultdict, deque
from datetime import datetime
from enum import Enum, auto
from pathlib import Path
import textwrap
import time

import cv2
import mediapipe as mp
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
VIDEO_DIR = BASE_DIR / "fall_videos"
REPORT_DIR = BASE_DIR / "fall_reports"
VIDEO_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)


DOWNWARD_VELOCITY_THRESHOLD = 0.45
MIN_JOINTS_TRIGGER = 2
POSTURE_CONFIRM_TIME = 0.6
GROUND_PROXIMITY_MARGIN = 0.08
HISTORY_FRAMES = 12


VELOCITY_JOINTS = [
    mp_pose.PoseLandmark.NOSE,
    mp_pose.PoseLandmark.LEFT_SHOULDER,
    mp_pose.PoseLandmark.RIGHT_SHOULDER,
    mp_pose.PoseLandmark.LEFT_HIP,
    mp_pose.PoseLandmark.RIGHT_HIP,
]


IMPACT_JOINTS = {
    mp_pose.PoseLandmark.NOSE: "Head",
    mp_pose.PoseLandmark.LEFT_SHOULDER: "Left Shoulder",
    mp_pose.PoseLandmark.RIGHT_SHOULDER: "Right Shoulder",
    mp_pose.PoseLandmark.LEFT_ELBOW: "Left Elbow",
    mp_pose.PoseLandmark.RIGHT_ELBOW: "Right Elbow",
    mp_pose.PoseLandmark.LEFT_WRIST: "Left Wrist",
    mp_pose.PoseLandmark.RIGHT_WRIST: "Right Wrist",
    mp_pose.PoseLandmark.LEFT_HIP: "Left Hip",
    mp_pose.PoseLandmark.RIGHT_HIP: "Right Hip",
    mp_pose.PoseLandmark.LEFT_KNEE: "Left Knee",
    mp_pose.PoseLandmark.RIGHT_KNEE: "Right Knee",
    mp_pose.PoseLandmark.LEFT_ANKLE: "Left Ankle",
    mp_pose.PoseLandmark.RIGHT_ANKLE: "Right Ankle",
}


INJURY_PROFILES = {
    "Head": ("HIGH", "Traumatic brain injury | Cervical fracture | Concussion"),
    "Left Shoulder": ("HIGH", "Proximal humerus fracture | AC joint dislocation | Rotator cuff tear"),
    "Right Shoulder": ("HIGH", "Proximal humerus fracture | AC joint dislocation | Rotator cuff tear"),
    "Left Elbow": ("MEDIUM", "Radial head fracture | Olecranon fracture | Elbow dislocation"),
    "Right Elbow": ("MEDIUM", "Radial head fracture | Olecranon fracture | Elbow dislocation"),
    "Left Wrist": ("MEDIUM", "Colles fracture | Scaphoid fracture | TFCC tear"),
    "Right Wrist": ("MEDIUM", "Colles fracture | Scaphoid fracture | TFCC tear"),
    "Left Hip": ("HIGH", "Hip fracture | Pelvic fracture | Greater trochanter contusion"),
    "Right Hip": ("HIGH", "Hip fracture | Pelvic fracture | Greater trochanter contusion"),
    "Left Knee": ("MEDIUM", "Patellar fracture | MCL or ACL sprain | Tibial plateau fracture"),
    "Right Knee": ("MEDIUM", "Patellar fracture | MCL or ACL sprain | Tibial plateau fracture"),
    "Left Ankle": ("LOW", "Ankle sprain | Malleolus fracture | Achilles strain"),
    "Right Ankle": ("LOW", "Ankle sprain | Malleolus fracture | Achilles strain"),
}


RISK_COLOURS = {
    "HIGH": (0, 0, 255),
    "MEDIUM": (0, 140, 255),
    "LOW": (0, 200, 80),
}


class FallState(Enum):
    IDLE = auto()
    VELOCITY_SPIKE = auto()
    FALLING = auto()
    CONFIRMED = auto()


cap = cv2.VideoCapture(0)
fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30

frame_buffer = deque(maxlen=5 * fps)
landmark_history = deque(maxlen=HISTORY_FRAMES)

state = FallState.IDLE
posture_start_time = None
prev_landmarks = None
prev_time = None

ankle_y_samples = deque(maxlen=30)
estimated_floor_y = 1.0

fall_display_until = 0
impact_part = None
injury_risk = None
injury_detail = None

last_spike_count = 0
max_spike_count = 0
fall_started_at = None
event_counter = 0


def update_floor_estimate(lm):
    global estimated_floor_y
    left_vis = lm[mp_pose.PoseLandmark.LEFT_ANKLE].visibility
    right_vis = lm[mp_pose.PoseLandmark.RIGHT_ANKLE].visibility
    if left_vis > 0.5 and right_vis > 0.5:
        avg_ankle_y = (
            lm[mp_pose.PoseLandmark.LEFT_ANKLE].y
            + lm[mp_pose.PoseLandmark.RIGHT_ANKLE].y
        ) / 2
        ankle_y_samples.append(avg_ankle_y)
        estimated_floor_y = float(np.percentile(list(ankle_y_samples), 85))


def detect_impact_part(history, floor_y):
    if not history:
        return "Unknown"

    joint_max_y = defaultdict(float)
    joint_first_close = {}

    for frame_idx, snapshot in enumerate(history):
        for joint, y in snapshot.items():
            if y > joint_max_y[joint]:
                joint_max_y[joint] = y
            threshold = floor_y - GROUND_PROXIMITY_MARGIN
            if y >= threshold and joint not in joint_first_close:
                joint_first_close[joint] = frame_idx

    if joint_first_close:
        first_joint = min(joint_first_close, key=joint_first_close.get)
    else:
        first_joint = max(joint_max_y, key=joint_max_y.get)

    return IMPACT_JOINTS.get(first_joint, "Unknown")


def get_recommendation(risk, part):
    if risk == "HIGH":
        return (
            f"The detected impact area was {part.lower()}, so urgent evaluation is recommended. "
            "Please check for pain, dizziness, confusion, bleeding, or inability to stand."
        )
    if risk == "MEDIUM":
        return (
            f"The fall appears to have stressed the {part.lower()}. "
            "Monitor swelling, reduced movement, and persistent pain, and seek medical review if symptoms continue."
        )
    return (
        f"The detected impact area was {part.lower()}. "
        "Continue to monitor the patient and rest the affected area if discomfort develops."
    )


def generate_patient_report(event):
    headline = (
        f"On {event['timestamp_human']}, the system detected a fall and estimated that the first major "
        f"impact happened around the {event['impact_part'].lower()}."
    )
    severity_line = (
        f"The current injury risk estimate is {event['injury_risk']}. "
        f"Possible injuries flagged by the system include {event['injury_detail'].replace('|', ',')}."
    )
    motion_line = (
        f"Motion analysis observed a peak downward spike count of {event['max_spike_count']} monitored joints, "
        f"with posture confirmation after {event['confirmation_seconds']:.2f} seconds."
    )
    environment_line = (
        f"The estimated floor reference at detection time was {event['estimated_floor_y']:.3f} in normalized frame coordinates. "
        f"The saved clip includes roughly {event['clip_seconds']:.1f} seconds of buffered footage."
    )
    recommendation = get_recommendation(event["injury_risk"], event["impact_part"])

    wrapped_summary = "\n".join(textwrap.wrap(headline, width=90))
    wrapped_severity = "\n".join(textwrap.wrap(severity_line, width=90))
    wrapped_motion = "\n".join(textwrap.wrap(motion_line, width=90))
    wrapped_environment = "\n".join(textwrap.wrap(environment_line, width=90))
    wrapped_recommendation = "\n".join(textwrap.wrap(recommendation, width=90))

    return (
        f"Fall Incident Report #{event['event_id']}\n"
        f"{'=' * 72}\n"
        f"Generated at: {event['generated_at']}\n"
        f"Incident time: {event['timestamp_human']}\n"
        f"Video file: {event['video_path']}\n"
        f"Impact area: {event['impact_part']}\n"
        f"Risk level: {event['injury_risk']}\n"
        f"Possible injuries: {event['injury_detail']}\n"
        f"\n"
        f"Patient Summary\n"
        f"{'-' * 72}\n"
        f"{wrapped_summary}\n\n"
        f"{wrapped_severity}\n\n"
        f"{wrapped_motion}\n\n"
        f"{wrapped_environment}\n\n"
        f"{wrapped_recommendation}\n\n"
        f"Important note\n"
        f"{'-' * 72}\n"
        f"This report is an automated support summary, not a medical diagnosis. "
        f"If the patient has severe pain, head injury symptoms, confusion, trouble breathing, "
        f"or cannot stand safely, seek emergency help.\n"
    )


def save_fall_clip(frames, fps_val, suffix=""):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = VIDEO_DIR / f"fall_{timestamp}{suffix}.mp4"
    h, w, _ = frames[0].shape
    out = cv2.VideoWriter(
        str(filename),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps_val,
        (w, h),
    )
    for frame in frames:
        out.write(frame)
    out.release()
    print(f"[SAVED VIDEO] {filename}")
    return filename, timestamp


def save_fall_report(event):
    report_path = REPORT_DIR / f"fall_report_{event['timestamp_token']}_{event['event_id']:03d}.txt"
    report_text = generate_patient_report(event)
    report_path.write_text(report_text, encoding="utf-8")
    print(f"[SAVED REPORT] {report_path}")
    return report_path


def draw_overlay(frame, part, risk, detail, floor_y):
    colour = RISK_COLOURS.get(risk, (255, 255, 255))
    h, w = frame.shape[:2]

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 180), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    cv2.putText(frame, "FALL DETECTED", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3)
    cv2.putText(frame, f"Impact: {part}", (20, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.85, colour, 2)
    cv2.putText(frame, f"Risk: {risk}", (20, 126), cv2.FONT_HERSHEY_SIMPLEX, 0.75, colour, 2)

    detail_lines = textwrap.wrap(detail.replace("|", ","), width=52)
    y = 158
    for line in detail_lines[:2]:
        cv2.putText(frame, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 210, 210), 1)
        y += 20

    floor_px = int(floor_y * h)
    cv2.line(frame, (0, floor_px), (w, floor_px), (0, 255, 255), 1)
    cv2.putText(frame, "est. floor", (w - 110, max(floor_px - 6, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)


def reset_fall_state():
    global state, posture_start_time, prev_landmarks, prev_time
    global fall_started_at, max_spike_count, last_spike_count

    state = FallState.IDLE
    posture_start_time = None
    prev_landmarks = None
    prev_time = None
    fall_started_at = None
    max_spike_count = 0
    last_spike_count = 0


print(f"[INFO] Videos will be saved in: {VIDEO_DIR}")
print(f"[INFO] Reports will be saved in: {REPORT_DIR}")


try:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame_buffer.append(frame.copy())

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)
        now = time.time()

        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            snapshot = {joint: lm[joint].y for joint in IMPACT_JOINTS}
            landmark_history.append(snapshot)

            if state == FallState.IDLE:
                update_floor_estimate(lm)

            if prev_landmarks is not None and state in (FallState.IDLE, FallState.VELOCITY_SPIKE):
                dt = max(now - prev_time, 1e-6)
                spikes = sum(
                    1
                    for joint in VELOCITY_JOINTS
                    if (lm[joint].y - prev_landmarks[joint].y) / dt > DOWNWARD_VELOCITY_THRESHOLD
                )
                last_spike_count = spikes
                max_spike_count = max(max_spike_count, spikes)

                if spikes >= MIN_JOINTS_TRIGGER and state == FallState.IDLE:
                    state = FallState.VELOCITY_SPIKE
                    posture_start_time = now
                    fall_started_at = now

            if state == FallState.VELOCITY_SPIKE:
                head_y = lm[mp_pose.PoseLandmark.NOSE].y
                hip_y = (
                    lm[mp_pose.PoseLandmark.LEFT_HIP].y
                    + lm[mp_pose.PoseLandmark.RIGHT_HIP].y
                ) / 2

                if abs(head_y - hip_y) < 0.22:
                    state = FallState.FALLING
                    if posture_start_time is None:
                        posture_start_time = now
                else:
                    reset_fall_state()

            if state == FallState.FALLING and posture_start_time is not None:
                if now - posture_start_time > POSTURE_CONFIRM_TIME:
                    state = FallState.CONFIRMED

            prev_landmarks = lm
            prev_time = now

            mp_draw.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=4),
                mp_draw.DrawingSpec(color=(255, 0, 0), thickness=2),
            )

        key = cv2.waitKey(1) & 0xFF
        if key == 32:
            if fall_started_at is None:
                fall_started_at = now
            if posture_start_time is None:
                posture_start_time = now
            state = FallState.CONFIRMED

        if state == FallState.CONFIRMED and frame_buffer:
            impact_part = detect_impact_part(list(landmark_history), estimated_floor_y)
            risk, detail = INJURY_PROFILES.get(impact_part, ("LOW", "Minor soft tissue injury"))
            injury_risk = risk
            injury_detail = detail

            video_path, timestamp_token = save_fall_clip(
                list(frame_buffer),
                fps,
                suffix=f"_{impact_part.replace(' ', '_')}",
            )

            event_counter += 1
            incident_dt = datetime.now()
            confirmation_seconds = 0.0
            if fall_started_at is not None:
                confirmation_seconds = max(now - fall_started_at, 0.0)

            event = {
                "event_id": event_counter,
                "generated_at": incident_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "timestamp_human": incident_dt.strftime("%d %B %Y %I:%M:%S %p"),
                "timestamp_token": timestamp_token,
                "impact_part": impact_part,
                "injury_risk": injury_risk,
                "injury_detail": injury_detail,
                "estimated_floor_y": estimated_floor_y,
                "max_spike_count": max_spike_count or last_spike_count,
                "confirmation_seconds": confirmation_seconds,
                "clip_seconds": len(frame_buffer) / float(fps or 30),
                "video_path": str(video_path),
            }
            report_path = save_fall_report(event)

            print(f"\n[FALL] Impact part : {impact_part}")
            print(f"[FALL] Risk level  : {injury_risk}")
            print(f"[FALL] Injuries    : {injury_detail}")
            print(f"[FALL] Video saved : {video_path}")
            print(f"[FALL] Report saved: {report_path}\n")

            fall_display_until = now + 5
            landmark_history.clear()
            frame_buffer.clear()
            reset_fall_state()

        if now < fall_display_until and impact_part:
            draw_overlay(frame, impact_part, injury_risk, injury_detail, estimated_floor_y)
        else:
            floor_px = int(estimated_floor_y * frame.shape[0])
            cv2.line(frame, (0, floor_px), (frame.shape[1], floor_px), (0, 255, 100), 1)
            cv2.putText(frame, f"State: {state.name}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 1)
            cv2.putText(
                frame,
                f"Saved videos: {VIDEO_DIR.name}",
                (10, 54),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (180, 180, 180),
                1,
            )

        cv2.imshow("Tyshi Fall + Impact Detection", frame)

        if key in (ord("q"), 27):
            break

finally:
    cap.release()
    pose.close()
    cv2.destroyAllWindows()
