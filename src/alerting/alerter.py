"""Alert dispatcher: polls the `alerts` table and sends every un-notified alert to Slack (incoming webhook)
and/or e-mail (SMTP). With neither configured it prints the message (dry run).

Env: SLACK_WEBHOOK_URL | SMTP_HOST, SMTP_PORT (587), SMTP_USER, SMTP_PASS, ALERT_EMAIL_TO, ALERT_EMAIL_FROM
"""
import json
import logging
import os
import smtplib
import time
import urllib.request
from email.message import EmailMessage

from src.common import db

log = logging.getLogger("alerter")


def format_alert(a: dict) -> str:
    return (f"ANOMALY on {a['machine_id']}\n"
            f"event time (replayed): {a['event_time'].isoformat()}\n"
            f"detector: {a['detector']}  score: {a['score']:.3f}  threshold: {a['threshold']:.3f}  "
            f"consecutive windows: {a['consecutive']}\n"
            f"largest deviations from baseline: {a['top_metrics']}\n"
            f"raised at (wall clock): {a['created_at'].isoformat()}")


def send_slack(text: str):
    req = urllib.request.Request(os.environ["SLACK_WEBHOOK_URL"], data=json.dumps({"text": text}).encode(),
                                 headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=10).read()


def send_email(text: str, subject: str):
    msg = EmailMessage()
    msg["Subject"], msg["To"] = subject, os.environ["ALERT_EMAIL_TO"]
    msg["From"] = os.getenv("ALERT_EMAIL_FROM", os.getenv("SMTP_USER", "anomaly-stream@localhost"))
    msg.set_content(text)
    with smtplib.SMTP(os.environ["SMTP_HOST"], int(os.getenv("SMTP_PORT", "587")), timeout=15) as s:
        s.starttls()
        if os.getenv("SMTP_USER"):
            s.login(os.environ["SMTP_USER"], os.environ["SMTP_PASS"])
        s.send_message(msg)


def dispatch(a: dict) -> bool:
    text, sent = format_alert(a), False
    if os.getenv("SLACK_WEBHOOK_URL"):
        send_slack(text)
        sent = True
    if os.getenv("SMTP_HOST") and os.getenv("ALERT_EMAIL_TO"):
        send_email(text, f"[anomaly-stream] {a['machine_id']} anomaly")
        sent = True
    if not sent:
        print("[dry-run alert]\n" + text + "\n", flush=True)
    return True


def main():
    logging.basicConfig(level=logging.INFO)
    interval = float(os.getenv("ALERT_POLL_SECONDS", "3"))
    conn = db.connect()
    conn.autocommit = True
    log.info("alerter running (slack=%s, email=%s)", bool(os.getenv("SLACK_WEBHOOK_URL")), bool(os.getenv("SMTP_HOST")))
    while True:
        with conn.cursor() as cur:
            cur.execute("SELECT id, machine_id, event_time, detector, score, threshold, consecutive, top_metrics, "
                        "created_at FROM alerts WHERE NOT notified ORDER BY id LIMIT 50")
            cols = [d[0] for d in cur.description]
            for row in cur.fetchall():
                a = dict(zip(cols, row))
                try:
                    dispatch(a)
                    cur.execute("UPDATE alerts SET notified = TRUE, notified_at = clock_timestamp() WHERE id = %s", (a["id"],))
                except Exception as e:  # keep the alert pending and retry on the next poll
                    log.warning("alert %s not sent: %s", a["id"], e)
        time.sleep(interval)


if __name__ == "__main__":
    main()
