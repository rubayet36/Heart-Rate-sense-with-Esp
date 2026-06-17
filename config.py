# config.py
import os
import requests
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage

# ── General Pins ─────────────────────────────────────────────────────────────
PIR_PIN = 17       # BCM GPIO 17 (Pin 11) for HC-SR501
SERVO_PIN = 18     # BCM GPIO 18 (Pin 12) for SG90 Servo
SOUND_PIN = 27     # BCM GPIO 27 (Pin 13) for KY-037 Sound Sensor

# ── Alert Cooldowns & Thresholds ─────────────────────────────────────────────
UNKNOWN_FACE_COOLDOWN = 120   # Alert once every 2 minutes for unknown face
HIGH_HR_COOLDOWN = 300        # Alert once every 5 minutes for high heart rate
HR_THRESHOLD = 100            # Heart rate threshold for alert (BPM)
BYPASS_PIR = False            # False = Use hardware PIR sensor (Normal Mode)
SOUND_COOLDOWN = 15           # Cooldown between sound alert notifications (seconds)
ENABLE_SOUND_ALERT = True     # Send notifications on loud sound
EYES_CLOSED_THRESHOLD = 0.20  # EAR value below which eyes are considered closed
EYES_CLOSED_DURATION = 1.5    # Continuous seconds eyes must be closed for distress alert

# ── Face Target Detection Zone (640x480 resolution) ───────────────────────────
ZONE_LEFT = 220
ZONE_TOP = 140
ZONE_RIGHT = 420
ZONE_BOTTOM = 340
ZONE_MARGIN = 120  # px — how far beside the box zone the person can stand and still trigger HR


def load_zone_config():
    global ZONE_LEFT, ZONE_TOP, ZONE_RIGHT, ZONE_BOTTOM
    import json
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'zone_config.json')
    try:
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                data = json.load(f)
                ZONE_LEFT = data.get('left', ZONE_LEFT)
                ZONE_TOP = data.get('top', ZONE_TOP)
                ZONE_RIGHT = data.get('right', ZONE_RIGHT)
                ZONE_BOTTOM = data.get('bottom', ZONE_BOTTOM)
    except Exception as e:
        print(f"[CONFIG] Error loading zone_config.json: {e}")

def save_zone_config(left, top, right, bottom):
    global ZONE_LEFT, ZONE_TOP, ZONE_RIGHT, ZONE_BOTTOM
    ZONE_LEFT = left
    ZONE_TOP = top
    ZONE_RIGHT = right
    ZONE_BOTTOM = bottom
    import json
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'zone_config.json')
    try:
        with open(config_path, 'w') as f:
            json.dump({'left': left, 'top': top, 'right': right, 'bottom': bottom}, f)
    except Exception as e:
        print(f"[CONFIG] Error saving zone_config.json: {e}")

load_zone_config()

# ── Telegram Configuration ───────────────────────────────────────────────────
ENABLE_TELEGRAM = True        # Set to False to disable Telegram
TELEGRAM_TOKEN = "8886526635:AAEmaWGCMNF-TZ92rECXtpeG6_Xhn0C0jpA"
TELEGRAM_CHAT_ID = "5348112966"

# ── Email Configuration ──────────────────────────────────────────────────────
ENABLE_EMAIL = False          # Set to True to enable Email notifications
EMAIL_SMTP_SERVER = "smtp.gmail.com"
EMAIL_SMTP_PORT = 587
EMAIL_SENDER = "your_gmail@gmail.com"
EMAIL_PASSWORD = "your_gmail_app_password"  # Must use Google App Password, not regular password
EMAIL_RECEIVER = "destination_email@gmail.com"

# ── Alert Helper Functions ───────────────────────────────────────────────────
def send_telegram_message(text):
    if not ENABLE_TELEGRAM or not TELEGRAM_TOKEN or TELEGRAM_TOKEN == "YOUR_TELEGRAM_BOT_TOKEN":
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML"}
    try:
        r = requests.post(url, json=payload, timeout=10)
        return r.status_code == 200
    except Exception as e:
        print(f"[ALERT ERROR] Failed to send Telegram message: {e}")
        return False

def send_telegram_photo(photo_path, caption):
    if not ENABLE_TELEGRAM or not TELEGRAM_TOKEN or TELEGRAM_TOKEN == "YOUR_TELEGRAM_BOT_TOKEN":
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
    try:
        with open(photo_path, 'rb') as f:
            files = {'photo': f}
            data = {'chat_id': TELEGRAM_CHAT_ID, 'caption': caption, 'parse_mode': 'HTML'}
            r = requests.post(url, files=files, data=data, timeout=15)
            return r.status_code == 200
    except Exception as e:
        print(f"[ALERT ERROR] Failed to send Telegram photo: {e}")
        return False

def send_email(subject, body, attachment_path=None):
    if not ENABLE_EMAIL or not EMAIL_SENDER or EMAIL_SENDER == "your_gmail@gmail.com":
        return False
    
    msg = MIMEMultipart()
    msg['From'] = EMAIL_SENDER
    msg['To'] = EMAIL_RECEIVER
    msg['Subject'] = subject
    msg.attach(MIMEText(body, 'plain'))
    
    if attachment_path and os.path.exists(attachment_path):
        try:
            with open(attachment_path, 'rb') as f:
                img_data = f.read()
                image = MIMEImage(img_data, name=os.path.basename(attachment_path))
                msg.attach(image)
        except Exception as e:
            print(f"[ALERT ERROR] Failed to attach image to email: {e}")
            
    try:
        server = smtplib.SMTP(EMAIL_SMTP_SERVER, EMAIL_SMTP_PORT)
        server.starttls()
        server.login(EMAIL_SENDER, EMAIL_PASSWORD)
        server.sendmail(EMAIL_SENDER, EMAIL_RECEIVER, msg.as_string())
        server.quit()
        return True
    except Exception as e:
        print(f"[ALERT ERROR] Failed to send Email: {e}")
        return False

def send_alert(message, image_path=None):
    """Sends alert through active channels."""
    success = True
    print(f"[ALERT] Sending: {message}")
    if ENABLE_TELEGRAM:
        if image_path and os.path.exists(image_path):
            success = success and send_telegram_photo(image_path, message)
        else:
            success = success and send_telegram_message(message)
    if ENABLE_EMAIL:
        success = success and send_email("CSI Pulse System Notification", message, image_path)
    return success
