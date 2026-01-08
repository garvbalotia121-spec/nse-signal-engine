import os, json
from datetime import datetime, time as dtime
import pytz

import numpy as np
import yfinance as yf
from email.message import EmailMessage
import smtplib
from twilio.rest import Client

# ===================== CONFIG =====================

TICKERS = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS"
]

INTERVAL = "1m"
PERIOD = "5d"

STATE_FILE = "signal_state.json"
MAX_MEMORY = 200

MIN_SCORE = 0.00010
EARLY_PERCENTILE = 50
LOOKBACK_MOVE = 30

IST = pytz.timezone("Asia/Kolkata")

# ===================== TIME GATE =====================

def market_open():
    now = datetime.now(IST)
    if now.weekday() >= 5:
        return False
    return dtime(9, 20) <= now.time() <= dtime(15, 20)

# ===================== ALERTS =====================

def send_email(subject, body):
    msg = EmailMessage()
    msg.set_content(body)
    msg["Subject"] = subject
    msg["From"] = os.getenv("EMAIL_ADDRESS")
    msg["To"] = os.getenv("EMAIL_SENT_TO")

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as s:
        s.login(os.getenv("EMAIL_ADDRESS"), os.getenv("EMAIL_PASSWORD"))
        s.send_message(msg)

def send_whatsapp(body):
    client = Client(
        os.getenv("TWILIO_ACCOUNT_SID"),
        os.getenv("TWILIO_AUTH_TOKEN")
    )
    from_whatsapp = "whatsapp:+14155238886"

    for to in os.getenv("WHATSAPP_TO").split(","):
        client.messages.create(
            body=body,
            from_=from_whatsapp,
            to=to.strip()
        )

# ===================== STATE =====================

def load_state():
    if not os.path.exists(STATE_FILE):
        return {}
    with open(STATE_FILE, "r") as f:
        return json.load(f)

def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f)

# ===================== KALMAN =====================

class Kalman:
    def __init__(self):
        self.x, self.P = 0.0, 1.0
        self.Q, self.R = 1e-5, 1e-3

    def update(self, z):
        Pp = self.P + self.Q
        K = Pp / (Pp + self.R)
        self.x += K * (z - self.x)
        self.P = (1 - K) * Pp
        return self.x

# ===================== MAIN =====================

def run():
    if not market_open():
        return

    state = load_state()

    for ticker in TICKERS:
        df = yf.download(ticker, period=PERIOD, interval=INTERVAL, progress=False).dropna()
        if len(df) < 100:
            continue

        price = df["Close"].values
        ret = np.zeros_like(price)
        ret[1:] = (price[1:] - price[:-1]) / price[:-1]

        # Bollinger Bands
        ma = np.mean(price[-20:])
        std = np.std(price[-20:])
        upper = ma + 2 * std
        lower = ma - 2 * std
        bb_expanding = std > np.std(price[-40:-20])

        # Vol + trend
        vol_fast = np.std(ret[-20:])
        vol_slow = np.std(ret[-60:])
        trend = price[-1] / price[-30] - 1

        # Kalman
        kf = Kalman()
        for r in ret[-50:]:
            signal = kf.update(r)

        score = signal * (vol_fast / vol_slow) * trend

        history = state.get(ticker, [])
        history.append(score)
        history = history[-MAX_MEMORY:]

        if len(history) >= 3:
            v = history[-1] - history[-2]
            a = history[-1] - 2*history[-2] + history[-3]

            early = score < np.percentile(history, EARLY_PERCENTILE)
            active = score > MIN_SCORE

            confidence = min(1.0, score / (np.percentile(history, 80) + 1e-6))
            size = "Small" if confidence < 0.4 else "Medium" if confidence < 0.7 else "Large"

            # ENTRY
            if active and early and v > 0 and a > 0 and bb_expanding:
                body = f"""
🚀 NSE EARLY MOMENTUM ALERT

Stock: {ticker}
Time: {datetime.now(IST).strftime('%H:%M')}
Price: ₹{price[-1]:.2f}

Confidence: {confidence:.2f}
Suggested Size: {size}

Action:
Early momentum ignition detected.
"""
                send_email(f"🚀 Entry Alert: {ticker}", body)
                send_whatsapp(body)

            # EXIT
            if ticker in state and score < history[-2] and price[-1] < ma:
                body = f"""
⚠️ NSE EXIT ALERT

Stock: {ticker}
Time: {datetime.now(IST).strftime('%H:%M')}

Momentum slowing.
"""
                send_email(f"⚠️ Exit Alert: {ticker}", body)
                send_whatsapp(body)

        state[ticker] = history

    save_state(state)

run()
