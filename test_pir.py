#!/usr/bin/env python3
"""
test_pir.py
───────────
Quick test to confirm HC-SR501 is wired and working.
Run this BEFORE starting the dashboard.

Usage:
    python3 test_pir.py

Wiring reminder:
    HC-SR501 VCC  → Pi Pin 2  (5V)
    HC-SR501 OUT  → Pi Pin 11 (GPIO 17)
    HC-SR501 GND  → Pi Pin 6  (GND)

Press Ctrl+C to stop.
"""

import time

PIR_PIN = 17   # BCM GPIO 17 = Physical Pin 11

print("\n" + "─"*44)
print("  HC-SR501 PIR Sensor Test")
print("  GPIO 17 (BCM) = Physical Pin 11")
print("─"*44)

try:
    import RPi.GPIO as GPIO
except ImportError:
    print("\n❌ RPi.GPIO not found.")
    print("   Run: pip install RPi.GPIO")
    raise SystemExit(1)

GPIO.setmode(GPIO.BCM)
GPIO.setup(PIR_PIN, GPIO.IN)

print("\n✅ GPIO ready. Waiting for motion...")
print("   Walk in front of sensor → you will see MOTION DETECTED")
print("   Press Ctrl+C to stop\n")

motion_count = 0

def on_motion(channel):
    global motion_count
    motion_count += 1
    now = time.strftime("%H:%M:%S")
    print(f"  [{now}] 🟡 MOTION DETECTED! (trigger #{motion_count})")

GPIO.add_event_detect(PIR_PIN, GPIO.RISING, callback=on_motion, bouncetime=2000)

try:
    while True:
        state = GPIO.input(PIR_PIN)
        print(f"\r  Sensor state: {'🟡 HIGH (motion)' if state else '⚫ LOW  (idle)  '}  "
              f"| Total triggers: {motion_count}", end="", flush=True)
        time.sleep(0.5)
except KeyboardInterrupt:
    print("\n\nStopped.")
finally:
    GPIO.cleanup()
