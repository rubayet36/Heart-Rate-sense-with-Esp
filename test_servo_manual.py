#!/usr/bin/env python3
"""
test_servo_manual.py
────────────────────
Manual digital-write PWM test for SG90 servo motor on Raspberry Pi 5.
Bypasses the lgpio/gpiozero software PWM daemon to diagnose timing/library bugs.

Wiring reminder:
    Servo VCC (Red)          → Pi Pin 2  (5V)
    Servo GND (Brown/Black)  → Pi Pin 9  (GND)  <-- CRITICAL!
    Servo PWM (Yellow/Orange)→ Pi Pin 12 (GPIO 18)
"""

import time
import sys

SERVO_PIN = 18

print("\n" + "─"*55)
print("  SG90 Manual Software PWM Diagnostics")
print("  GPIO 18 (BCM) = Physical Pin 12")
print("─"*55 + "\n")

try:
    from gpiozero import DigitalOutputDevice
    pin = DigitalOutputDevice(SERVO_PIN)
    print("✅ GPIO Pin 18 initialized as DigitalOutputDevice successfully.")
except Exception as e:
    print(f"❌ Failed to initialize Pin 18: {e}")
    sys.exit(1)

def send_pulse(duration_ms, repetitions):
    """Sends a specific pulse width repeated for a duration."""
    pulse_sec = duration_ms / 1000.0
    period_sec = 0.020  # 50 Hz = 20ms period
    off_sec = period_sec - pulse_sec
    
    for _ in range(repetitions):
        pin.on()
        time.sleep(pulse_sec)
        pin.off()
        time.sleep(off_sec)

print("\n🚀 Starting manual sweep...")
print("   - Moving to Center (1.5ms pulse)")
print("   - Moving to Right (2.0ms pulse)")
print("   - Moving to Left (1.0ms pulse)")
print("   Press Ctrl+C to exit.\n")

try:
    while True:
        print("📍 Center (90 degrees)...", flush=True)
        send_pulse(1.5, 50)  # ~1 second of pulses
        time.sleep(1.5)
        
        print("📍 Right (180 degrees)...", flush=True)
        send_pulse(2.0, 50)
        time.sleep(1.5)
        
        print("📍 Center (90 degrees)...", flush=True)
        send_pulse(1.5, 50)
        time.sleep(1.0)
        
        print("📍 Left (0 degrees)...", flush=True)
        send_pulse(1.0, 50)
        time.sleep(1.5)
except KeyboardInterrupt:
    print("\n\nTest stopped by user.")
finally:
    print("Cleaning up GPIO...")
    pin.close()
    print("Goodbye!")
