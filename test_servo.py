#!/usr/bin/env python3
"""
test_servo.py
─────────────
Quick test to confirm SG90 servo motor is wired and working.
Run this BEFORE starting the dashboard.

Usage:
    python3 test_servo.py

Wiring reminder:
    Servo VCC (Red)          → Pi Pin 2  (5V)
    Servo GND (Brown/Black)  → Pi Pin 9  (GND)  <-- CRITICAL!
    Servo PWM (Yellow/Orange)→ Pi Pin 12 (GPIO 18)

Press Ctrl+C to stop.
"""

import time
import sys

SERVO_PIN = 18   # BCM GPIO 18 = Physical Pin 12

print("\n" + "─"*50)
print("  SG90 Servo Motor Test")
print("  GPIO 18 (BCM) = Physical Pin 12")
print("─"*50)

print("\n🔍 Step 1: Checking GPIO pin factory...")
try:
    import gpiozero
    from gpiozero import AngularServo
    
    # Print out what pin factory gpiozero is using by default
    default_factory = gpiozero.Device.pin_factory.__class__.__name__
    print(f"✅ Default Pin Factory: {default_factory}")
except ImportError as e:
    print("\n❌ gpiozero or dependencies not found.")
    print("   Run: pip install gpiozero lgpio")
    print(f"   Error details: {e}")
    sys.exit(1)
except AttributeError:
    print("✅ gpiozero imported (pin factory info unavailable).")

print("\n🔍 Step 2: Creating AngularServo instance...")
try:
    # SG90 configuration: 50Hz, pulse width 0.5ms (0.0005) to 2.5ms (0.0025) maps to -90 to +90 degrees
    # We will try the default factory.
    servo = AngularServo(
        SERVO_PIN, 
        min_angle=-90, 
        max_angle=90, 
        min_pulse_width=0.0005, 
        max_pulse_width=0.0025
    )
    print("✅ AngularServo initialized successfully.")
except Exception as e:
    print(f"\n❌ Failed to initialize AngularServo: {e}")
    print("If you are on Pi 5, ensure 'lgpio' package is installed:")
    print("   sudo apt install python3-lgpio")
    sys.exit(1)

print("\n🚀 Step 3: Running motion test...")
print("   We will sweep the servo to different angles.")
print("   Ensure the Brown/Black wire is connected to Pin 9 (GND)!")
print("   Press Ctrl+C to exit.\n")

try:
    angles = [0, 45, 90, 45, 0, -45, -90, -45]
    while True:
        for angle in angles:
            print(f"   Moving to {angle:3d} degrees...", end="", flush=True)
            servo.angle = angle
            time.sleep(1.0)
            print(" Done")
except KeyboardInterrupt:
    print("\n\nTest stopped by user.")
finally:
    print("Detaching servo and cleaning up...")
    try:
        servo.detach()
    except:
        pass
    print("Goodbye!")
