# 🫀 CSI Heart Rate Monitor — Complete Build & Run Guide
### Part 1: Flash ESP32-S3 on Windows PC | Part 2: Run on Raspberry Pi 5

---

## Big Picture — Who Does What

```
┌─────────────────────────────────┐    ┌──────────────────────────────────────┐
│        WINDOWS PC               │    │         RASPBERRY PI 5               │
│                                 │    │                                      │
│  1. Install VS Code + ESP-IDF   │    │  1. Install Python + TensorFlow      │
│  2. Flash TX firmware → Board 1 │    │  2. Copy project files from PC       │
│  3. Flash RX firmware → Board 2 │    │  3. Collect training data            │
│                                 │    │  4. Train the LSTM model             │
│        (done after this)        │    │  5. Run real-time HR prediction      │
└─────────────────────────────────┘    └──────────────────────────────────────┘
```

---

# PART 1 — Windows PC: Flash the ESP32-S3 Boards

## Step 1 — Install VS Code

Download and install from: **https://code.visualstudio.com/**

---

## Step 2 — Install the ESP-IDF Extension

1. Open VS Code
2. Click the **Extensions** icon on the left sidebar (or `Ctrl+Shift+X`)
3. Search for **`ESP-IDF`**
4. Install the one by **Espressif Systems**

---

## Step 3 — Configure ESP-IDF

1. Press `Ctrl+Shift+P` to open the command palette
2. Type and select: **`ESP-IDF: Configure ESP-IDF Extension`**
3. Choose **`EXPRESS`** setup mode
4. Set:
   - **ESP-IDF Version**: `v5.2.2` (recommended)
   - **Download directory**: leave as default (e.g. `C:\esp`)
5. Click **Install** — it will download everything automatically (~1–2 GB, takes 5–10 min)
6. Wait until you see **"ESP-IDF installed successfully"**

---

## Step 4 — Clone the ESP-CSI Repository

Open PowerShell and run:

```powershell
cd C:\
git clone https://github.com/espressif/esp-csi.git
```

> If you don't have Git: download from **https://git-scm.com/download/win**

---

## Step 5 — Flash the TRANSMITTER (TX) Board — ESP32-S3 #1

### 5.1 Open the project
1. In VS Code: `File → Open Folder`
2. Navigate to: `C:\esp-csi\examples\get-started\csi_send`
3. Click **Select Folder**

### 5.2 Set the target chip
1. Press `Ctrl+Shift+P`
2. Type: **`ESP-IDF: Set Espressif Device Target`**
3. Select **`esp32s3`**
4. For the "OpenOCD" prompt — select **`ESP32-S3 chip (via builtin USB-JTAG)`** or just hit Enter

### 5.3 Connect the TX board
- Plug **ESP32-S3 #1** into your PC via USB
- Open **Device Manager** (right-click Start → Device Manager)
- Expand **Ports (COM & LPT)** — note the COM port (e.g. `COM3`)

> [!TIP]
> If you see "Unknown Device" instead of a COM port, install the CP210x or CH340 USB driver:
> - **CP210x**: https://www.silabs.com/developers/usb-to-uart-bridge-vcp-drivers
> - **CH340**: https://www.wch-ic.com/downloads/CH341SER_EXE.html

### 5.4 Set the COM port in VS Code
1. Press `Ctrl+Shift+P`
2. Type: **`ESP-IDF: Select Port to Use`**
3. Select your COM port (e.g. `COM3`)

### 5.5 Build and Flash
1. Press `Ctrl+Shift+P`
2. Type: **`ESP-IDF: Build, Flash and Start a Monitor on your Device`**
3. Wait — it builds and flashes automatically
4. You should see output like:
   ```
   I (xxx) csi_send: start sending...
   ```
5. Press `Ctrl+]` to exit the monitor

✅ **TX board is done!** Unplug it.

---

## Step 6 — Flash the RECEIVER (RX) Board — ESP32-S3 #2

### 6.1 Open the project
1. In VS Code: `File → Open Folder`
2. Navigate to: `C:\esp-csi\examples\get-started\csi_recv`
3. Click **Select Folder**

### 6.2 Repeat steps 5.2 → 5.5 with ESP32-S3 #2 plugged in

You should see output like:
```
I (xxx) csi_recv: CSI_DATA,...
```

Press `Ctrl+]` to exit.

✅ **RX board is done!**

---

## Step 7 — Copy the Project to Raspberry Pi

You need the `csi_hr` project files on the Pi. Do this from PowerShell on your PC:

```powershell
# Replace 192.168.X.X with your Pi's IP address
scp -r "C:\Users\Admin\Downloads\csi_hr-main\csi_hr-main" pi@192.168.X.X:~/csi_hr
```

> **Find your Pi's IP address:** On the Pi, open terminal and run `hostname -I`

Or copy to a USB drive and plug it into the Pi — then:
```bash
# On Pi terminal:
cp -r /media/pi/YOUR_USB/csi_hr-main ~/csi_hr
```

---

# PART 2 — Raspberry Pi 5: Set Up and Run

Connect to your Pi (either with keyboard/monitor directly, or via SSH from PC):

```powershell
# SSH from Windows PC:
ssh pi@192.168.X.X
```

---

## Step 8 — Install Python Dependencies on Pi

```bash
sudo apt-get update
sudo apt-get install -y python3-pip python3-venv

# Create a virtual environment
python3 -m venv ~/csi_hr_env
source ~/csi_hr_env/bin/activate

# Install required packages
pip install numpy scipy pyserial tensorflow
```

> [!NOTE]
> TensorFlow installation on Pi 5 takes ~5 minutes. If it fails, try:
> ```bash
> pip install tensorflow-aarch64
> ```

---

## Step 9 — Physical Hardware Setup

Place the boards like this:

```
[TX ESP32-S3] ←———— 1.5 to 2 meters ————→ [RX ESP32-S3]
                           YOU
                      (sit/stand here)
```

- **TX board**: Powered by USB (plug into PC, power bank, or Pi's other USB port)
- **RX board**: Plugged into **Raspberry Pi 5** via USB

> [!IMPORTANT]
> Both boards must be at roughly **the same height** as your chest.
> Keep the area between them **clear of furniture**.

---

## Step 10 — Check the Serial Port on Pi

```bash
# Plug in the RX board, then run:
ls /dev/ttyUSB* /dev/ttyACM*
```

You'll see something like `/dev/ttyUSB0` or `/dev/ttyACM0` — **note this down**.

If you get "Permission denied" when running the script later:
```bash
sudo usermod -aG dialout $USER
# Log out and back in for this to take effect
```

---

## Step 11 — Collect Training Data (REQUIRED — no model file is included)

> [!IMPORTANT]
> The project does **NOT** include a pre-trained `csi_hr.keras` model file.
> You must collect data and train your own. Follow these steps carefully.

### 11.1 — Enable data collection mode

```bash
cd ~/csi_hr
nano read_and_process_csi.py
```

Find line 47 and change it:
```python
# Change FROM:
COLLECT_TRAINING_DATA = False
# Change TO:
COLLECT_TRAINING_DATA = True
```
Save: `Ctrl+O`, Enter, `Ctrl+X`

### 11.2 — Run the collection script

```bash
source ~/csi_hr_env/bin/activate
cd ~/csi_hr
python3 read_and_process_csi.py -p /dev/ttyUSB0
```

You'll see lines being written. **Let it run for 10–15 minutes.**

During this time:
- Sit still for 5 minutes (resting heart rate ~60–70 BPM)
- Do 1 minute of jumping jacks or fast walking
- Sit back down for 5+ more minutes (elevated HR ~80–100 BPM, then dropping)

Press `Ctrl+C` to stop when done. A file `training_data.txt` is created.

### 11.3 — Create the ground truth heart rate file

While collecting, check your real heart rate every ~5 seconds (use phone camera on finger, smartwatch, or pulse oximeter).

Create a file `hr_data.txt` with one BPM value per line — **same number of lines as `training_data.txt`**:

```bash
wc -l training_data.txt   # check how many lines collected
nano hr_data.txt           # create the HR file
```

Example content of `hr_data.txt`:
```
68
68
69
68
70
...
```

> [!TIP]
> You don't need to be perfectly precise — rough BPM values every few seconds work fine.
> Duplicate a value if your heart rate didn't change much.

---

## Step 12 — Train the LSTM Model

```bash
source ~/csi_hr_env/bin/activate
cd ~/csi_hr
python3 train.py
```

Training will run for up to 5000 epochs and stop automatically when validation loss ≤ 0.01.
This may take **30 minutes to a few hours** on the Pi depending on data size.

When done, you'll see:
```
Model training complete!
```

And a file `csi_hr.keras` will be saved in `~/csi_hr/`.

---

## Step 13 — Switch Back to Prediction Mode

```bash
nano read_and_process_csi.py
```

Change line 47 back:
```python
COLLECT_TRAINING_DATA = False
```
Save: `Ctrl+O`, Enter, `Ctrl+X`

---

## Step 14 — Run Real-Time Heart Rate Prediction! 🎉

Make sure:
- TX board is powered and running
- RX board is plugged into Pi
- You are sitting between the two boards

```bash
source ~/csi_hr_env/bin/activate
cd ~/csi_hr
python3 read_and_process_csi.py -p /dev/ttyUSB0
```

**Expected output:**
```
open success
Collected 1 of 100 initial CSI samples.
Collected 2 of 100 initial CSI samples.
...
Collected 100 of 100 initial CSI samples.
72.4
71.9
73.1
72.8
```

The numbers are your **predicted heart rate in BPM!** 🫀

---

## 🔧 Troubleshooting

| Problem | Fix |
|---|---|
| COM port not showing (Windows) | Install CP210x or CH340 USB driver |
| ESP32-S3 won't flash | Hold `BOOT` button, then press `RST`, then release `BOOT` |
| `Permission denied: /dev/ttyUSB0` | `sudo usermod -aG dialout $USER` then re-login |
| `FileNotFoundError: csi_hr.keras` | You need to train first (Step 12) |
| `No module named 'tensorflow'` | `source ~/csi_hr_env/bin/activate` then `pip install tensorflow` |
| `No module named 'serial'` | `pip install pyserial` |
| Numbers look wrong / erratic | Make sure you're centered between boards and area is clear |

---

## ✅ Complete Checklist

```
WINDOWS PC:
[ ] Install VS Code
[ ] Install ESP-IDF extension and configure (v5.2.2)
[ ] Clone esp-csi repo to C:\esp-csi
[ ] Open csi_send → set target esp32s3 → flash TX board
[ ] Open csi_recv → set target esp32s3 → flash RX board
[ ] Copy csi_hr project files to Raspberry Pi

RASPBERRY PI 5:
[ ] Install Python venv + pip packages (tensorflow, scipy, pyserial, numpy)
[ ] Set up physical boards 1.5–2m apart, you in the middle
[ ] Plug RX board into Pi USB
[ ] Set COLLECT_TRAINING_DATA = True
[ ] Run script for 10–15 min, note BPM at intervals
[ ] Create hr_data.txt with matching BPM values
[ ] Run train.py → wait for csi_hr.keras to be saved
[ ] Set COLLECT_TRAINING_DATA = False
[ ] Run script → see real-time BPM output!
```
