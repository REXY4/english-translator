import soundcard as sc
import sounddevice as sd
import numpy as np
from scipy.signal import resample
from collections import deque
from faster_whisper import WhisperModel

# -----------------------------
# CONFIG
# -----------------------------
WHISPER_RATE = 16000     # whisper HANYA 16kHz
CAPTURE_RATE = 48000     # rate asli soundcard
FRAME = 1024
JITTER = deque(maxlen=4)

# -----------------------------
# INIT Whisper
# -----------------------------
model = WhisperModel("small", device="auto")

def to_mono(x):
    return x[:, 0] if x.ndim > 1 else x

def resample_to_16k(audio):
    target_len = int(len(audio) * WHISPER_RATE / CAPTURE_RATE)
    return resample(audio, target_len).astype(np.float32, order='C')


print("🎧 Realtime Whisper + Monitoring (CTRL+C untuk stop)\n")

# -----------------------------
# Ambil LOOPBACK AUDIO
# -----------------------------
speaker = sc.default_speaker()
loopback = sc.get_microphone(
    id=speaker.id,
    include_loopback=True
)

buffer_whisper = np.zeros(0, dtype=np.float32)

with loopback.recorder(samplerate=CAPTURE_RATE, channels=2, blocksize=FRAME) as rec:
    with sd.OutputStream(samplerate=CAPTURE_RATE, channels=1) as out:

        while True:
            frame = rec.record(FRAME)  # --- AMBIL AUDIO
            mono = to_mono(frame)      # --- KE MONO

          
            JITTER.append(mono)
            if len(JITTER) < JITTER.maxlen:
                continue

            audio_clean = JITTER[-1].astype(np.float32, order='C')

       
            out.write(audio_clean.reshape(-1, 1))  # playback realtime

            # -------------------------
            #   MASUKKAN KE BUFFER WHISPER
            # -------------------------
            audio_16k = resample_to_16k(audio_clean)
            buffer_whisper = np.concatenate([buffer_whisper, audio_16k])

            # -------------------------
            #   TRANSCRIBE PER 1 DETIK
            # -------------------------
            if len(buffer_whisper) >= WHISPER_RATE:  # 1 detik
                segments, _ = model.transcribe(buffer_whisper, language="en")
                text = "".join(seg.text for seg in segments).strip()

                if text:
                    print("🗣", text)

                buffer_whisper = np.zeros(0, dtype=np.float32)
