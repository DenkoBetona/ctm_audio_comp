"""
Генериране на тестови сигнали за експериментите.
"""
 
import numpy as np
from scipy import signal as sig
 
 
SR = 44100            # sample rate [Hz]
DURATION = 2.0        # seconds per signal
BIT_DEPTH = 16
MAX_AMP = 2 ** (BIT_DEPTH - 1) - 1   # 32767 за int16
 
 
def _quantize(x: np.ndarray, amp_scale: float = 0.8) -> np.ndarray:
    """Нормализиране + квантуване към 16-битов PCM."""
    x = x - np.mean(x)
    peak = np.max(np.abs(x))
    if peak > 0:
        x = x / peak * amp_scale
    return np.round(x * MAX_AMP).astype(np.int32)
 
 
def sine_440(sr=SR, dur=DURATION):
    """Чист синусоидален тон на 440 Hz - най-лесен за компресия."""
    t = np.arange(int(sr * dur)) / sr
    return _quantize(np.sin(2 * np.pi * 440 * t))
 
 
def chord_harmonic(sr=SR, dur=DURATION):
    """До-мажорен акорд с хармонични обертонове - хармоничен музикален сигнал."""
    t = np.arange(int(sr * dur)) / sr
    freqs = [261.63, 329.63, 392.00]  # C4, E4, G4
    x = np.zeros_like(t)
    for f in freqs:
        x += 1.0 * np.sin(2 * np.pi * f * t)
        x += 0.4 * np.sin(2 * np.pi * 2 * f * t)
        x += 0.2 * np.sin(2 * np.pi * 3 * f * t)
        x += 0.1 * np.sin(2 * np.pi * 4 * f * t)
    # Леко експоненциално затихване
    env = np.exp(-0.3 * t)
    return _quantize(x * env)
 
 
def speech_like(sr=SR, dur=DURATION):
    """
    Синтетична реч: глотален импулс (ниска честота с обертонове) -> формантен филтър.
    Имитира гласна 'а' с променлив основен тон.
    """
    n = int(sr * dur)
    t = np.arange(n) / sr
 
    # Варираща основна честота (F0) ~100-150 Hz
    f0 = 120 + 25 * np.sin(2 * np.pi * 1.3 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
 
    # Глотален източник: сума от хармонични с -6 dB/oct наклон
    glottal = np.zeros(n)
    for k in range(1, 30):
        glottal += (1.0 / k) * np.sin(k * phase)
 
    # Формантни филтри (резонанси на гласния тракт)
    def formant(x, f_center, bw):
        b, a = sig.iirfilter(2, [max(50, f_center - bw / 2), f_center + bw / 2],
                              btype='band', fs=sr)
        return sig.lfilter(b, a, x)
 
    # Форманти за 'а'
    out = (1.0 * formant(glottal, 700, 100) +
           0.6 * formant(glottal, 1220, 140) +
           0.3 * formant(glottal, 2600, 200))
 
    # Амплитудна обвивка (прости думи / паузи)
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 0.8 * t)
    env = np.clip(env ** 2, 0.05, 1.0)
 
    return _quantize(out * env, amp_scale=0.7)
 
 
def white_noise(sr=SR, dur=DURATION, seed=42):
    """Бял шум - максимално некорелиран сигнал, най-лошият случай за компресия."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(int(sr * dur))
    return _quantize(x, amp_scale=0.6)
 
 
def pink_noise(sr=SR, dur=DURATION, seed=42):
    """
    Розов шум (1/f) - ниските честоти доминират.
    Има известна корелация между отчетите -> умерена компресия.
    """
    rng = np.random.default_rng(seed)
    n = int(sr * dur)
    white = rng.standard_normal(n)
    # Филтриране в честотната област: /sqrt(f)
    f = np.fft.rfftfreq(n, 1 / sr)
    f[0] = 1.0
    spec = np.fft.rfft(white) / np.sqrt(f)
    x = np.fft.irfft(spec, n)
    return _quantize(x, amp_scale=0.6)
 
 
def chirp(sr=SR, dur=DURATION):
    """Линейно чуруликане 100 Hz -> 8000 Hz - непрекъснато променлив сигнал."""
    t = np.arange(int(sr * dur)) / sr
    x = sig.chirp(t, 100, dur, 8000, method='linear')
    return _quantize(x)
 
 
def near_silence(sr=SR, dur=DURATION, seed=7):
    """Тихо аудио с минимален фонов шум - много лесно за компресия."""
    rng = np.random.default_rng(seed)
    x = rng.integers(-2, 3, int(sr * dur)).astype(np.int32)
    return x  # вече е int32, без допълнително квантуване
 
 
# Речник с всички сигнали
SIGNALS = {
    'sine_440':        ('Чист тон 440 Hz',          sine_440),
    'chord':           ('Хармоничен акорд (C-E-G)', chord_harmonic),
    'chirp':           ('Чуруликане 100→8000 Hz',   chirp),
    'speech':          ('Синтетична реч',           speech_like),
    'pink_noise':      ('Розов шум',                pink_noise),
    'white_noise':     ('Бял шум',                  white_noise),
    'near_silence':    ('Почти тишина',             near_silence),
}
