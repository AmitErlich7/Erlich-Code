"""Drums while a model call is pending, a trumpet fanfare when it answers.

Both sounds are made here from sine waves, so there are no audio files to ship
and no extra dependencies. They play through the system: winsound on Windows,
afplay on macOS, paplay or aplay on Linux. Any problem with sound is ignored,
because a missing speaker must never break a coding session.
"""

import array
import hashlib
import io
import math
import os
import random
import shutil
import subprocess
import sys
import threading
import wave
from functools import cache
from pathlib import Path

RATE = 22050
WAIT_SECONDS = 5  # the drums stop by themselves after this long
TEMPO = 132  # beats per minute of the drum pattern

CACHE_FOLDER = Path.home() / ".cache" / "erlich-code" / "sounds"
# Put drumroll.wav and fanfare.wav here to use your own sounds
CUSTOM_FOLDER = Path.home() / ".config" / "erlich-code" / "sounds"
FANFARE_SECONDS = 10  # the longest trumpet sound that will play

enabled = True
speaker = None  # chosen on first use; tests set their own
last_error = ""  # why the last sound did not play, shown by /sound
current = None  # "drums" or "fanfare" while one is playing
timer = None  # ends the drums after WAIT_SECONDS


def seconds_of(samples):
    return int(RATE * samples)


def to_wav(samples):
    """16-bit mono WAV bytes from floats between -1 and 1."""
    clipped = array.array("h", (int(max(-1.0, min(1.0, s)) * 32000) for s in samples))
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(clipped.tobytes())
    return out.getvalue()


def kick():
    """A low thump: a sine that falls from 160 Hz to 45 Hz and dies away."""
    samples, phase = [], 0.0
    for i in range(seconds_of(0.28)):
        t = i / RATE
        phase += 2 * math.pi * (45 + 115 * math.exp(-t * 28)) / RATE
        samples.append(math.sin(phase) * math.exp(-t * 11))
    return samples


def snare():
    """A crack: a burst of noise over a short 190 Hz body."""
    generator = random.Random(7)  # the same sound every time
    samples = []
    for i in range(seconds_of(0.18)):
        t = i / RATE
        noise = generator.uniform(-1, 1) * math.exp(-t * 26)
        body = math.sin(2 * math.pi * 190 * t) * math.exp(-t * 40)
        samples.append(0.7 * noise + 0.5 * body)
    return samples


def place(buffer, hit, at, gain=0.8):
    """Mix a drum hit into the buffer, starting at this many seconds."""
    start = seconds_of(at)
    for i, sample in enumerate(hit):
        if start + i < len(buffer):
            buffer[start + i] += sample * gain


@cache
def drums():
    """Five seconds of drums: kick and snare take turns on the eighth notes, the
    last second is a fast snare roll, and the sound fades out at the end."""
    buffer = [0.0] * seconds_of(WAIT_SECONDS)
    kick_hit, snare_hit = kick(), snare()
    step = 60 / TEMPO / 2
    roll_from = WAIT_SECONDS - 1.0

    n = 0
    while n * step < roll_from:
        place(buffer, snare_hit if n % 2 else kick_hit, n * step)
        n += 1
    at = roll_from
    while at < WAIT_SECONDS:
        place(buffer, snare_hit, at, gain=0.5 + 0.4 * (at - roll_from))  # swelling
        at += 0.075

    fade = seconds_of(0.35)
    for i in range(fade):
        buffer[len(buffer) - 1 - i] *= i / fade
    return to_wav(buffer)


def note(frequency, length, loudness=0.8):
    """One trumpet note: strong upper harmonics, a quick attack, a little vibrato."""
    samples = []
    count = seconds_of(length)
    for i in range(count):
        t = i / RATE
        vibrato = 1 + 0.006 * math.sin(2 * math.pi * 5.5 * t) * min(1, t * 4)
        attack = min(1.0, t / 0.025)
        release = min(1.0, (length - t) / 0.06)
        # Brass gets brighter as the note opens up
        brightness = min(1.0, 0.35 + t * 14)
        value = 0.0
        for harmonic in range(1, 9):
            weight = harmonic ** -0.75 * (brightness if harmonic > 2 else 1.0)
            value += weight * math.sin(2 * math.pi * frequency * vibrato * harmonic * t)
        samples.append(value * attack * max(release, 0.0) * loudness * 0.45)
    return samples


@cache
def fanfare():
    """Three quick notes and a long high one: G4 G4 G4 C5, then a held E5."""
    tune = [(392.00, 0.13), (392.00, 0.13), (392.00, 0.13), (523.25, 0.34), (659.25, 0.9)]
    samples = []
    for frequency, length in tune:
        samples += note(frequency, length)
        samples += [0.0] * seconds_of(0.03)
    return to_wav(samples)


class SystemSpeaker:
    """Plays WAV bytes with whatever this computer has, one sound at a time.

    Windows cannot play from memory without waiting for the sound to end, so
    every sound is first saved as a file in the cache folder."""

    def __init__(self, winsound=None, folder=None):
        self.process = None
        self.folder = Path(folder) if folder else CACHE_FOLDER
        self.winsound = winsound
        if winsound is None:
            try:
                import winsound as system_winsound  # only on Windows

                self.winsound = system_winsound
            except ImportError:
                pass
        self.command = None
        if self.winsound is None:
            for program in ("afplay", "paplay", "aplay"):
                if shutil.which(program):
                    self.command = program
                    break

    def file_for(self, wav):
        """The saved copy of this sound, written once."""
        file = self.folder / f"{hashlib.sha256(wav).hexdigest()[:16]}.wav"
        if not file.exists():
            self.folder.mkdir(parents=True, exist_ok=True)
            file.write_bytes(wav)
        return file

    def play(self, wav):
        file = self.file_for(wav)
        if self.winsound is not None:
            # A new sound replaces the one playing, so there is nothing to purge
            flags = self.winsound.SND_FILENAME | self.winsound.SND_ASYNC
            self.winsound.PlaySound(str(file), flags)
        elif self.command:
            self.stop()
            self.process = subprocess.Popen(
                [self.command, str(file)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            raise OSError("no way to play sound was found on this computer")

    def stop(self):
        if self.winsound is not None:
            self.winsound.PlaySound(None, self.winsound.SND_PURGE)
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
            self.process = None


def player():
    global speaker
    if speaker is None:
        speaker = SystemSpeaker()
    return speaker


QUIET = 600  # a 16-bit sample this small is silence (about -35 dB)


def without_leading_silence(body, channels, width, rate):
    """The sound from its first audible moment, so a clip that starts with
    silence does not seem to lag. Only 16-bit sound is trimmed."""
    if width != 2:
        return body
    samples = array.array("h")
    samples.frombytes(body[: len(body) // 2 * 2])
    if sys.byteorder == "big":
        samples.byteswap()
    for first in range(0, len(samples) - channels + 1, channels):
        if max(abs(s) for s in samples[first : first + channels]) > QUIET:
            start = max(0, first - int(0.01 * rate) * channels)  # keep the attack
            trimmed = samples[start:]
            if sys.byteorder == "big":
                trimmed.byteswap()
            return trimmed.tobytes()
    return b""  # nothing but silence


def custom(name, longest):
    """The user's own WAV file from the config folder, started at its first
    audible moment and cut to the longest time allowed, or None if there is
    no usable file."""
    try:
        data = (CUSTOM_FOLDER / f"{name}.wav").read_bytes()
        with wave.open(io.BytesIO(data)) as wav:
            channels, width, rate = wav.getnchannels(), wav.getsampwidth(), wav.getframerate()
            body = wav.readframes(wav.getnframes())
    except (OSError, wave.Error, EOFError):
        return None
    body = without_leading_silence(body, channels, width, rate)
    body = body[: int(longest * rate) * channels * width]
    if not body:
        return None
    out = io.BytesIO()
    with wave.open(out, "wb") as cut:
        cut.setnchannels(channels)
        cut.setsampwidth(width)
        cut.setframerate(rate)
        cut.writeframes(body)
    return out.getvalue()


def waiting_sound():
    """Your drumroll.wav if there is one (cut to the 5 second limit), else the
    built-in drums."""
    return custom("drumroll", WAIT_SECONDS) or drums()


def winning_sound():
    """Your fanfare.wav if there is one, else the built-in trumpet."""
    return custom("fanfare", FANFARE_SECONDS) or fanfare()


def play(wav_maker, kind):
    """Start a sound and remember which kind is playing."""
    global current, last_error
    if not enabled or os.environ.get("ERLICH_MUTE"):
        return
    try:
        player().play(wav_maker())
        current = kind
    except Exception as error:  # sound is a nicety, never a reason to stop working
        last_error = f"{type(error).__name__}: {error}"


def cancel_timer():
    global timer
    if timer is not None:
        timer.cancel()
        timer = None


def start_waiting():
    """Start the drums, for the moment a request is fired. They stop on their
    own once the five second timer runs out, and stop() ends them sooner."""
    global timer
    cancel_timer()
    play(waiting_sound, "drums")
    if current == "drums":
        timer = threading.Timer(WAIT_SECONDS, stop)
        timer.daemon = True
        timer.start()


def stop(everything=False):
    """Silence the drums, for example because the request is finished. A
    trumpet that has already started is left to play unless everything is True."""
    global current
    cancel_timer()
    try:
        if speaker is not None and (current == "drums" or (everything and current)):
            speaker.stop()
            current = None
    except Exception:
        pass


def win():
    """The trumpet fanfare for an answer. It takes over from the drums."""
    cancel_timer()
    play(winning_sound, "fanfare")


def set_enabled(on):
    global enabled
    enabled = on
    if not on:
        stop(everything=True)
