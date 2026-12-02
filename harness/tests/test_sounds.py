import array
import io
import wave
from pathlib import Path

import pytest

from erlich_code import cli, sounds, ui


class FakeSpeaker:
    def __init__(self):
        self.events = []

    def play(self, wav):
        self.events.append(("play", wav))

    def stop(self):
        self.events.append(("stop", None))

    def names(self):
        return [name for name, _ in self.events]


@pytest.fixture
def speaker(monkeypatch, tmp_path):
    fake = FakeSpeaker()
    # An empty folder, so a person's own sound files never change these tests
    monkeypatch.setattr(sounds, "CUSTOM_FOLDER", tmp_path / "no-custom-sounds")
    monkeypatch.setattr(sounds, "speaker", fake)
    monkeypatch.setattr(sounds, "enabled", True)
    monkeypatch.setattr(sounds, "current", None)
    monkeypatch.delenv("ERLICH_MUTE", raising=False)
    yield fake
    sounds.cancel_timer()


@pytest.fixture
def terminal(monkeypatch):
    """Pretend a person is at a terminal, so sounds may play. The input line
    stays plain, because there is no real console to draw it in."""
    monkeypatch.setattr(ui, "interactive", lambda: True)
    monkeypatch.setattr(
        ui, "read_request",
        lambda commands, status, models=None, toggle=None: input("Request: "),
    )


def read(wav_bytes):
    with wave.open(io.BytesIO(wav_bytes)) as wav:
        samples = array.array("h")
        samples.frombytes(wav.readframes(wav.getnframes()))
        return wav.getnframes() / wav.getframerate(), samples


def test_the_drums_last_exactly_the_five_second_timeout():
    seconds, samples = read(sounds.drums())

    assert seconds == pytest.approx(5.0, abs=0.01)
    assert sounds.WAIT_SECONDS == 5
    loudest = max(abs(s) for s in samples)
    assert loudest > 10000  # a real, loud sound
    assert max(abs(s) for s in samples[-500:]) < loudest * 0.1  # fading out


def test_the_drums_are_a_pattern_not_one_hit():
    _, samples = read(sounds.drums())
    quiet_gaps = sum(
        1 for start in range(0, len(samples) - 2000, 2000)
        if max(abs(s) for s in samples[start : start + 2000]) < 3000
    )

    assert quiet_gaps >= 1  # there are beats, with space between them


def test_the_fanfare_is_a_short_audible_trumpet_tune():
    seconds, samples = read(sounds.fanfare())

    assert 1.0 < seconds < 3.0
    assert max(abs(s) for s in samples) > 8000


def test_both_sounds_are_valid_16_bit_mono_wav_files():
    for wav_bytes in (sounds.drums(), sounds.fanfare()):
        with wave.open(io.BytesIO(wav_bytes)) as wav:
            assert (wav.getnchannels(), wav.getsampwidth()) == (1, 2)


def test_waiting_starts_the_drums_and_stopping_silences_them(speaker):
    sounds.start_waiting()
    sounds.stop()

    assert speaker.names() == ["play", "stop"]
    assert speaker.events[0][1] == sounds.drums()


def test_winning_plays_the_fanfare(speaker):
    sounds.win()

    assert speaker.events == [("play", sounds.fanfare())]


def test_muting_silences_everything(speaker):
    sounds.set_enabled(False)
    sounds.start_waiting()
    sounds.win()

    assert [name for name in speaker.names() if name == "play"] == []


def test_the_environment_can_mute_it_too(speaker, monkeypatch):
    monkeypatch.setenv("ERLICH_MUTE", "1")

    sounds.win()

    assert speaker.events == []


def test_a_broken_speaker_never_breaks_the_program(monkeypatch):
    class Broken:
        def play(self, wav):
            raise OSError("no sound card")

        def stop(self):
            raise OSError("no sound card")

    monkeypatch.setattr(sounds, "speaker", Broken())
    monkeypatch.setattr(sounds, "enabled", True)

    sounds.start_waiting()
    sounds.stop()
    sounds.win()


def test_the_drums_start_when_a_request_is_fired_and_stop_when_it_is_answered(
    speaker, terminal
):
    with ui.waiting_for_answer():
        assert speaker.names() == ["play"]

    assert speaker.names() == ["play", "stop"]


def test_the_drums_stop_even_when_the_request_fails(speaker, terminal):
    with pytest.raises(RuntimeError):
        with ui.waiting_for_answer():
            raise RuntimeError("the call failed")

    assert speaker.names() == ["play", "stop"]


def test_the_spinner_for_a_single_model_call_makes_no_sound(speaker, terminal):
    with ui.thinking("Calling a model..."):
        pass

    assert speaker.events == []


def test_the_trumpet_is_not_cut_off_when_the_request_ends(speaker, terminal):
    with ui.waiting_for_answer():
        ui.celebrate()

    assert speaker.names() == ["play", "play"]  # drums, trumpet, and no stop
    assert speaker.events[1][1] == sounds.fanfare()


def test_the_drums_stop_on_their_own_when_the_five_second_timer_runs_out(
    speaker, terminal, monkeypatch
):
    import time

    sounds.drums()  # built before the timer is shortened, so the cache is right
    monkeypatch.setattr(sounds, "WAIT_SECONDS", 0.05)

    sounds.start_waiting()
    time.sleep(0.4)

    assert speaker.names() == ["play", "stop"]
    assert sounds.current is None


def test_the_timer_is_five_seconds():
    assert sounds.WAIT_SECONDS == 5


def test_a_request_with_many_model_calls_starts_the_drums_only_once(
    speaker, terminal, tmp_path, typed, monkeypatch
):
    from test_agent import APPLY, DONE, READ, Session

    session = Session(tmp_path, monkeypatch)

    session.run(READ, READ, APPLY, DONE, extra=["--auto"])

    plays = [wav for name, wav in speaker.events if name == "play"]
    assert plays == [sounds.drums(), sounds.fanfare()]
    assert speaker.events[-1][0] == "play"  # the trumpet is the last thing heard


def test_the_drums_go_quiet_while_you_decide_on_a_change(
    speaker, terminal, tmp_path, monkeypatch
):
    from test_agent import APPLY, DONE, READ, Session

    session = Session(tmp_path, monkeypatch)
    heard_at_the_prompt = []

    session.run(
        READ, APPLY, DONE,
        on_approval=lambda: heard_at_the_prompt.append(list(speaker.names())),
    )

    assert heard_at_the_prompt == [["play", "stop"]]


def test_the_trumpet_plays_for_an_answer_in_a_terminal(speaker, terminal):
    ui.celebrate()

    assert speaker.names() == ["play"]


def test_nothing_plays_when_there_is_no_terminal(speaker):
    with ui.thinking("Calling a model..."):
        pass
    ui.celebrate()

    assert speaker.events == []


def run(tmp_path, typed, openrouter, *lines, extra=()):
    typed(*lines)
    argv = ["--workspace", str(tmp_path), "--model", "vendor/m", *extra]
    return cli.main(argv, transport=openrouter())


def test_a_whole_file_answer_gets_the_trumpet(
    tmp_path, typed, openrouter, speaker, terminal
):
    run(tmp_path, typed, openrouter, "write it")

    assert speaker.names() == ["play", "play"]
    assert speaker.events[0][1] == sounds.drums()
    assert speaker.events[1][1] == sounds.fanfare()


def test_a_failed_call_gets_the_drums_but_no_trumpet(
    tmp_path, typed, speaker, terminal, monkeypatch
):
    import httpx

    typed("write it")
    failing = httpx.MockTransport(lambda request: httpx.Response(500, json={}))

    cli.main(["--workspace", str(tmp_path), "--model", "vendor/m"], transport=failing)

    assert speaker.names() == ["play", "stop"]


def test_mute_flag_and_sound_command(tmp_path, typed, openrouter, speaker, terminal, capsys):
    run(tmp_path, typed, openrouter, "write it", extra=["--mute"])
    assert "play" not in speaker.names()

    sounds.set_enabled(True)
    run(tmp_path, typed, openrouter, "/sound", "/sound")
    out = capsys.readouterr().out
    assert out.index("Sound is off") < out.index("Sound is on")


class FakeWinsound:
    """Behaves like Windows' winsound, including its refusal to play a sound
    from memory asynchronously, which is what silenced the first version."""

    SND_FILENAME = 0x20000
    SND_MEMORY = 0x4
    SND_ASYNC = 0x1
    SND_PURGE = 0x40

    def __init__(self):
        self.calls = []

    def PlaySound(self, sound, flags):
        if flags & self.SND_MEMORY and flags & self.SND_ASYNC:
            raise RuntimeError("Cannot play asynchronously from memory")
        self.calls.append((sound, flags))


def test_on_windows_a_sound_is_played_from_a_saved_file_not_from_memory(tmp_path):
    fake = FakeWinsound()
    windows = sounds.SystemSpeaker(winsound=fake, folder=tmp_path)

    windows.play(sounds.fanfare())

    played = [call for call in fake.calls if call[0] is not None]
    assert len(played) == 1
    path, flags = played[0]
    assert flags == fake.SND_FILENAME | fake.SND_ASYNC
    assert Path(path).read_bytes() == sounds.fanfare()


def test_stopping_on_windows_purges_the_playing_sound(tmp_path):
    fake = FakeWinsound()
    windows = sounds.SystemSpeaker(winsound=fake, folder=tmp_path)

    windows.stop()

    assert fake.calls == [(None, fake.SND_PURGE)]


def test_a_sound_that_cannot_play_leaves_a_reason_for_the_sound_command(
    monkeypatch, tmp_path
):
    class Silent:
        def play(self, wav):
            raise OSError("no way to play sound was found on this computer")

        def stop(self):
            pass

    monkeypatch.setattr(sounds, "speaker", Silent())
    monkeypatch.setattr(sounds, "enabled", True)
    monkeypatch.setattr(sounds, "last_error", "")

    sounds.win()

    assert "no way to play sound" in sounds.last_error


def test_the_sound_command_reports_why_a_sound_did_not_play(
    tmp_path, typed, openrouter, monkeypatch, capsys
):
    monkeypatch.setattr(sounds, "last_error", "RuntimeError: broken")

    run(tmp_path, typed, openrouter, "/sound")

    assert "The last sound did not play: RuntimeError: broken" in capsys.readouterr().out


def make_wav(path, seconds, rate=8000):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(array.array("h", [1000] * int(seconds * rate)).tobytes())


@pytest.fixture
def own_sounds(monkeypatch, tmp_path):
    folder = tmp_path / "own"
    folder.mkdir()
    monkeypatch.setattr(sounds, "CUSTOM_FOLDER", folder)
    return folder


def test_your_own_drumroll_and_fanfare_replace_the_built_in_sounds(
    speaker, own_sounds
):
    make_wav(own_sounds / "drumroll.wav", 3)
    make_wav(own_sounds / "fanfare.wav", 2)

    sounds.start_waiting()
    sounds.win()

    drum_seconds, _ = read(speaker.events[0][1])
    trumpet_seconds, _ = read(speaker.events[1][1])
    assert (drum_seconds, trumpet_seconds) == (3.0, 2.0)


def test_a_drumroll_longer_than_the_timeout_is_cut_to_five_seconds(
    speaker, own_sounds
):
    make_wav(own_sounds / "drumroll.wav", 9)

    sounds.start_waiting()

    seconds, _ = read(speaker.events[0][1])
    assert seconds == 5.0


@pytest.mark.parametrize("content", [b"not a wav file", b""])
def test_a_damaged_sound_file_falls_back_to_the_built_in_sound(
    speaker, own_sounds, content
):
    (own_sounds / "fanfare.wav").write_bytes(content)

    sounds.win()

    assert speaker.events == [("play", sounds.fanfare())]


def test_without_your_files_the_built_in_sounds_play(speaker, own_sounds):
    sounds.start_waiting()
    sounds.win()

    assert [wav for _, wav in speaker.events] == [sounds.drums(), sounds.fanfare()]


def make_wav_with_silence(path, silent, loud, rate=8000):
    quiet = [0] * int(silent * rate)
    sound = [9000] * int(loud * rate)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(array.array("h", quiet + sound).tobytes())


def test_a_clip_that_starts_with_silence_starts_at_its_first_sound(
    speaker, own_sounds
):
    make_wav_with_silence(own_sounds / "drumroll.wav", silent=2.0, loud=1.0)

    sounds.start_waiting()

    seconds, samples = read(speaker.events[0][1])
    assert seconds == pytest.approx(1.01, abs=0.02)  # the silence is gone
    assert max(abs(s) for s in samples[:200]) > 5000  # it starts loud


def test_the_cut_to_the_timer_counts_from_the_first_sound_not_the_silence(
    speaker, own_sounds
):
    make_wav_with_silence(own_sounds / "drumroll.wav", silent=4.0, loud=9.0)

    sounds.start_waiting()

    seconds, _ = read(speaker.events[0][1])
    assert seconds == 5.0  # five seconds of drums, not one second of drums


def test_a_clip_of_only_silence_falls_back_to_the_built_in_sound(
    speaker, own_sounds
):
    make_wav_with_silence(own_sounds / "drumroll.wav", silent=3.0, loud=0)

    sounds.start_waiting()

    assert speaker.events == [("play", sounds.drums())]


def failing_tests(monkeypatch):
    from erlich_code.runner import Report

    report = Report("failed", 30, exit_code=1, ran=1, failed=1, failures=[("t", "boom")])
    monkeypatch.setattr(cli, "run_tests", lambda workspace, timeout: report)


def test_the_trumpet_plays_when_the_model_answers_even_if_the_tests_fail(
    speaker, terminal, tmp_path, monkeypatch
):
    from test_agent import APPLY, DONE, READ, Session

    session = Session(tmp_path, monkeypatch)
    failing_tests(monkeypatch)

    session.run(READ, APPLY, DONE, extra=["--auto"])

    assert speaker.events[-1] == ("play", sounds.fanfare())


def test_there_is_no_trumpet_when_the_call_limit_ends_the_request(
    speaker, terminal, tmp_path, monkeypatch
):
    from test_agent import READ, Session

    session = Session(tmp_path, monkeypatch)

    session.run(READ, READ, READ, extra=["--max-calls", "2"])

    assert [wav for name, wav in speaker.events if name == "play"] == [sounds.drums()]
