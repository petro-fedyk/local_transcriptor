import wave
from types import SimpleNamespace

import numpy as np

from voice_to_speech import engine
from voice_to_speech.engine import ModelHandle, transcribe_file


def write_long_wav(path, seconds):
    samples = np.empty(16000, dtype='<i2')
    with wave.open(str(path), 'wb') as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        for second in range(seconds):
            # The value identifies the source second, allowing the resume test
            # to prove that the decoder sought instead of reading from frame 0.
            samples.fill(second % 30000)
            audio.writeframesraw(samples.tobytes())


class FakeModel:
    def __init__(self):
        self.lengths = []
        self.first_samples = []
        self.calls = 0

    def transcribe(self, samples, **options):
        self.lengths.append(len(samples))
        self.first_samples.append(float(samples[0]))
        call = self.calls
        self.calls += 1

        def segments():
            if call == 0:
                # This prediction lies in the look-ahead overlap. The next
                # window predicts the same absolute phrase from its start.
                yield SimpleNamespace(start=600.1, end=600.8, text='крайова фраза')
            if call == 1:
                yield SimpleNamespace(start=.1, end=.8, text='крайова фраза')
            yield SimpleNamespace(start=10, end=11, text=f'фраза {call}')

        return segments(), SimpleNamespace(language='uk', duration=0)


def test_long_wav_is_transcribed_in_bounded_windows_with_absolute_offsets(tmp_path):
    path = tmp_path / 'long.wav'
    write_long_wav(path, 25 * 60)
    model = FakeModel()
    handle = ModelHandle(model, 'fake', 'cpu')

    result = list(transcribe_file(handle, path, language='uk', glossary='імена'))
    segments = [segment for segment, _ in result]

    assert len(model.lengths) == 3
    assert max(model.lengths) <= (engine.FILE_WINDOW_S + engine.FILE_WINDOW_OVERLAP_S) * 16000
    assert [s.start for s in segments] == sorted(s.start for s in segments)
    assert [s.start for s in segments] == [10, 600.1, 610, 1210]
    assert [s.end for s in segments] == sorted(s.end for s in segments)
    assert [s.text for s in segments].count('крайова фраза') == 1


def test_resume_starts_wav_read_at_requested_position(tmp_path):
    path = tmp_path / 'long.wav'
    write_long_wav(path, 25 * 60)
    model = FakeModel()
    handle = ModelHandle(model, 'fake', 'cpu')

    result = list(transcribe_file(handle, path, language='uk', clip_timestamps=[900]))

    assert model.calls == 1
    assert len(model.lengths[0:1]) == 1
    assert model.first_samples[0] == 900 / 32768
    assert max(model.lengths) <= (engine.FILE_WINDOW_S + engine.FILE_WINDOW_OVERLAP_S) * 16000
    assert result[0][0].start == 910

