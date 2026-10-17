"""List microphone devices that can open a 16 kHz mono input stream."""

import pyaudio

audio = pyaudio.PyAudio()
try:
    for index in range(audio.get_device_count()):
        device = audio.get_device_info_by_index(index)
        if device["maxInputChannels"] < 1:
            continue
        results = []
        for sample_rate in (16000, 48000, 44100):
            try:
                stream = audio.open(
                    format=pyaudio.paInt16, channels=1, rate=sample_rate,
                    input=True, input_device_index=index, frames_per_buffer=512,
                )
                stream.close()
                results.append(f"{sample_rate}: OK")
            except Exception as exc:
                results.append(f"{sample_rate}: {exc}")
        print(f"{index}: {device['name']}: {' | '.join(results)}")
finally:
    audio.terminate()
