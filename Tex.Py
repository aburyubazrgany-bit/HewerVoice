# Local non-commercial experiment using RevgeAI/vekol-tts-ckb-edge
from pathlib import Path
import json
import numpy as np
import onnxruntime as ort
from scipy.io.wavfile import write
import winsound

folder = Path.home() / "HewerVoice-model"
config = json.loads((folder / "model.onnx.json").read_text(encoding="utf-8"))
letters = config["phoneme_id_map"]
text = "سڵاو، من زانام."

sequence = [1, 0]
for letter in text:
    sequence.extend(letters[letter] + [0])
sequence.append(2)

values = np.array([sequence], dtype=np.int64)
model = ort.InferenceSession(str(folder / "model.onnx"), providers=["CPUExecutionProvider"])
audio = model.run(None, {
    "input": values,
    "input_lengths": np.array([len(sequence)], dtype=np.int64),
    "scales": np.array([0.667, 1.0, 0.35], dtype=np.float32),
    "sid": np.array([0], dtype=np.int64)
})[0].squeeze()

output = Path.home() / "Downloads" / "hewer-test.wav"
audio = audio / max(float(np.max(np.abs(audio))), 0.001)
write(output, config["audio"]["sample_rate"], (audio * 32767).astype(np.int16))
print(output)
winsound.PlaySound(str(output), winsound.SND_FILENAME)
