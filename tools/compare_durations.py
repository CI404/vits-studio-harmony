import sys, math, wave
import numpy as np, onnxruntime as ort
sys.path.insert(0, r"<PROJECT_ROOT>\vits-upgrade")
from vits.loader import ModelRegistry

IDS40 = [19,23,66,22,22,58,17,26,35,17,29,10,1,67,19,18,23,65,23,29,10,67,17,66,17,67,26,13,65,53,19,17,12,13,25,38,60,22,13,2]
IDS81 = []
for i in IDS40:
    IDS81 += [0, i]
IDS81.append(0)

M2W = r"<BUILD_DIR>\models\Tong.mel2wav.onnx"

def run_text2mel(path, ids, noise_w=0.8, seed=0):
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    names = [i.name for i in s.get_inputs()]
    x = np.zeros((1, 512), dtype=np.int64); x[0, :len(ids)] = ids
    feed = {"x": x, "x_lengths": np.array([len(ids)], dtype=np.int64),
            "sid": np.array([0], dtype=np.int64)}
    if "noise_scale_w" in names:
        feed["noise_scale_w"] = np.array(noise_w, dtype=np.float32)
    feed["length_scale"] = np.array(1.0, dtype=np.float32)
    np.random.seed(seed)
    out = s.run(None, feed)
    d = dict(zip([o.name for o in s.get_outputs()], out))
    return d

def synth_m2w(m_p, logs_p, mask, seed=0):
    s = ort.InferenceSession(M2W, providers=["CPUExecutionProvider"])
    T = 1024
    m = m_p[0]; lp = logs_p[0]; mk = mask[0,0]
    rng = np.random.RandomState(seed)
    eps = rng.randn(*m.shape).astype(np.float32)
    z = (m + np.exp(lp)*eps*0.667) * mk[None, :]
    zpad = np.zeros((1,192,T), dtype=np.float32)
    mk_frames = int(mk.sum())
    zpad[0,:,:mk_frames] = z[:,:mk_frames]
    mp = np.zeros((1,1,T), dtype=np.float32); mp[0,0,:min(T,mk.size)] = mk[:T]
    out = s.run(None, {"z_p": zpad, "y_mask": mp, "sid": np.array([0], dtype=np.int64)})
    audio = out[0][0,0][:mk_frames*256]
    return audio

def save_wav(path, a):
    a16 = np.clip(a, -1, 1)
    a16 = (a16*32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(22050)
        w.writeframes(a16.tobytes())

def report(tag, path, ids, noise_w, seeds=(1,2,3)):
    frames = []
    for sd in seeds:
        d = run_text2mel(path, ids, noise_w, sd)
        frames.append(int(d["y_lengths"][0]))
    d = run_text2mel(path, ids, noise_w, 0)
    L = int(d["y_lengths"][0])
    audio = synth_m2w(d["m_p"], d["logs_p"], d["y_mask"], seed=0)
    save_wav(rf"<BUILD_DIR>\out\evidence\ref_{tag}.wav", audio)
    # envelope tail
    win = int(0.05*22050)
    env = np.array([np.sqrt((audio[i:i+win]**2).mean()) for i in range(0, max(1,len(audio)-win), win)])
    last = np.where(env > env.max()*0.05)[0][-1]*0.05
    print(f"{tag:22s} ids={len(ids):3d} frames={frames} -> {L} ({L*256/22050:.3f}s)  "
          f"audio={len(audio)/22050:.3f}s peak={np.abs(audio).max():.3f} "
          f"lastEnergy={last:.2f}s")

report("orig40", r"<BUILD_DIR>\models\Tong.text2mel.onnx", IDS40, 0.8)
report("orig40_mu", r"<BUILD_DIR>\models\Tong.text2mel.onnx", IDS40, 0.0)
report("orig81", r"<BUILD_DIR>\models\Tong.text2mel.onnx", IDS81, 0.8)
report("head40", r"<BUILD_DIR>\models\Tong.text2mel.head.onnx", IDS40, 0.0)
report("lut40", r"<BUILD_DIR>\models\Tong.text2mel.lutin.onnx", IDS40, 0.0)
