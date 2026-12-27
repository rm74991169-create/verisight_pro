import hashlib, os, subprocess, threading, uuid
from pathlib import Path
import cv2, librosa, matplotlib, numpy as np, torch, imageio_ffmpeg
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from PIL import Image, ImageChops, ImageEnhance, ImageOps
from transformers import pipeline

OUT = Path("static/outputs"); OUT.mkdir(parents=True, exist_ok=True)
IMAGE_MODELS = {"prithivMLmods/deepfake-detector-model-v1": .5,
                "dima806/deepfake_vs_real_image_detection": .5}
AUDIO_MODELS = ["ayush2635/Dhwani-Multilingual-Deepfake-Audio-Detection-Model",
                "HyperMoon/wav2vec2-base-960h-finetuned-deepfake"]
FAKE = ("fake", "spoof", "synth", "generated")
MODELS, LOCK = {"image": {}, "audio": None}, threading.Lock()
CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

class Unavailable(Exception): pass

def _load(task, name):
    gpu = torch.cuda.is_available()
    try:
        p = pipeline(task, model=name, device=0 if gpu else -1,
                     torch_dtype=torch.float16 if gpu else torch.float32)
        labels = [str(x).lower() for x in p.model.config.id2label.values()]
        if not any(k in l for l in labels for k in FAKE):
            raise ValueError(f"unrecognised labels {labels}")
        return p
    except Exception as e:
        print(f"Model unavailable: {name}: {e}")

def load_models():
    if not torch.cuda.is_available():
        torch.set_num_threads(os.cpu_count() or 1)
    for n in IMAGE_MODELS:
        if p := _load("image-classification", n):
            MODELS["image"][n] = p
    for n in AUDIO_MODELS:
        if p := _load("audio-classification", n):
            MODELS["audio"] = (n, p); break

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20): h.update(block)
    return h.hexdigest()

def _fake(preds):
    return sum(p["score"] for p in preds if any(k in p["label"].lower() for k in FAKE))

def verdict(s):
    return "Deepfake" if s >= .65 else "Suspicious" if s >= .4 else "Real"

def _face(img):
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    faces = CASCADE.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    if len(faces) == 0: return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    mx, my = int(w * .2), int(h * .2)
    return img.crop((max(0, x-mx), max(0, y-my), min(img.width, x+w+mx), min(img.height, y+h+my)))

def score_images(images):
    if not MODELS["image"]: raise Unavailable("No image model loaded. Check the server log.")
    with LOCK, torch.inference_mode():
        faces = [_face(i) for i in images]
        inputs = images + [f for f in faces if f]
        out = {n: [_fake(p) for p in m(inputs, batch_size=8, top_k=None)]
               for n, m in MODELS["image"].items()}
    total = sum(IMAGE_MODELS[n] for n in out)
    results, j = [], len(images)
    for i, face in enumerate(faces):
        per = {}
        for n, s in out.items():
            per[n] = (s[i] + s[j]) / 2 if face else s[i]
        j += bool(face)
        results.append({"score": sum(per[n]*IMAGE_MODELS[n] for n in per)/total,
                        "models": per, "face_found": bool(face)})
    return results

def _save(img):
    name = f"{uuid.uuid4().hex}.png"; img.save(OUT / name); return f"/static/outputs/{name}"

def gradcam(img):
    try:
        p = next(iter(MODELS["image"].values())); m = p.model
        x = p.image_processor(images=img, return_tensors="pt")["pixel_values"].to(m.device, m.dtype)
        idx = [i for i, l in m.config.id2label.items() if any(k in l.lower() for k in FAKE)]
        with LOCK, torch.enable_grad():
            out = m(pixel_values=x.requires_grad_(), output_hidden_states=True)
            h = out.hidden_states[-2]
            g = torch.autograd.grad(out.logits[0, idx].sum(), h)[0]
        cam = (g * h).sum(-1)[0].float().relu().detach().cpu().numpy()
        side = int(len(cam) ** .5)
        cam = cam[-side * side:].reshape(side, side)
        cam = cv2.resize(cam / (cam.max() or 1), img.size)
        heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[..., ::-1].copy()
        return _save(Image.blend(img, Image.fromarray(heat), .45))
    except Exception as e:
        print(f"Grad-CAM skipped: {e}")

def visuals(img):
    import io
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=90); buf.seek(0)
    diff = ImageChops.difference(img, Image.open(buf).convert("RGB"))
    peak = max(x[1] for x in diff.getextrema()) or 1
    spec = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(np.array(img.convert("L"))))))
    spec = (255 * spec / (spec.max() or 1)).astype(np.uint8)
    cam = gradcam(img)
    return {**({"gradcam": cam} if cam else {}), "original": _save(img), "ela": _save(ImageEnhance.Brightness(diff).enhance(255/peak)),
            "fft": _save(Image.fromarray(spec))}

def _open(img):
    img = ImageOps.exif_transpose(img).convert("RGB"); img.thumbnail((1600, 1600)); return img

def image_scan(path):
    with Image.open(path) as raw:
        meta = {str(k): str(v)[:200] for k, v in raw.getexif().items()}
        from PIL.ExifTags import TAGS
        meta = {TAGS.get(int(k), k): v for k, v in meta.items()}
        img = _open(raw)
    return {**score_images([img])[0], "metadata": meta, "maps": visuals(img)}

def audio_scan(path):
    if not MODELS["audio"]: raise Unavailable("No audio model loaded. Check the server log.")
    name, model = MODELS["audio"]
    sr = model.feature_extractor.sampling_rate
    wav = Path(f"{path}.pcm.wav")
    try:
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(path), "-vn", "-ac", "1",
                        "-t", "300", str(wav)], check=True, capture_output=True, timeout=120)
        y, _ = librosa.load(wav, sr=sr, mono=True)
    finally:
        wav.unlink(missing_ok=True)
    if len(y) < sr // 2 or np.max(np.abs(y)) < 1e-4:
        raise ValueError("Audio is too short or silent.")
    size, hop = 3*sr, int(1.5*sr)
    starts = list(range(0, max(1, len(y)-size+1), hop))
    if len(y) > size and starts[-1] + size < len(y): starts.append(len(y)-size)
    with LOCK, torch.inference_mode():
        preds = model([y[s:s+size] for s in starts], batch_size=8, top_k=None)
    timeline = [{"t": round(s/sr, 1), "score": _fake(p)} for s, p in zip(starts, preds)]
    scores = sorted((x["score"] for x in timeline), reverse=True)
    score = float(np.mean(scores[:max(1, len(scores)//4)]))
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128), ref=np.max)
    file = f"{uuid.uuid4().hex}.png"
    plt.imsave(OUT/file, mel, cmap="magma", origin="lower")
    return {"score": score, "models": {name: score}, "timeline": timeline,
            "maps": {"spectrogram": f"/static/outputs/{file}"}}

def video_scan(path):
    cap = cv2.VideoCapture(str(path))
    fps, n = cap.get(cv2.CAP_PROP_FPS) or 25, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0: cap.release(); raise ValueError("Video is unreadable or corrupted.")
    count = min(20, max(1, int(n/fps)))
    frames, times = [], []
    for i in np.linspace(0, n-1, count).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, f = cap.read()
        if ok:
            frames.append(_open(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))))
            times.append(round(float(i/fps), 1))
    cap.release()
    if not frames: raise ValueError("No frames could be decoded.")
    res = score_images(frames)
    s = [r["score"] for r in res]; peak = int(np.argmax(s))
    visual = float(np.mean(sorted(s, reverse=True)[:max(1, len(s)//4)]))
    out = {"score": visual, "visual_score": visual, "models": res[peak]["models"],
           "face_found": any(r["face_found"] for r in res), "peak_time": times[peak],
           "timeline": [{"t": t, "score": v} for t, v in zip(times, s)],
           "maps": visuals(frames[peak])}
    try:
        a = audio_scan(path)
        out.update(audio_score=a["score"], score=max(visual, a["score"]))
        out["maps"].update(a["maps"])
    except Exception as e:
        out["audio_note"] = f"Audio not analysed (missing track or error: {type(e).__name__})."
    return out
