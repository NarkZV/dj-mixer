from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import librosa
import numpy as np
import soundfile as sf
import os
import shutil

app = FastAPI()

# Permet à ton futur site React de communiquer avec ce serveur sans blocage de sécurité
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def trim_leading_silence(y, sr):
    """Coupe le blanc initial du MP3 avant le premier beat."""
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    peaks = librosa.util.peak_pick(onset_env, pre_max=3, post_max=3, pre_avg=3, post_avg=5, delta=0.5, wait=10)
    if len(peaks) > 0:
        return y[int(librosa.frames_to_time(peaks[0], sr=sr) * sr):]
    return y

@app.post("/mix")
async def mix_tracks(track_a: UploadFile = File(...), track_b: UploadFile = File(...)):
    path_a = f"temp_{track_a.filename}"
    path_b = f"temp_{track_b.filename}"
    out_path = "transition_master.wav"

    try:
        # 1. Sauvegarde temporaire des fichiers reçus du site web
        with open(path_a, "wb") as f:
            shutil.copyfileobj(track_a.file, f)
        with open(path_b, "wb") as f:
            shutil.copyfileobj(track_b.file, f)

        # Fréquence optimisée pour la RAM gratuite de Render (512MB limit)
        sr = 22050 
        
        # 2. Chargement et analyse du Morceau A (Sortant)
        y_a, _ = librosa.load(path_a, sr=sr, mono=True)
        tempo_a, beat_frames_a = librosa.beat.beat_track(y=y_a, sr=sr)
        beat_times_a = librosa.frames_to_time(beat_frames_a, sr=sr)
        bpm_a = tempo_a[0] if hasattr(tempo_a, '__len__') else tempo_a

        # 3. Chargement et analyse du Morceau B (Entrant)
        y_b_raw, _ = librosa.load(path_b, sr=sr, mono=True)
        tempo_b, _ = librosa.beat.beat_track(y=y_b_raw, sr=sr)
        bpm_b = tempo_b[0] if hasattr(tempo_b, '__len__') else tempo_b

        # 4. Alignement automatique de la transition à 80% du morceau A (sur un début de mesure)
        target_beat = int(len(beat_times_a) * 0.8)
        target_beat = (target_beat // 4) * 4 # Calage sur le temps 1 de la mesure
        if target_beat >= len(beat_times_a):
            target_beat = max(0, (len(beat_times_a) // 4 - 4) * 4)

        start_sec = beat_times_a[target_beat]
        start_sample_b = int(start_sec * sr)

        # 5. Synchronisation harmonique du tempo de B sur A (Time-stretching)
        stretch_rate = bpm_a / bpm_b
        y_b_trimmed = trim_leading_silence(y_b_raw, sr)
        
        if abs(stretch_rate - 1.0) > 0.001:
            y_b_scaled = librosa.effects.time_stretch(y_b_trimmed, rate=stretch_rate)
        else:
            y_b_scaled = y_b_trimmed

        # 6. Mixage avec fondu croisé logarithmique (Equal-power sur 8 mesures)
        sec_per_bar = (60.0 / bpm_a) * 4
        trans_samples = int(sec_per_bar * 8 * sr)

        total_samples = max(len(y_a), start_sample_b + len(y_b_scaled))
        output = np.zeros(total_samples)

        # Injection initiale de A
        output[:len(y_a)] = y_a

        # Application du mixage fluide
        for i in range(len(y_b_scaled)):
            t_pos = start_sample_b + i
            if t_pos >= total_samples: break
            
            if i < trans_samples:
                progress = i / trans_samples
                vol_b = np.sin(progress * np.pi / 2)
                vol_a = np.cos(progress * np.pi / 2)
                output[t_pos] = (output[t_pos] * vol_a) + (y_b_scaled[i] * vol_b)
            else:
                output[t_pos] = y_b_scaled[i] # Morceau B seul à 100%

        # Normalisation audio anti-saturation
        max_val = np.max(np.abs(output))
        if max_val > 0:
            output = output / max_val

        # 7. Exportation du résultat
        sf.write(out_path, output, sr)
        return FileResponse(out_path, media_type="audio/wav", filename="transition.wav")

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Nettoyage des fichiers temporaires pour laisser le serveur propre
        for p in [path_a, path_b]:
            if os.path.exists(p):
                os.remove(p)
