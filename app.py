from flask import Flask, render_template
import numpy as np
import wfdb
from scipy.signal import find_peaks

# 🔥 Deep Learning imports
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

app = Flask(__name__)

# 🔥 Train model ONCE (outside function)
X = np.array([
    [60, 0.05],
    [70, 0.08],
    [80, 0.1],
    [110, 0.3],
    [120, 0.4]
])

y = np.array([0, 0, 0, 1, 1])  # 0 = Normal, 1 = Abnormal

model = Sequential([
    Dense(8, input_dim=2, activation='relu'),
    Dense(4, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer=Adam(), loss='binary_crossentropy')
model.fit(X, y, epochs=100, verbose=0)


@app.route("/")
def index():

    # ✅ Load REAL ECG from PhysioNet (MIT-BIH)
    record = wfdb.rdrecord('100', sampfrom=0, sampto=3000, pn_dir='mitdb')
    ecg = record.p_signal[:, 0]

    fs = 360

    # ✅ Peak detection
    peaks, _ = find_peaks(ecg, distance=fs*0.6)

    # ✅ Beat-by-beat BPM
    rr_intervals = np.diff(peaks) / fs
    bpm_values = 60 / rr_intervals if len(rr_intervals) > 0 else []

    bpm_series = np.zeros(len(ecg))
    for i in range(len(peaks)-1):
        bpm_series[peaks[i]:peaks[i+1]] = bpm_values[i]

    bpm = int(bpm_values[-1]) if len(bpm_values) > 0 else 0

    # ✅ Feature extraction for AI
    variability = np.std(rr_intervals) if len(rr_intervals) > 0 else 0

    # 🔥 Deep Learning Prediction
    pred = model.predict(np.array([[bpm, variability]]), verbose=0)[0][0]
    prediction = "Abnormal" if pred > 0.5 else "Normal"

    t = np.arange(len(ecg)) / fs

    return render_template("index.html",
                           t=t.tolist(),
                           signal=ecg.tolist(),
                           peaks=peaks.tolist(),
                           bpm=bpm,
                           bpm_series=bpm_series.tolist(),
                           prediction=prediction)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)