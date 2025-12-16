import pandas as pd
import os

# === PAD NAAR DE MAP MET JE CSV-BESTANDEN ===
folder_path = r"C:\Users\LabUser\Documents\PyAFAR_CSVs"

# === VIDEO-FRAMERATE ===
fps = 30  # pas aan naar jouw framerate

# === THRESHOLD EN EMOTIE-DEFINITIES ===
threshold = 0.5
emotions = {
    "happiness": ["Occ_au_6", "Occ_au_12"],
    "sadness": ["Occ_au_1", "Occ_au_4", "Occ_au_15"]
}

results = []

for file in os.listdir(folder_path):
    if file.endswith(".csv"):
        file_path = os.path.join(folder_path, file)
        df = pd.read_csv(file_path)
        total_frames = len(df)

        # === HAPPINESS ===
        if all(au in df.columns for au in emotions["happiness"]):
            happy_frames = df[(df["Occ_au_6"] > threshold) & (df["Occ_au_12"] > threshold)]
            happiness_pct = (len(happy_frames) / total_frames) * 100

            if not happy_frames.empty:
                first_happy_frame = happy_frames.index[0]
                first_happy_sec = round(first_happy_frame / fps, 2)
            else:
                first_happy_frame = None
                first_happy_sec = None
        else:
            happiness_pct = 0
            first_happy_frame = None
            first_happy_sec = None

        # === SADNESS ===
        aus = [au for au in emotions["sadness"] if au in df.columns]
        if len(aus) >= 2:
            active_count = (df[aus] > threshold).sum(axis=1)
            sad_frames = df[active_count >= 2]
            sadness_pct = (len(sad_frames) / total_frames) * 100

            if not sad_frames.empty:
                first_sad_frame = sad_frames.index[0]
                first_sad_sec = round(first_sad_frame / fps, 2)
            else:
                first_sad_frame = None
                first_sad_sec = None
        else:
            sadness_pct = 0
            first_sad_frame = None
            first_sad_sec = None

        # === PYAFAR'S "VOORSPELLING" ===
        predicted_emotion = "happiness" if happiness_pct > sadness_pct else "sadness"

        # Alle bestanden zijn sadness in de ground truth
        true_emotion = "sadness"
        correct = predicted_emotion == true_emotion

        results.append({
            "bestand": file,
            "echte_emotie": true_emotion,
            "pyafar_voorspelling": predicted_emotion,
            "correct": correct,
            "percentage_happiness": round(happiness_pct, 2),
            "percentage_sadness": round(sadness_pct, 2),
            "eerste_detectie_happiness_frame": first_happy_frame,
            "eerste_detectie_sadness_frame": first_sad_frame,
            "eerste_detectie_happiness_sec": first_happy_sec,
            "eerste_detectie_sadness_sec": first_sad_sec
        })

# === RESULTATEN OPSLAAN ===
results_df = pd.DataFrame(results)
results_df.to_csv("pyafar_sadness_detection_results.csv", index=False)

# === SAMENVATTING ===
accuracy = (results_df["correct"].sum() / len(results_df)) * 100
print(f"\n✅ Analyse afgerond! Resultaten opgeslagen in 'pyafar_sadness_detection_results.csv'")
print(f"Totale nauwkeurigheid (hoe vaak PyAFAR sadness correct herkende): {accuracy:.2f}%\n")
print(results_df.head())