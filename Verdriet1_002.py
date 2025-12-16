import pandas as pd
import os

# === PAD NAAR DE MAP MET JE CSV-BESTANDEN ===
folder_path = r"C:\verwerkte filmpjes sad"

# === VIDEO-FRAMERATE ===
fps = 30

# === INSTELLINGEN ===
threshold = 0.02   # AU-drempel (kan aangepast worden)

# AUs die volgens literatuur horen bij emoties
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

        # ========== HAPPINESS DETECTIE ==========
        happy_detected = False
        happiness_pct = 0.0
        first_happy_frame = None
        first_happy_sec = None

        if all(au in df.columns for au in emotions["happiness"]):
            happy_frames = df[(df["Occ_au_6"] > threshold) & (df["Occ_au_12"] > threshold)]
            happiness_pct = (len(happy_frames) / total_frames) * 100

            if not happy_frames.empty:
                happy_detected = True
                first_happy_frame = happy_frames.index[0]
                first_happy_sec = round(first_happy_frame / fps, 2)

        # ========== SADNESS DETECTIE ==========
        sad_detected = False
        sadness_pct = 0.0
        first_sad_frame = None
        first_sad_sec = None

        available_aus = [au for au in emotions["sadness"] if au in df.columns]

        if len(available_aus) >= 1:
            active_count = (df[available_aus] > threshold).sum(axis=1)
            sad_frames = df[active_count >= 1] # minstens 1 AU actief
            sadness_pct = (len(sad_frames) / total_frames) * 100

            if not sad_frames.empty:
                sad_detected = True
                first_sad_frame = sad_frames.index[0]
                first_sad_sec = round(first_sad_frame / fps, 2)

        # ========== EERLIJKE EMOTIEVOORSPELLING ==========
        # PyAFAR voorspelt alleen een emotie als er ook werkelijk AU’s boven threshold zijn.

        if happy_detected and not sad_detected:
            predicted_emotion = "happiness"
        elif sad_detected and not happy_detected:
            predicted_emotion = "sadness"

        # beide gedetecteerd → kies hoogste percentage
        elif happy_detected and sad_detected:
            predicted_emotion = "happiness" if happiness_pct > sadness_pct else "sadness"

        else:
            predicted_emotion = "geen_detectie"

        # ====== GROUND TRUTH VAN MENSELIJKE BEOORDELING ======
        # Jij vult in bij het analyseren:
        # Als dit sadness-set is:
        true_emotion = "sadness"

        correct = predicted_emotion == true_emotion

        # ========== OPSLAAN ==========
        results.append({
            "bestand": file,
            "echte_emotie": true_emotion,
            "pyafar_voorspelling": predicted_emotion,
            "correct": correct,
            "percentage_happiness": round(happiness_pct, 3),
            "percentage_sadness": round(sadness_pct, 3),
            "eerste_detectie_happiness_frame": first_happy_frame,
            "eerste_detectie_sadness_frame": first_sad_frame,
            "eerste_detectie_happiness_sec": first_happy_sec,
            "eerste_detectie_sadness_sec": first_sad_sec
        })

# ========== RESULTATEN OPSLAAN ==========
results_df = pd.DataFrame(results)
results_df.to_csv("pyafar_detection_sad_FINAL_0.02.csv", index=False)

# ========== SAMENVATTING ==========
meaningful_predictions = results_df[results_df["pyafar_voorspelling"] != "geen_detectie"]
accuracy = (results_df["correct"].sum() / len(results_df)) * 100

print("\n🎉 Analyse afgerond!")
print("Resultaten opgeslagen in 'pyafar_detection_sad_FINAL_0.02.csv'")
print(f"Totale accuracy (inclusief 'geen_detectie'): {accuracy:.2f}%")
print("\nAantal keer dat PyAFAR überhaupt iets detecteerde:",
      len(meaningful_predictions))
print("\nVoorbeeldresultaten:")
print(results_df.head())