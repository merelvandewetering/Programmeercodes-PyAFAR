import pandas as pd
import os

folder_path = r"C:\Users\LabUser\Documents\PyAFAR_CSVs"
fps = 30

# Extra lage drempel en 1-AU-regel
threshold = 0.02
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

        aus = [au for au in emotions["sadness"] if au in df.columns]
        if aus:
            # Aantal frames waarin ten minste één AU boven threshold komt
            active_count = (df[aus] > threshold).sum(axis=1)
            sad_frames = df[active_count >= 1]
            sadness_pct = (len(sad_frames) / total_frames) * 100

            print(f"=== {file} ===")
            for au in aus:
                boven = (df[au] > threshold).sum()
                print(f"  {au}: {boven} frames boven {threshold}")
            print(f"  → {len(sad_frames)} van {total_frames} frames voldoen\n")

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

        results.append({
            "bestand": file,
            "percentage_sadness": round(sadness_pct, 2),
            "eerste_detectie_sadness_frame": first_sad_frame,
            "eerste_detectie_sadness_sec": first_sad_sec
        })

results_df = pd.DataFrame(results)
results_df.to_csv("pyafar_sadness_detection_debug.csv", index=False)
print("\n✅ Klaar! Resultaten in pyafar_sadness_detection_debug.csv")