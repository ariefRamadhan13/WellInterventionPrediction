import pandas as pd
from tqdm import tqdm

# ===============================
# 1. LOAD DATA
# ===============================

df_prod = pd.read_excel(
    "F:/Kuliah/Tugas Akhir/Tugas Akhir/Code/1. Ambil Data/production_data.xlsx"
)

df_prod["Test Date"] = pd.to_datetime(
    df_prod["Test Date"],
    format="%m/%d/%Y",
    errors="coerce"
)

df_prod = df_prod.dropna(subset=["Test Date"])


df_target = pd.read_excel(
    "F:/Kuliah/Tugas Akhir/Tugas Akhir/Code/1. Ambil Data/target_well_date.xlsx"
)

df_target["Target Date"] = pd.to_datetime(
    df_target["Target Date"],
    errors="coerce"
)

df_target = df_target.dropna(subset=["Target Date"])


# ===============================
# 2. KOLOM NUMERIK
# ===============================

numeric_cols = [
    "BS&W","BFPD","BOPD","BWPD","MCFD","GOR","Choke Size",
    "Casing Press","Tubing Press Low","Tubing Press High",
    "Sep Temp","Sep Press","PBHP","PBHT","FLT",
    "ESP Min","ESP Max","Virtual Rate","SBHP",
    "Estimated PI","Pump Efficiency","Motor Efficiency"
]


# ===============================
# 3. FUNGSI WINDOW BEFORE & AFTER
# ===============================

def window_average(df, well_name, target_date, n=5):
    df_well = (
        df[df["Completion Name"] == well_name]
        .sort_values("Test Date")
    )

    before = df_well[df_well["Test Date"] < target_date].tail(n)
    after  = df_well[df_well["Test Date"] > target_date].head(n)

    avg_before = before[numeric_cols].mean()
    avg_after  = after[numeric_cols].mean()

    result = {
        "Well": well_name,
        "Target Date": target_date,
        "Data Before": len(before),
        "Data After": len(after),
    }

    for col in numeric_cols:
        result[f"{col}_before"] = avg_before[col]
        result[f"{col}_after"]  = avg_after[col]
        result[f"{col}_delta"]  = avg_after[col] - avg_before[col]

    return result


# ===============================
# 4. LOOP DENGAN PROGRESS BAR (PASTI KELIHATAN)
# ===============================

results = []

for _, row in tqdm(
    df_target.iterrows(),
    total=len(df_target),
    desc="Processing Wells",
    ncols=100
):
    well = row["Completion Name"]
    tgl  = row["Target Date"]

    out = window_average(df_prod, well, tgl)
    results.append(out)


# ===============================
# 5. SIMPAN OUTPUT
# ===============================

df_result = pd.DataFrame(results)

df_result.to_excel(
    "F:/Kuliah/Tugas Akhir/Tugas Akhir/Code/1. Ambil Data/average_production_before_after.xlsx",
    index=False
)

print("✅ Selesai. File: average_production_before_after.xlsx")
