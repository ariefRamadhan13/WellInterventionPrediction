import pandas as pd
import matplotlib.pyplot as plt

# =========================
# LOAD DATA
# =========================
file_path = r"F:\Data Arief\Kuliah\Tugas Akhir\Tugas Akhir\Data\19. Data Master - Best 5 (Final Final).xlsx"
df = pd.read_excel(file_path)

# =========================
# PARAMETER
# =========================
selected_columns = [
    'BOPD_before',
    'BFPD_before',
    'water_cut',
    'GOR_before',
    'Estimated PI_before',
    'SBHP_before',
    'PBHP_before',
    'ESP Max_before',
    'Pump Efficiency_before',
    'Tubing Press Low_before'
]
# =========================
# PLOT
# =========================
for col in selected_columns:
    data = df[col].dropna()
    
    mean_val = data.mean()
    median_val = data.median()
    
    plt.figure()
    
    # histogram: isi putih dengan garis tepi hitam
    plt.hist(data, bins=20, facecolor='white', edgecolor='black', linewidth=0.7)
    
    # garis mean (putus-putus, merah)
    plt.axvline(mean_val, color='red', linestyle='--')
    
    # garis median (merah)
    plt.axvline(median_val, color='red')
    
    # title & label
    plt.title(f"Distribution of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")
    
    # legend
    plt.legend([
        f"Mean = {mean_val:.2f}",
        f"Median = {median_val:.2f}"
    ])
    
    plt.show()