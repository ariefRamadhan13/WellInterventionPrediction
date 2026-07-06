import sqlite3
import pandas as pd

# path ke file database
db_path = "F:/Kuliah/Tugas Akhir/Tugas Akhir/Data/5. Data Sensor ESP.db"

# connect ke database
conn = sqlite3.connect(db_path)

# query ambil nama sumur unik
query = """
SELECT DISTINCT WellName
FROM SensorRecord
ORDER BY WellName;
"""

# eksekusi query
df_wells = pd.read_sql_query(query, conn)

# tutup koneksi
conn.close()

# lihat hasil
print(df_wells)
print(f"Total wells: {len(df_wells)}")

df_wells.to_csv("list_wellname.csv", index=False)