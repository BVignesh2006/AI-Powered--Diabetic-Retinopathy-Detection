import sqlite3
import os

db_path = os.path.join(os.path.dirname(__file__), 'dr_database.db')
print(f"Connecting to {db_path}")

conn = sqlite3.connect(db_path)
cursor = conn.cursor()

try:
    cursor.execute("ALTER TABLE patient_records ADD COLUMN patient_email VARCHAR(120)")
    print("Column patient_email added successfully!")
    conn.commit()
except sqlite3.OperationalError as e:
    if "duplicate column name" in str(e).lower():
        print("Column patient_email already exists.")
    else:
        print(f"OperationalError: {e}")
except Exception as e:
    print(f"Error: {e}")
finally:
    conn.close()
