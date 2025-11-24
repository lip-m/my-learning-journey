import mysql.connector

conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="123456",
    database="testdb"
)

cursor = conn.cursor()

cursor.execute("DROP TABLE IF EXISTS students")

print("students 表已删除。")

cursor.close()
conn.close()
