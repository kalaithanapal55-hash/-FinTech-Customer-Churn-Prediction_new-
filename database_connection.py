
import psycopg2
import pandas as pd

connection = psycopg2.connect(
    host="localhost",
    database="fintech_churn_db",
    user="postgres",
    password="YOUR_PASSWORD",
    port="5432"
)

query = """
SELECT
    churn_90d,
    COUNT(*) AS total_customers,
    ROUND(
        COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (),
        2
    ) AS percentage
FROM customers
GROUP BY churn_90d
ORDER BY churn_90d
"""

df = pd.read_sql(query, connection)

print(df)

connection.close()
