import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest


np.random.seed(42)
normal_data = np.random.normal(loc=25, scale=2, size=50)


anomalies = np.array([50, 3, 45, 2, 48])

data = np.concatenate([normal_data, anomalies])


df = pd.DataFrame(data, columns=["temperature"])


model = IsolationForest(contamination=0.1, random_state=42)
df["anomaly"] = model.fit_predict(df[["temperature"]])


df["anomaly"] = df["anomaly"].map({1: 0, -1: 1})


print("=== ANOMALII DETECTATE ===")
print(df[df["anomaly"] == 1])


plt.figure(figsize=(10, 5))
plt.plot(df["temperature"], label="Temperatură")

plt.scatter(df.index[df["anomaly"] == 1],
            df["temperature"][df["anomaly"] == 1],
            color='red', label="Anomalii")

plt.title("Detectare Anomalii în Date IoT")
plt.xlabel("Index")
plt.ylabel("Temperatură")
plt.legend()
plt.show()