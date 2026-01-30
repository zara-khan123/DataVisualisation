import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

data = {
	"PM2_5" : [30, 45, 60, 80, 100, 120, 150, 180, 200, 220],
	"Temperature" : [22, 24, 26, 28, 30, 32, 34, 35, 36, 38],
	"Humidity" : [40, 45, 50, 55, 60, 65, 70, 75, 80, 85],
	"Health_risk" : [
	 "Low", "Low", "Moderate", "Moderate", "Moderate", 
	 "High", "High", "High", "High", "High"]
}
df = pd.DataFrame(data)

risk_map = {"Low": 0, "Moderate": 1, "High": 2}
df["Risk_Label"] = df["Health_risk"].map(risk_map)


X = df [["PM2_5", "Temperature", "Humidity"]]
y = df["Risk_Label"]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=2)


model = DecisionTreeClassifier()
model.fit(X_train, y_train)

plt.figure()
plt.scatter(df["PM2_5"], df["Risk_Label"])
plt.xlabel("PM2.5 Level")
plt.ylabel("Health Risk Level")
plt.title("Air Pollution vs Health Risk")
plt.show()

plt.figure()
plt.scatter(df["Temperature"], df["Risk_Label"])
plt.xlabel("Temperature (°C)")
plt.ylabel("Health Risk Level")
plt.title("Temperature vs Health Risk")
plt.show()

new_environment = [[140, 33, 68]]
prediction = model.predict(new_environment)

reverse_map = {v: k for k, v in risk_map.items()}
print("Predicted Health Risk Level:", reverse_map[prediction[0]])




