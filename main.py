import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("customer.csv")
print(df.head())

# Data cleaning (drop NA)
df.dropna(inplace=True)

# Select features for clustering
X = df[['age', 'income', 'spending_score']]

# Scale the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply KMeans clustering
kmeans = KMeans(n_clusters=4, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Visualize clusters
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x='income', y='spending_score', hue='Cluster', palette='Set2')
plt.title("Customer Segmentation")
plt.show()
