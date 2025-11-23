import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

#dataset link- https://www.kaggle.com/datasets/saquib7hussain/k-mean-cluster-dataset/data
df=pd.read_csv('/content/cluster_data.csv')

X = df[['Feature 1', 'Feature 2']].values
kmeans = KMeans(n_clusters = 10 , random_state=42)
df['cluster'] = kmeans.fit_predict(X)

plt.scatter(df['Feature 1'], df['Feature 2'], c=df['cluster'], cmap='viridis')
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
            color='red', marker='X', s=200, label='Centroids')
plt.title("KMeans Clustering")
plt.legend()
plt.show()

wcss = []
for i in range(1,11):
    km = KMeans(n_clusters = i)
    km.fit_predict(X)
    wcss.append(km.inertia_)



plt.plot(range(1,11),wcss, marker = 'o')
plt.title('Elbow Method')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia (Within-cluster sum of squares)')
plt.grid(True)
plt.show()

kmeans = KMeans(n_clusters=4, random_state=42)
df['cluster'] = kmeans.fit_predict(X)



plt.scatter(df['Feature 1'], df['Feature 2'], c=df['cluster'], cmap='viridis')
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
            color='red', marker='X', s=200, label='Centroids')
plt.title("KMeans Clustering")
plt.legend()
plt.show()



