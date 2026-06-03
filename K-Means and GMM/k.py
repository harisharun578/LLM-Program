import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
# You can replace this with CSV if needed
data = {
    'Feature1': [10, 15, 14, 30, 35, 32],
    'Feature2': [20, 24, 22, 40, 45, 38]
}

df = pd.DataFrame(data)
X = df[['Feature1', 'Feature2']]

k = int(input("Enter number of clusters (K): "))

kmeans = KMeans(n_clusters=k, random_state=0)
kmeans.fit(X)

df['KMeans_Cluster'] = kmeans.labels_

plt.figure()
plt.scatter(X['Feature1'], X['Feature2'])
plt.scatter(kmeans.cluster_centers_[:,0], kmeans.cluster_centers_[:,1], marker='X')
plt.title("K-Means Clustering")
plt.xlabel("Feature1")
plt.ylabel("Feature2")
plt.show()
gmm = GaussianMixture(n_components=k, random_state=0)
gmm.fit(X)

df['GMM_Cluster'] = gmm.predict(X)
plt.figure()
plt.scatter(X['Feature1'], X['Feature2'])
plt.title("GMM Clustering")
plt.xlabel("Feature1")
plt.ylabel("Feature2")
plt.show()
print("\nFinal Data with Clusters:\n")
print(df)
Sample Input:
Enter number of clusters (K): 2

Sample Output:
Feature1	Feature2	KMeans_Cluster	GMM_Cluster
10	20	0	0
15	24	0	0
14	22	0	0
30	40	1	1
35	45	1	1
32	38	1	1
