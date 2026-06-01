import matplotlib.pyplot as plt

# Функциональный блок 1: Импорт библиотек - подключение модуля matplotlib для визуализации
fig, ax = plt.subplots()
ax.plot([1, 2, 3, 4], [1, 4, 2, 5])
plt.ylabel('some numbers')
plt.savefig('test.png')
plt.clf()


# Функциональный блок 2: Импорт библиотек - подключение модулей для генерации данных и работы с DataFrame
from sklearn.datasets import make_blobs
import pandas as pd

# Функциональный блок 3: Генерация данных - создание синтетического набора данных для кластеризации
dataset, classes = make_blobs(n_samples=200, n_features=2,
    centers=4, cluster_std=0.5, random_state=0)  # make_blobs - генерация точек с кластерами
df = pd.DataFrame(dataset, columns=['var1', 'var2'])
print(df.head(2))

# Функциональный блок 4: Импорт библиотек - подключение модулей для метода локтя
from yellowbrick.cluster import KElbowVisualizer
from sklearn.cluster import KMeans

# Функциональный блок 5: Метод локтя - определение оптимального количества кластеров
model = KMeans()
visualizer = KElbowVisualizer(model, k=(1,12)).fit(df)  # KElbowVisualizer - визуализация метода локтя
visualizer.fig.savefig('chart2.png')
plt.clf()

# Функциональный блок 6: Импорт библиотек - повторный импорт (уже импортированы выше)
from sklearn.cluster import KMeans
from yellowbrick.cluster import KElbowVisualizer

# Функциональный блок 7: Обучение модели KMeans - кластеризация данных
model = KMeans()
# visualizer = KElbowVisualizer(model, k=(1,12)).fit(df)
# visualizer.show()

# Функциональный блок 8: Обучение финальной модели - с оптимальным количеством кластеров
kmeans = KMeans(n_clusters=4, init='k-means++', random_state=0).fit(df)  # KMeans - алгоритм кластеризации

# Функциональный блок 9: Вывод результатов в консоль
print(kmeans.labels_)           # labels_ - метки кластеров для каждой точки
print(kmeans.cluster_centers_)  # cluster_centers_ - координаты центроидов
print(kmeans.inertia_)          # inertia_ - внутрикластерная сумма квадратов
print(kmeans.n_iter_)           # n_iter_ - количество итераций

# Функциональный блок 10: Импорт библиотек - подключение Counter для подсчёта
from collections import Counter
Counter(kmeans.labels_)
print(Counter(kmeans.labels_))  # Counter - подсчёт размера каждого кластера

# Функциональный блок 11: Импорт библиотек - подключение seaborn для визуализации
import seaborn as sns
import matplotlib.pyplot as plt

# Функциональный блок 12: Визуализация - построение диаграммы рассеяния кластеров
sns.scatterplot(data=df, x="var1", y="var2",
    hue=kmeans.labels_)          # scatterplot - построение диаграммы рассеяния
plt.savefig('scatter_plot.png')

# Функциональный блок 13: Визуализация - построение кластеров с центроидами
sns.scatterplot(data=df, x="var1", y="var2",
  hue=kmeans.labels_)
plt.scatter(kmeans.cluster_centers_[:,0],   # scatter - добавление центроидов на график
  kmeans.cluster_centers_[:,1], marker="X", c="r",
  s=80, label="centroids")
plt.legend()                                 # legend - добавление легенды
plt.savefig('clusters_with_centroids.png')