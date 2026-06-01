"""
3D визуализация кластеризации методом KMeans
Вариант №1: три параметра
- Параметр 1: диапазон [0.1, 5]
- Параметр 2: диапазон [0.1, 3]
- Параметр 3: значения 10%, 20%, 80%, 90% (кодируются как 0.1, 0.2, 0.8, 0.9)
Автор: Степанов А.И.
"""

# ========== БЛОК 1: ИМПОРТ БИБЛИОТЕК ==========
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.cluster import KMeans
from collections import Counter


# ========== БЛОК 2: ГЕНЕРАЦИЯ ДАННЫХ ==========
# Фиксация случайности для воспроизводимости результатов
np.random.seed(42)

# Количество точек (образцов)
n_samples = 200

# Параметр 1: равномерное распределение в диапазоне [0.1, 5]
param1 = np.random.uniform(0.1, 5, n_samples)

# Параметр 2: равномерное распределение в диапазоне [0.1, 3]
param2 = np.random.uniform(0.1, 3, n_samples)

# Параметр 3: случайный выбор из значений 10%, 20%, 80%, 90%
# Кодируем как 0.1, 0.2, 0.8, 0.9 для численной обработки
param3_values = [0.1, 0.2, 0.8, 0.9]
param3 = np.random.choice(param3_values, n_samples)

# Формирование массива M
M = np.column_stack([param1, param2, param3])

# Вывод первых 10 строк для проверки
print("=" * 60)
print("Первые 10 punktos данных (вариант №1):")
print("Параметр1 [0.1-5] | Параметр2 [0.1-3] | Параметр3 (%)")
print("-" * 60)
for i in range(10):
    print(f"{param1[i]:.4f}         | {param2[i]:.4f}        | {param3[i]*100:.0f}%")
print("=" * 60)


# ========== БЛОК 3: ОПРЕДЕЛЕНИЕ ОПТИМАЛЬНОГО КОЛИЧЕСТВА КЛАСТЕРОВ ==========
# Метод "локтя" для k от 1 до 10
inertias = []
K_range = range(1, 11)

for k in K_range:
    kmeans_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans_temp.fit(M)
    inertias.append(kmeans_temp.inertia_)

# Построение графика метода локтя
plt.figure(figsize=(8, 5))
plt.plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
plt.xlabel('Количество кластеров (k)', fontsize=12)
plt.ylabel('Инерция', fontsize=12)
plt.title('Метод "локтя" для выбора оптимального k (вариант №1)', fontsize=14)
plt.grid(True, linestyle='--', alpha=0.7)
plt.xticks(K_range)
plt.savefig('elbow_3d.png', dpi=150)
plt.close()
print("График метода локтя сохранён в файл 'elbow_3d.png'")


# ========== БЛОК 4: ВЫБОР ОПТИМАЛЬНОГО k И ОБУЧЕНИЕ МОДЕЛИ ==========
# По точке изгиба графика выбираем k=3
optimal_k = 3
print(f"\nВыбрано оптимальное количество кластеров: k = {optimal_k}")

# Обучение модели KMeans
kmeans = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
kmeans.fit(M)


# ========== БЛОК 5: ВЫВОД РЕЗУЛЬТАТОВ В КОНСОЛЬ ==========
print("\n" + "=" * 60)
print("РЕЗУЛЬТАТЫ КЛАСТЕРИЗАЦИИ")
print("=" * 60)

# Метки кластеров (первые 20)
print(f"\nМетки кластеров (первые 20): {kmeans.labels_[:20]}")

# Координаты центроидов
print("\nКоординаты центроидов:")
for i, center in enumerate(kmeans.cluster_centers_):
    print(f"  Кластер {i}: [{center[0]:.4f}, {center[1]:.4f}, {center[2]:.4f}]")
    print(f"         Параметр3: {center[2]*100:.0f}%")

# Внутрикластерная сумма квадратов
print(f"\nВнутрикластерная сумма квадратов (инерция): {kmeans.inertia_:.2f}")

# Количество итераций
print(f"Количество итераций: {kmeans.n_iter_}")

# Размер каждого кластера
cluster_sizes = Counter(kmeans.labels_)
print("\nРазмер каждого кластера:")
for cluster_id, size in sorted(cluster_sizes.items()):
    print(f"  Кластер {cluster_id}: {size} точек")


# ========== БЛОК 6: 3D ВИЗУАЛИЗАЦИЯ ==========
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# Цвета для разных кластеров
colors = ['red', 'blue', 'green']

# Отображение точек по кластерам
for i in range(optimal_k):
    cluster_points = M[kmeans.labels_ == i]
    ax.scatter(cluster_points[:, 0], 
               cluster_points[:, 1], 
               cluster_points[:, 2],
               c=colors[i], 
               label=f'Кластер {i}', 
               s=40, 
               alpha=0.7)

# Отображение центроидов
ax.scatter(kmeans.cluster_centers_[:, 0], 
           kmeans.cluster_centers_[:, 1], 
           kmeans.cluster_centers_[:, 2],
           c='black', 
           marker='X', 
           s=200, 
           label='Центроиды')

# Настройка осей
ax.set_xlabel('Параметр 1 [0.1; 5]', fontsize=12)
ax.set_ylabel('Параметр 2 [0.1; 3]', fontsize=12)
ax.set_zlabel('Параметр 3 (10%,20%,80%,90%)', fontsize=12)
ax.set_title('3D Кластеризация методом K-Means (вариант №1)', fontsize=14)
ax.legend()

# Сохранение графика
plt.savefig('scatter_plot_3d.png', dpi=150)
print("\n3D график сохранён в файл 'scatter_plot_3d.png'")
plt.show()