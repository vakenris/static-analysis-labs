import math
import matplotlib.pyplot as plt


discrete_series = [
    (14, 49), (15, 53), (16, 236), (17, 126), (18, 806), (19, 971),
    (20, 910), (21, 716), (22, 944), (23, 1071), (24, 810), (25, 1050),
    (26, 980), (27, 1263), (28, 1113), (29, 1340), (30, 734), (31, 1115),
    (32, 796), (33, 758), (34, 869), (35, 676), (36, 1198), (37, 522),
    (38, 1006), (39, 695), (40, 723), (41, 837), (42, 978), (43, 820),
    (44, 1032), (45, 690), (46, 677), (47, 831), (48, 1026), (49, 1060),
    (50, 150), (51, 188), (52, 193), (53, 47), (54, 26), (55, 62),
    (56, 76), (57, 136), (58, 262), (59, 74), (60, 266), (61, 226),
    (62, 139), (63, 183), (64, 189), (65, 79), (66, 188), (67, 128),
    (69, 202), (70, 26), (71, 85), (73, 17),
]


x, y = zip(*discrete_series)
n = len(x)
sum_x = sum(x)
sum_y = sum(y)
sum_x2 = sum(value ** 2 for value in x)
sum_y2 = sum(value ** 2 for value in y)
sum_xy = sum(age * frequency for age, frequency in discrete_series)
y_mean = sum_y / n

b = (sum_xy - sum_y * sum_x / n) / (sum_x2 - sum_x ** 2 / n)
a = (sum_y - b * sum_x) / n
y_model = [a + b * age for age in x]
sign = "+" if b >= 0 else "−"
equation = f"ŷ = {a:.4f} {sign} {abs(b):.4f}*x"

print("Лабораторная 5.2. Параметрическая идентификация")
print("\nЗадание 1. Уравнение линейной модели")
print(f"\nУравнение линейной модели: {equation}.")

print("\nЗадание 2. Коэффициент детерминации и сравнение с корреляцией")
residual_sum = sum((observed - predicted) ** 2 for observed, predicted in zip(y, y_model))
total_sum = sum((value - y_mean) ** 2 for value in y)
r_squared = 1 - residual_sum / total_sum
r_root = math.sqrt(r_squared)
r_xy = (sum_xy - sum_x * sum_y / n) / math.sqrt(
    (sum_x2 - sum_x ** 2 / n) * (sum_y2 - sum_y ** 2 / n)
)
print(f"R² = {r_squared:.4f}")
print(f"√R² = {r_root:.4f}")
print(f"r_xy = {r_xy:.4f}")
print(f"\nВЫВОД: √R² = {r_root:.4f} совпадает с |r_xy| = {abs(r_xy):.4f}. "
      f"От r_xy = {r_xy:.4f} значение √R² отличается знаком.")


plt.figure(figsize=(10, 4))
plt.scatter(x, y, color="blue", label="Исходные данные")
plt.plot(x, y_model, color="red", label=equation)
plt.xticks(x, rotation=90, fontsize=8)
plt.title("Линейная аппроксимация на корреляционном поле")
plt.xlabel("Возраст, лет")
plt.ylabel("Частота")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

