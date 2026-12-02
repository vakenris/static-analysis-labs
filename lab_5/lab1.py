import math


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


def interpolate(series, value):
    for age, frequency in series:
        if age == value:
            return round(frequency, 1)
    for (left, y_left), (right, y_right) in zip(series, series[1:]):
        if left < value < right:
            return round(y_left + (y_right - y_left) / (right - left) * (value - left), 1)
    raise ValueError("Аргумент находится вне исходного ряда.")


total = sum(frequency for _, frequency in discrete_series)
x_first, y_first = discrete_series[0]
x_last, y_last = discrete_series[-1]

x_arithmetic = round((x_first + x_last) / 2, 1)
x_geometric = round(math.sqrt(x_first * x_last), 1)
x_harmonic = round(2 * x_first * x_last / (x_first + x_last), 1)
y_arithmetic = round((y_first + y_last) / 2, 1)
y_geometric = round(math.sqrt(y_first * y_last), 1)
y_harmonic = round(2 * y_first * y_last / (y_first + y_last), 1)

models = [
    ("Линейная", "y = a*x + b", x_arithmetic, y_arithmetic),
    ("Степенная", "y = a*x^b", x_geometric, y_geometric),
    ("Показательная", "y = a*b^x", x_arithmetic, y_geometric),
    ("Гиперболическая", "y = a + b/x", x_harmonic, y_arithmetic),
    ("Обратная линейная", "y = 1/(a*x + b)", x_arithmetic, y_harmonic),
    ("Дробно-рациональная", "y = x/(a*x + b)", x_harmonic, y_harmonic),
    ("Логарифмическая", "y = a*ln(x) + b", x_geometric, y_arithmetic),
]

print("Лабораторная 5.1. Структурная идентификация")
print("\nЗадание 1. Выбор зависимости по минимуму Δs")
print(f"{'№':>2}  {'Вид зависимости':<20} {'Структура':<20} "
      f"{'x̄_s':>7} {'ȳ_s':>7} {'y_s':>7} {'Δs':>7} {'Δs, %':>8}")

results = []
for number, (name, equation, x_mean, y_mean) in enumerate(models, 1):
    y_experimental = interpolate(discrete_series, x_mean)
    delta = round(abs(y_mean - y_experimental), 1)
    percent = round(delta / total * 100, 2)
    results.append((delta, name, equation, percent))
    print(f"{number:>2}  {name:<20} {equation:<20} "
          f"{x_mean:>7.1f} {y_mean:>7.1f} {y_experimental:>7.1f} " 
          f"{delta:>7.1f} {percent:>8.2f}")

best_delta, best_name, best_equation, best_percent = min(results, key=lambda result: result[0])
print(f"\nВЫВОД: среди семи зависимостей минимальное отклонение имеет "
      f"{best_name.lower()} зависимость {best_equation}: "
      f"Δs = {best_delta:.1f}")

print("\nЗадание 2. Определение степени аппроксимирующего многочлена")
limit_percent = 2.00
limit = round(total * limit_percent / 100, 1)
print(f"Порог: {limit_percent:.2f}% от {total:.1f} = {limit:.1f}")

uniform_x = list(range(x_first, x_last + 1))
uniform_y = [interpolate(discrete_series, age) for age in uniform_x]

differences = []
row = uniform_y
for order in range(1, len(uniform_x)):
    row = [round(abs(right - left), 1) for left, right in zip(row, row[1:])]
    differences.append(row)
    if max(row) <= limit:
        degree = order
        break
else:
    raise ValueError("Не найден порядок разностей, удовлетворяющий условию.")

print(f"\n{'x':>6} {'y':>8}" + "".join(f"{'Δ' + str(order):>9}" for order in range(1, degree + 1)))
for i, (age, frequency) in enumerate(zip(uniform_x, uniform_y)):
    values = "".join(
        f"{difference[i - order]:>9.1f}" if i >= order else " " * 9
        for order, difference in enumerate(differences, 1)
    )
    print(f"{age:>6.1f} {frequency:>8.1f}{values}")

maximums = [max(difference) for difference in differences]
print(f"{'':>6} {'Максимум':>8}" + "".join(f"{value:>9.1f}" for value in maximums))
print(f"\nВЫВОД: степень аппроксимирующего многочлена — {degree}. "
      f"максимум {maximums[-1]:.1f} ≤ {limit:.1f}.")
