import torch

##1.1 Создание тензоров

# - Тензор размером 3x4, заполненный случайными числами от 0 до 1
tensor_random=torch.rand(3,4)
print("\nСлучайный тензор: ")
print(tensor_random)

# - Тензор размером 2x3x4, заполненный нулями
tensor_zeros=torch.zeros(2,3,4)
print("\nТензор из нулей: ")
print(tensor_zeros)

# - Тензор размером 5x5, заполненный единицами
tensor_ones=torch.ones(5,5)
print("\nТензор из единиц: ")
print(tensor_ones)

# - Тензор размером 4x4 с числами от 0 до 15 (используйте reshape)
tensor_range=torch.arange(0,16).reshape(4,4)
print("\nТензор последовательность: ")
print(tensor_range)


#1.2 Операции с тензорами

# Дано: тензор A размером 3x4 и тензор B размером 4x3
A=torch.rand(3,4)
B=torch.rand(4,3)
print("A: ")
print(A)
print("B: ")
print(B)

# - Транспонирование тензора A
A_transposed=A.T
print("\nТензор A транспонированная: ")
print(A_transposed)

# - Матричное умножение A и B
matrix_multiplication=torch.matmul(A,B)
print("\nМатричное умножение A и B: ")
print(matrix_multiplication)

# - Поэлементное умножение A и транспонированного B
elementwise_multiplication=A*B.T
print("\nПоэлементное умножение A и транспонированного B: ")
print(elementwise_multiplication)

# - Вычислите сумму всех элементов тензора A
total_sum=torch.sum(A)
print("\nСумма всех элементов тензора A: ")
print(total_sum)


#1.3 Индексация и срезы

# Создайте тензор размером 5x5x5
tensor_3d=torch.arange(0,125).reshape(5,5,5)

# Извлеките:
# - Первую строку
first_row=tensor_3d[0,0,:]
print("\nПервая строка: ")
print(first_row)

# - Последний столбец
last_column=tensor_3d[:,:,-1]
print("\nПоследний столбец: ")
print(last_column)

# - Подматрицу размером 2x2 из центра тензора
center=tensor_3d[0,1:3,1:3]
print("\nПодматрица размером 2*2 из центра тензора:")
print(center)

# - Все элементы с четными индексами
even_numbers=tensor_3d[::2,::2,::2]
print("\nВсе элементы с четными индексами:")
print(even_numbers)


#1.4 Работа с формами

# Создайте тензор размером 24 элемента
tensor24=torch.arange(0,24)
print("\nТензор из 24 элементов:")
print(tensor24)

# Преобразуйте его в формы:
# - 2x12
tensor_2x12 = tensor24.reshape(2, 12)
print("\nФорма 2x12:")
print(tensor_2x12)

# - 3x8
tensor_3x8 = tensor24.reshape(3, 8)
print("\nФорма 3x8:")
print(tensor_3x8)

# - 4x6
tensor_4x6 = tensor24.reshape(4, 6)
print("\nФорма 4x6:")
print(tensor_4x6)

# - 2x3x4
tensor_2x3x4 = tensor24.reshape(2, 3, 4)
print("\nФорма 2x3x4:")
print(tensor_2x3x4)

# - 2x2x2x3
tensor_2x2x2x3 = tensor24.reshape(2, 2, 2, 3)
print("\nФорма 2x2x2x3:")
print(tensor_2x2x2x3)