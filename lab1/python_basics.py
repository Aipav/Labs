"""Заготовки задач на базовый Python."""

from grader_contracts.python_basics import PositiveIntegerInput, TextInput, VectorPairInput


def count_vowels(data: TextInput) -> int:
    text = data.value
    count = 0

    for char in text.lower():
        if char in 'aeiou':
            count += 1
    return count

def has_unique_characters(data: TextInput) -> bool:
    text = data.value
    return len(text) == len(set(text))

def count_one_bits(data: PositiveIntegerInput) -> int:
    number = data.value
    return bin(number).count('1')

def multiplicative_persistence(data: PositiveIntegerInput) -> int:
    number = data.value
    count = 0

    while number >= 10:
        res = 1
        for char in str(number):
            res *= int(char)
        number = res
        count += 1
    return count

def mse(data: VectorPairInput) -> float:
    predicted, expected = data.predicted, data.expected
    summa = 0
    for i in range(len(predicted)):
        summa += (predicted[i] - expected[i]) ** 2
    return summa / len(predicted)

def prime_factorization(data: PositiveIntegerInput) -> str:
    number = data.value
    result = ""
    divisor = 2
    while divisor * divisor <= number:
        power = 0
        while number % divisor == 0:
            number //= divisor
            power += 1
        if power == 1:
            result += f"({divisor})"
        elif power > 1:
            result += f"({divisor}**{power})"
        divisor += 1

    if number > 1:
        result += f"({number})"
    return result

def pyramid(data: PositiveIntegerInput) -> int | str:
    cube_count = data.value
    level = 1

    while cube_count >= level ** 2:
        cube_count -= level ** 2
        level += 1
    if cube_count == 0:
        return level - 1
    else:
        return "It is impossible"

def is_balanced_number(data: PositiveIntegerInput) -> bool:
    number = data.value
    text=str(number)
    mid = len(text) // 2

    left = text[:mid]
    right = text[mid + len(text) % 2:]

    left_sum=sum(int(char) for char in left)
    right_sum=sum(int(char) for char in right)
    return left_sum == right_sum
