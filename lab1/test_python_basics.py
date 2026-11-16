from python_basics import *
from grader_contracts.python_basics import PositiveIntegerInput, TextInput, VectorPairInput

if count_vowels(TextInput(value="hello")) == 2:
    print("count_vowels пройден")
else:
    print("count_vowels не пройден")

if has_unique_characters(TextInput(value="abc")) == True:
    print("has_unique_characters пройден")
else:
    print("has_unique_characters не пройден")

if count_one_bits(PositiveIntegerInput(value=7)) == 3:
    print("count_one_bits пройден")
else:
    print("count_one_bits не пройден")

if multiplicative_persistence(PositiveIntegerInput(value=39)) == 3:
    print("multiplicative_persistence пройден")
else:
    print("multiplicative_persistence не пройден")

if mse(VectorPairInput(predicted=[1, 2], expected=[1, 4])) == 2.0:
    print("mse пройден")
else:
    print("mse не пройден")

if prime_factorization(PositiveIntegerInput(value=12)) == "(2**2)(3)":
    print("prime_factorization пройден")
else:
    print("prime_factorization не пройден")

if pyramid(PositiveIntegerInput(value=14)) == 3:
    print("pyramid пройден")
else:
    print("pyramid не пройден")

if is_balanced_number(PositiveIntegerInput(value=1234006)) == True:
    print("is_balanced_number пройден")
else:
    print("is_balanced_number не пройден")
