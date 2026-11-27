import torch
import time

#3.1 Подготовка данных

tensor1 = torch.rand(64, 1024, 1024)
tensor2 = torch.rand(128, 512, 512)
tensor3 = torch.rand(256, 256, 256)


#3.2 Функция измерения времени

def measure_time(operation, device, iterations=10):

    if device.type == "cuda":
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            operation()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iterations

    else:
        start = time.time()
        for _ in range(iterations):
            operation()
        end = time.time()
        return (end - start) * 1000 / iterations


# 3.3 Сравнение операций

def compare_operation(operation_cpu, operation_gpu=None):
    cpu_time = measure_time(operation_cpu, torch.device("cpu"))

    if torch.cuda.is_available() and operation_gpu is not None:
        gpu_time = measure_time(operation_gpu, torch.device("cuda"))
        speedup = cpu_time / gpu_time
    else:
        gpu_time = None
        speedup = None

    return cpu_time, gpu_time, speedup


for tensor in [tensor1, tensor2, tensor3]:

    b = tensor.clone()

    print("\nРазмер тензора:", tensor.shape)
    print("Операция                  | CPU (мс) | GPU (мс) | Ускорение")

    if torch.cuda.is_available():
        tensor_gpu = tensor.to("cuda")
        b_gpu = b.to("cuda")
    else:
        tensor_gpu = None
        b_gpu = None

    operations = [
        ("Матричное умножение", lambda: torch.matmul(tensor, b), lambda: torch.matmul(tensor_gpu, b_gpu)),

        ("Поэлементное сложение", lambda: tensor + b, lambda: tensor_gpu + b_gpu),

        ("Поэлементное умножение", lambda: tensor * b, lambda: tensor_gpu * b_gpu),

        ("Транспонирование", lambda: tensor.transpose(-2, -1), lambda: tensor_gpu.transpose(-2, -1)),

        ("Сумма всех элементов", lambda: torch.sum(tensor),lambda: torch.sum(tensor_gpu))
    ]

    for name, operation_cpu, operation_gpu in operations:

        cpu_time, gpu_time, speedup = compare_operation(
            operation_cpu,
            operation_gpu if torch.cuda.is_available() else None
        )

        if gpu_time is None:
            print(f"{name:25} | {cpu_time:8.3f} | недоступен | недоступен")
        else:
            print(f"{name:25} | {cpu_time:8.3f} | {gpu_time:8.3f} | {speedup:.2f}x")


#3.4 Анализ результатов
"""
Какие операции получают наибольшее ускорение на GPU?
Операции которые требуют очень много однотипных операций, GPU может выполнять их параллельно, CPU последовательно.
 
Почему некоторые операции могут быть медленнее на GPU?
Из-за затрат времени на передачу данных и небольшого объёма самих вычислений.

Как размер матриц влияет на ускорение?
Чем больше размер матрицы, тем больше будет объем для вычисления, которые можно выполнять параллельно.

Что происходит при передаче данных между CPU и GPU?
Данные копируются в видеопамять видеокарты и если надо возварщаются обратно. Передача данных тоже занимате время.
"""
