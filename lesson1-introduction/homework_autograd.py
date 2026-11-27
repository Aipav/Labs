import torch


#2.1 Простые вычисления с градиентами

# Создайте тензоры x, y, z с requires_grad=True
x = torch.tensor(1.0, requires_grad=True)
y = torch.tensor(2.0, requires_grad=True)
z = torch.tensor(3.0, requires_grad=True)

# Вычислите функцию: f(x,y,z) = x^2 + y^2 + z^2 + 2*x*y*z
f = x**2 + y**2 + z**2 + 2*x*y*z
print("Значение функции:", f.item())

# Найдите градиенты по всем переменным
f.backward()
print("Производная по x:", x.grad.item())
print("Производная по y:", y.grad.item())
print("Производная по z:", z.grad.item())

# Проверьте результат аналитически
# df/dx = 2*x + 2*y*z = 2*1 + 2*2*3 = 14
# df/dy = 2*y + 2*x*z = 2*2 + 2*1*3 = 10
# df/dz = 2*z + 2*x*y = 2*3 + 2*1*2 = 10


#2.2 Градиент функции потерь

x = torch.tensor([1.0, 2.0, 3.0])
y_true = torch.tensor([2.0, 4.0, 6.0])

w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

y_pred = w * x + b

loss = torch.mean((y_pred - y_true) ** 2)

loss.backward()

print("Предсказания:", y_pred)
print("Ошибка:", loss.item())
print("Градиент w:", w.grad.item())
print("Градиент b:", b.grad.item())


#2.3 Цепное правило

x=torch.tensor(2.0, requires_grad=True)
f=torch.sin(x**2+1)

manual_gradient = 2 * x * torch.cos(x**2 + 1)
auto_gradient = torch.autograd.grad(f, x)[0]

print("Производная вручную:", manual_gradient.item())
print("Производная через autograd:", auto_gradient.item())