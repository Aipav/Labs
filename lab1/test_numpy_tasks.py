
from numpy_tasks import *
from grader_contracts.numpy_tasks import *
import numpy as np


# 1. sum_prod

if np.array_equal(sum_prod(MatrixVectorBatchInput(
    [np.array([[1, 2], [3, 4]]), np.array([[2, 0], [0, 2]])],
    [np.array([[1], [2]]), np.array([[3], [4]])]
)), [[11], [19]]):
    print("sum_prod пройден")
else:
    print("sum_prod не пройден")


# 2. binarize

if np.array_equal(binarize(BinarizeInput(
    np.array([[0.2, 0.5], [0.8, 1.0]]), 0.5
)), [[0, 0], [1, 1]]):
    print("binarize пройден")
else:
    print("binarize не пройден")

if np.array_equal(binarize(BinarizeInput(
    np.array([[1, 2], [3, 4]]), 0
)), [[1, 1], [1, 1]]):
    print("binarize граничный случай пройден")
else:
    print("binarize граничный случай не пройден")


# 3. unique_rows

if unique_rows(MatrixInput(
    np.array([[1, 1, 2], [3, 3, 4], [5, 5, 5]])
)) == [[1, 2], [3, 4], [5]]:
    print("unique_rows пройден")
else:
    print("unique_rows не пройден")


# 4. unique_columns

if unique_columns(MatrixInput(
    np.array([[1, 2, 3], [1, 3, 3], [4, 3, 5]])
)) == [[1, 4], [2, 3], [3, 5]]:
    print("unique_columns пройден")
else:
    print("unique_columns не пройден")


# 5. matrix_statistics

result = matrix_statistics(RandomMatrixInput(3, 2, 0, 1, 42))

if (result.matrix.shape == (3, 2)
        and np.allclose(result.row_means, np.mean(result.matrix, axis=1))
        and np.allclose(result.column_means, np.mean(result.matrix, axis=0))
        and np.allclose(result.row_variances, np.var(result.matrix, axis=1))
        and np.allclose(result.column_variances, np.var(result.matrix, axis=0))):
    print("matrix_statistics пройден")
else:
    print("matrix_statistics не пройден")

result = matrix_statistics(RandomMatrixInput(2, 3, 5, 0, 42))

if np.all(result.matrix == 5):
    print("matrix_statistics граничный случай пройден")
else:
    print("matrix_statistics граничный случай не пройден")


# 6. plot_histograms

plot_histograms(np.array([[5]]))
print("plot_histograms пройден")


# 7. chess

if np.array_equal(chess(ChessInput(3, 4, 0, 1)), [
    [0, 1, 0, 1],
    [1, 0, 1, 0],
    [0, 1, 0, 1]
]):
    print("chess пройден")
else:
    print("chess не пройден")

if np.array_equal(chess(ChessInput(1, 1, 5, 9)), [[5]]):
    print("chess граничный случай пройден")
else:
    print("chess граничный случай не пройден")


# 8. draw_rectangle

result = draw_rectangle(RectangleInput(
    2, 2, 4, 4, (255, 0, 0), (0, 0, 0)
))

expected = np.zeros((4, 4, 3), dtype=int)
expected[1:3, 1:3] = (255, 0, 0)

if np.array_equal(result, expected):
    print("draw_rectangle пройден")
else:
    print("draw_rectangle не пройден")

result = draw_rectangle(RectangleInput(
    1, 1, 3, 3, (255, 0, 0), (0, 0, 0)
))

if result.shape == (3, 3, 3) and np.array_equal(result[1, 1], (255, 0, 0)):
    print("draw_rectangle граничный случай пройден")
else:
    print("draw_rectangle граничный случай не пройден")


# 9. draw_ellipse

result = draw_ellipse(EllipseInput(
    1, 2, 5, 5, (255, 0, 0), (0, 0, 0)
))

if (result.shape == (5, 5, 3)
        and np.array_equal(result[2, 2], (255, 0, 0))
        and np.array_equal(result[2, 1], (255, 0, 0))
        and np.array_equal(result[0, 2], (255, 0, 0))):
    print("draw_ellipse пройден")
else:
    print("draw_ellipse не пройден")


# 10. analyze_time_series

result = analyze_time_series(TimeSeriesInput(
    np.array([1, 3, 1, 5, 2]), 2
))

if (result.mean == 2.4
        and np.isclose(result.variance, 2.64)
        and np.isclose(result.std, np.sqrt(2.64))
        and result.local_maxima_indices == [1, 3]
        and result.local_minima_indices == [2]
        and np.allclose(result.moving_average, [2, 2, 3, 3.5])):
    print("analyze_time_series пройден")
else:
    print("analyze_time_series не пройден")

result = analyze_time_series(TimeSeriesInput(
    np.array([1, 2, 3]), 3
))

if (result.local_maxima_indices == []
        and result.local_minima_indices == []
        and np.allclose(result.moving_average, [2])):
    print("analyze_time_series граничный случай пройден")
else:
    print("analyze_time_series граничный случай не пройден")


# 11. one_hot

if np.array_equal(one_hot(OneHotInput(
    np.array([0, 2, 3, 0])
)), [
    [1, 0, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
    [1, 0, 0, 0]
]):
    print("one_hot пройден")
else:
    print("one_hot не пройден")

if np.array_equal(one_hot(OneHotInput(
    np.array([1, 1, 0]), 3
)), [
    [0, 1, 0],
    [0, 1, 0],
    [1, 0, 0]
]):
    print("one_hot граничный случай пройден")
else:
    print("one_hot граничный случай не пройден")
