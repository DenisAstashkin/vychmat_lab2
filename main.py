import numpy as np

# Обратная подстановка
def backward(A, B):
    n = A.shape[0]
    X = np.zeros(n)
    
    for i in range(n - 1, -1, -1):
        s = np.dot(A[i, i + 1:], X[i + 1:])
        X[i] = (B[i] - s) / A[i, i]
        
    return X

# Прямая подстановка
def forward(A, B):
    n = A.shape[0]
    X = np.zeros(n)
    
    for i in range(n):
        s = np.dot(A[i, :i], X[:i])
        X[i] = B[i] - s
        
    return X

def main():
    
    # Задание 1 (Создать кв. матрицу (2, 4) 10х10. Найти скалярное произвдение 4 строки на 5 столбец)
    matrix = np.random.uniform(2, 4, (10, 10))
    
    print('Задание 1')
    print('=' * 50)
    print(f'Матрица:\n{matrix}')
    print(f'Умножение:\n{matrix[3, :]} на {matrix[:, 4]} равен {np.dot(matrix[3, :], matrix[:, 4])}')    
    print('=' * 50)
    print('\n')
    
    # Задание 2 (Создать 2 матрицу (2, 7). Найти произведение 3 способами)
    A = np.random.randint(2, 7, (3, 2))
    B = np.random.randint(2, 7, (2, 3))
    
    R = np.zeros((A.shape[0], B.shape[1]))
    C = np.zeros((A.shape[0], B.shape[1]))
    
    for i in range(A.shape[0]):
        for j in range(B.shape[1]):
            for k in range(A.shape[1]):
                R[i, j] += A[i, k] * B[k, j]
            
    for i in range(A.shape[0]):
        for j in range(B.shape[1]):
            C[i, j] = np.dot(A[i, :], B[:, j])
            
    
    print('Задание 2')
    print('=' * 50)
    print(f'Матрицы:\nA = {A}\nB = {B}')
    print(f'Поэлементное произведение:\n{R}')
    print(f'Векорное произведение:\n{C}')
    print(f'Проверка через np.dot:\n{np.dot(A, B)}')
    print('=' * 50)
    print('\n')
    
    # Задание 3 (Создать произвольную нижнетреугольную матрицу 5 порядка. Решить AX = B)
    n = 5
    A = np.triu(np.random.randint(1, 10, (n, n)))
    B = np.random.randint(1, 10, n).astype(float)
    X = backward(A, B)
    
    print('Задание 3')
    print('=' * 50)
    print(f'Матрица:\n A = {A}\nB = {B}')
    print(f'X = {X}')
    print(f'Проверка через solve:\nX = {np.linalg.solve(A, B)}')
    print('=' * 50)
    print('\n')
    
    # Задание 4 (Решить систему через LU разложение)
    A = np.array([
        [8.2, -3.2, 14.2, 14.8],
        [5.6, -12. ,15, -6.4],
        [5.7, 3.6, -12.4, -2.3],
        [6.8, -13.2, -6.3, -8.7]
    ])
    B = np.array([-8.4, 4.5, 3.3, 14.3])
    U = np.zeros((A.shape[0], A.shape[0]), float)
    L = np.identity(A.shape[0], float)
    
    for i in range(A.shape[0]):
        for j in range(A.shape[0]):
            if i <= j:
                U[i, j] = A[i, j] - np.dot(L[i, :i], U[:i, j])
            if i > j:
                L[i, j] = (A[i, j] - np.dot(L[i, :j], U[:j, j])) / U[j, j]

    Y = forward(L, B)
    X = backward(U, Y)

    print('Задание 4')
    print('=' * 50)
    print(f'Матрицы:\nL = {L}\nU = {U}')
    print(f'Проверка:\nA = {A} = {np.dot(L, U)}')
    print(f'Решение:\nX = {X}')
    print(f'Проверка решения через solve:\nX = {np.linalg.solve(A, B)}')
    print('=' * 50)                

if __name__ == '__main__':
    main()