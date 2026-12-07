"""Kalman-фильтр для bbox — порт Services/KalmanFilter.cs.

Состояние: [x, y, w, h, vx, vy, vw] (7D). Матричная алгебра реализована здесь же
(включая ту же Gauss-Jordan инверсию 4x4), чтобы поведение совпадало с оригиналом.
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def _identity(n: int) -> np.ndarray:
    return np.eye(n, dtype=float)


class KalmanFilter:
    def __init__(self):
        self._seconds_based = False
        self._x = np.zeros(7, dtype=float)
        self._P = np.zeros((7, 7), dtype=float)
        self._F = np.zeros((7, 7), dtype=float)
        self._H = np.zeros((4, 7), dtype=float)
        self._Q = np.zeros((7, 7), dtype=float)
        self._R = np.zeros((4, 4), dtype=float)

        # Инициализация матрицы переходов (identity + velocity)
        for i in range(7):
            self._F[i, i] = 1.0
            self._P[i, i] = 10.0
        # Constant-velocity transition: исходная identity-матрица не использовала скорость.
        self._F[0, 4] = 1.0
        self._F[1, 5] = 1.0
        self._F[2, 6] = 1.0

        for i in range(4):
            self._H[i, i] = 1.0
        for i in range(4):
            self._Q[i, i] = 1.0
        for i in range(4, 7):
            self._Q[i, i] = 0.01
        for i in range(4):
            self._R[i, i] = 10.0

    def init(self, x: float, y: float, w: float, h: float, seconds_based: bool = False,
             velocity_x: float = 0.0, velocity_y: float = 0.0) -> None:
        self._seconds_based = seconds_based
        self._x[0] = x
        self._x[1] = y
        self._x[2] = w
        self._x[3] = h
        self._x[4] = velocity_x if math.isfinite(velocity_x) else 0.0
        self._x[5] = velocity_y if math.isfinite(velocity_y) else 0.0
        self._x[6] = 0.0
        if seconds_based:
            for i in range(4, 7):
                self._P[i, i] = 10000.0

    # старый стиль имён C#
    Init = init

    def predict(self, dt: float = 1.0) -> None:
        if not math.isfinite(dt) or dt <= 0:
            return
        self._F[0, 4] = dt
        self._F[1, 5] = dt
        self._F[2, 6] = dt
        if self._seconds_based:
            # Continuous white acceleration: неопределённость растёт со временем источника.
            self._Q[:] = 0.0
            for axis in range(3):
                velocity = axis + 4
                density = 225.0 if axis == 2 else 900.0
                self._Q[axis, axis] = density * dt * dt * dt / 3.0
                self._Q[axis, velocity] = density * dt * dt / 2.0
                self._Q[velocity, axis] = density * dt * dt / 2.0
                self._Q[velocity, velocity] = density * dt
            self._Q[3, 3] = 25.0 * dt
        # x = F * x
        self._x = self._F @ self._x
        # P = F * P * F^T + Q
        self._P = self._F @ self._P @ self._F.T + self._Q

    Predict = predict

    def update(self, z_x: float, z_y: float, z_w: float, z_h: float) -> None:
        z = np.array([z_x, z_y, z_w, z_h], dtype=float)

        # y = z - H * x (остаток)
        y = z - self._H @ self._x
        # S = H * P * H^T + R
        S = self._H @ self._P @ self._H.T + self._R
        # K = P * H^T * S^-1 (Kalman gain)
        K = self._P @ self._H.T @ self._matrix_inverse(S)
        # x = x + K * y
        self._x = self._x + K @ y
        # P = (I - K * H) * P
        self._P = (np.eye(7) - K @ self._H) @ self._P

    Update = update

    def get_state(self) -> Tuple[float, float, float, float]:
        return (self._x[0], self._x[1], self._x[2], self._x[3])

    GetState = get_state

    @staticmethod
    def _matrix_inverse(M: np.ndarray) -> np.ndarray:
        """Упрощённая инверсия (Gauss-Jordan) — та же последовательность шагов, что в C#."""
        n = M.shape[0]
        A = np.array(M, dtype=float, copy=True)
        I = _identity(n)
        for col in range(n):
            pivot_row = col
            for row in range(col + 1, n):
                if abs(A[row, col]) > abs(A[pivot_row, col]):
                    pivot_row = row
            # Swap rows
            A[[col, pivot_row]] = A[[pivot_row, col]]
            I[[col, pivot_row]] = I[[pivot_row, col]]
            div = A[col, col]
            if abs(div) < 1e-10:
                continue
            A[col, :] /= div
            I[col, :] /= div
            for row in range(n):
                if row == col:
                    continue
                factor = A[row, col]
                A[row, :] -= factor * A[col, :]
                I[row, :] -= factor * I[col, :]
        return I
