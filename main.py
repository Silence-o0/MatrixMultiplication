import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from concurrent.futures import ProcessPoolExecutor


def split(M):
    r, c = M.shape
    r2, c2 = (r + 1) // 2, (c + 1) // 2
    return M[:r2, :c2], M[:r2, c2:], M[r2:, :c2], M[r2:, c2:]


def combine(C11, C12, C21, C22):
    return np.vstack((np.hstack((C11, C12)), np.hstack((C21, C22))))


def fits(A, B, L):
    return A.shape[0] <= L and A.shape[1] <= L and B.shape[1] <= L


def multiply_sequential(A, B, L):
    if fits(A, B, L):
        return A @ B
    A11, A12, A21, A22 = split(A)
    B11, B12, B21, B22 = split(B)
    C11 = multiply_sequential(A11, B11, L) + multiply_sequential(A12, B21, L)
    C12 = multiply_sequential(A11, B12, L) + multiply_sequential(A12, B22, L)
    C21 = multiply_sequential(A21, B11, L) + multiply_sequential(A22, B21, L)
    C22 = multiply_sequential(A21, B12, L) + multiply_sequential(A22, B22, L)
    return combine(C11, C12, C21, C22)


def _worker(args):
    A, B, L = args
    return multiply_sequential(A, B, L)


def parallel_matrix_multiply(A, B, L, workers=8, pool=None):
    assert A.shape[1] == B.shape[0], "incompatible shapes"
    if fits(A, B, L):
        return A @ B

    A11, A12, A21, A22 = split(A)
    B11, B12, B21, B22 = split(B)

    tasks = [
        (A11, B11, L), (A12, B21, L),
        (A11, B12, L), (A12, B22, L),
        (A21, B11, L), (A22, B21, L),
        (A21, B12, L), (A22, B22, L),
    ]

    if pool is None:
        with ProcessPoolExecutor(max_workers=workers) as p:
            r = list(p.map(_worker, tasks))
    else:
        r = list(pool.map(_worker, tasks))

    C11 = r[0] + r[1]
    C12 = r[2] + r[3]
    C21 = r[4] + r[5]
    C22 = r[6] + r[7]
    return combine(C11, C12, C21, C22)


if __name__ == "__main__":
    import time

    np.random.seed(42)

    for m, k, n in [(3, 5, 4), (7, 3, 9), (100, 80, 60), (513, 257, 129)]:
        A = np.random.rand(m, k)
        B = np.random.rand(k, n)
        C = parallel_matrix_multiply(A, B, L=32, workers=4)
        ok = np.allclose(C, A @ B)
        print(f"{m}x{k} * {k}x{n} -> {C.shape}: {'OK' if ok else 'FAIL'}")

    print("\nSpeedup benchmark")
    print(f"CPU cores: {os.cpu_count()}")

    with ProcessPoolExecutor(max_workers=8) as pool:
        warm = np.ones((16, 16))
        parallel_matrix_multiply(warm, warm, L=8, pool=pool)

        for N, L in [(2048, 512), (3072, 512), (4096, 1024)]:
            A = np.random.rand(N, N)
            B = np.random.rand(N, N)

            t0 = time.time()
            C_seq = multiply_sequential(A, B, L=L)
            t_seq = time.time() - t0

            t0 = time.time()
            C_par = parallel_matrix_multiply(A, B, L=L, pool=pool)
            t_par = time.time() - t0

            err = np.max(np.abs(C_par - C_seq))
            speedup = t_seq / t_par
            print(f"N={N}, L={L}: sequential={t_seq:.3f}s  parallel={t_par:.3f}s  "
                  f"speedup={speedup:.2f}x  max_err={err:.1e}")
