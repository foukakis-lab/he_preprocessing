from he_preprocessing.pipeline.runner import run_batch


def half(number):
    if number % 2:
        raise ValueError(f"{number} is odd")
    return number // 2


if __name__ == "__main__":  # needed with more than one worker
    results = run_batch(half, [4, 5, 6], workers=2)
    print(results[4], results[6])  # 2 3
    print(results[5].message)  # 5 is odd
