import numpy as np

def analyze_data(arr):
    print("Data:", arr)
    print("Mean:", np.mean(arr))
    print("Sum:", np.sum(arr))
    print("Max:", np.max(arr))
    print("Squared values:", arr ** 2)
