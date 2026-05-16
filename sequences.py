import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os

AA = [
    'A', 'C', 'E', 'D', 'G', 'F', 'I', 'H', 'K', 'M',
    'L', 'N', 'Q', 'P', 'S', 'R', 'T', 'W', 'V', 'Y',
    'X', 'NoSeq'
]

SS = ['L', 'B', 'E', 'G', 'I', 'H', 'S', 'T', 'NoSeq']

# -------------------------
# Plot functions
# -------------------------
def plot_secondary_structure(train_ss, test_ss):
    plt.figure(figsize=(8, 3))

    plt.subplot(1, 2, 1)
    plt.title('Training set')
    plt.bar(train_ss.index, train_ss['count'], width=0.5)
    plt.grid(True, axis='y')

    plt.subplot(1, 2, 2)
    plt.title('Test set')
    plt.bar(test_ss.index, test_ss['count'], width=0.5)
    plt.grid(True, axis='y')

    plt.tight_layout()

    os.makedirs('figure', exist_ok=True)

    plt.savefig('figure/ss.png')

def plot_amino_acid(train_aa, test_aa):
    plt.figure(figsize=(8, 3))

    plt.subplot(1, 2, 1)
    plt.title('Training set')
    plt.bar(train_aa.index, train_aa['count'], width=0.6)
    plt.grid(True, axis='y')

    plt.subplot(1, 2, 2)
    plt.title('Test set')
    plt.bar(test_aa.index, test_aa['count'], width=0.6)
    plt.grid(True, axis='y')

    plt.tight_layout()

    os.makedirs('figure', exist_ok=True)

    plt.savefig('figure/amino_acid.png', dpi=100)

def plot_sequence_length(train_seq_len, test_seq_len):
    plt.figure(figsize=(8, 3))

    plt.subplot(1, 2, 1)
    plt.title('Training set')
    plt.hist(train_seq_len, bins=100)
    plt.grid(True, axis='y')

    plt.subplot(1, 2, 2)
    plt.title('Test set')
    plt.hist(test_seq_len, bins=100)
    plt.grid(True, axis='y')

    plt.tight_layout()

    os.makedirs('figure', exist_ok=True)

    plt.savefig('figure/seq_len.png', dpi=100)

# -------------------------
# Dataset loader
# -------------------------
def data_load(path):
    data = np.load(path)

    # Shape:
    # (num_sequences, 700, 57)
    data = data.reshape(-1, 700, 57)

    # -------------------------
    # Amino acid input features
    # -------------------------
    X = data[:, :, np.arange(21)]

    # (batch, seq_len, features)
    # -> (batch, features, seq_len)
    X = X.transpose(0, 2, 1).astype('float32')

    # -------------------------
    # Secondary structure labels
    # -------------------------
    y = data[:, :, 22:30]

    y = np.array([
        np.dot(yi, np.arange(8))
        for yi in y
    ]).astype('int64')

    # -------------------------
    # Sequence mask / lengths
    # -------------------------
    mask = data[:, :, 30] * -1 + 1

    seq_len = mask.sum(axis=1).astype('int')

    return X, y, seq_len

# -------------------------
# Main preprocessing
# -------------------------
def main(args):
    train_X, train_y, train_seq_len = data_load(args.train_path)

    test_X, test_y, test_seq_len = data_load(args.test_path)

    print(f'Training set: {len(train_seq_len)} sequences')
    print(f'Test set: {len(test_seq_len)} sequences')

    os.makedirs('data', exist_ok=True)

    # -------------------------
    # Sequence length distribution
    # -------------------------
    plot_sequence_length(train_seq_len, test_seq_len)

    # -------------------------
    # Amino acid composition
    # -------------------------
    train_aa = []
    test_aa = []

    for seq, seq_len in zip(train_X, train_seq_len):
        for aa in seq[:, :seq_len].T:
            train_aa.append(AA[aa.argmax()])

    train_aa = pd.DataFrame(
        train_aa,
        columns=['AA']
    ).groupby('AA').aggregate(count=('AA', 'size'))

    for seq, seq_len in zip(test_X, test_seq_len):
        for aa in seq[:, :seq_len].T:
            test_aa.append(AA[aa.argmax()])

    test_aa = pd.DataFrame(
        test_aa,
        columns=['AA']
    ).groupby('AA').aggregate(count=('AA', 'size'))

    plot_amino_acid(train_aa, test_aa)

    # -------------------------
    # Secondary structure composition
    # -------------------------
    train_ss = []
    test_ss = []

    for seq, seq_len in zip(train_y, train_seq_len):
        for ss in seq[:seq_len]:
            train_ss.append(SS[int(ss)])

    train_ss = pd.DataFrame(
        train_ss,
        columns=['SS']
    ).groupby('SS').aggregate(count=('SS', 'size'))

    for seq, seq_len in zip(test_y, test_seq_len):
        for ss in seq[:seq_len]:
            test_ss.append(SS[int(ss)])

    test_ss = pd.DataFrame(
        test_ss,
        columns=['SS']
    ).groupby('SS').aggregate(count=('SS', 'size'))

    plot_secondary_structure(train_ss, test_ss)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Protein Secondary Structure Prediction with CB513'
    )

    parser.add_argument('--train_path', default='data/train.npy')

    parser.add_argument('--test_path', default='data/CB513.npy')

    args = parser.parse_args()

    print(vars(args))

    main(args)