"""cnn_models.py - neural network classifiers for the synthetic nanopore reads (needs PyTorch)."""
from torch import nn

POOLS = ("flatten", "max")


class CNN1D(nn.Module):
    """1D CNN on the raw (fixed-length) trace.

    Input: (batch, 1, length), one channel because there is a single current value per time
    step. A stack of blocks (three is default) of [Conv1d -> BatchNorm -> ReLU -> MaxPool(2)] learn local level and
    step patterns. The result is flattened (NOT averaged over time) so the order of the
    levels along the read is kept, then two linear layers give one score per class.
    pool="max" replaces the flatten with global max pooling: each channel keeps only its
    strongest response anywhere along the read, so a pattern is detected wherever it sits
    (necessary when a barcode is hidden within a sequence).
    Output: (batch, n_classes) raw scores (logits).

    Args:
        length: Number of points in each input trace (256 here).
        n_classes: Number of classes.
        channels: Output channels of each conv block. Its length is the number of blocks.
        kernel: Conv1d kernel size
        hidden: Width of the hidden linear layer.
        dropout: Dropout probability after the hidden layer.
        pool: "flatten" (keeps position) or "max" (global max pooling; position-free).
    """

    def __init__(self, length, n_classes, channels=(16, 32, 64), kernel=7,
                 hidden=64, dropout=0.3, pool="flatten"):
        super().__init__()
        if pool not in POOLS:
            raise ValueError(f"pool must be one of {POOLS}")
        if length < 2 ** len(channels):
            raise ValueError("length is too short for this many pooling layers")
        if kernel % 2 == 0:
            raise ValueError("kernel must be odd so the padding keeps the length")
        blocks, in_channels = [], 1
        for out_channels in channels:
            blocks += [nn.Conv1d(in_channels, out_channels, kernel, padding=kernel // 2),
                       nn.BatchNorm1d(out_channels), nn.ReLU(), nn.MaxPool1d(2)]
            in_channels = out_channels
        self.features = nn.Sequential(*blocks)
        if pool == "flatten":
            head, flat = [nn.Flatten()], channels[-1] * (length // 2 ** len(channels))
        else:                                    # strongest response anywhere along the read
            head, flat = [nn.AdaptiveMaxPool1d(1), nn.Flatten()], channels[-1]
        self.classifier = nn.Sequential(
            *head, nn.Linear(flat, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))

