# Nanopore Sequence Designer and Classifier

Final project for EN.540.635 Software Carpentry (Fall 2026).

The project has two parts:

1. **Sequence Designer (GUI).** Type a DNA sequence and see the nanopore current levels it is expected to produce,
   using a 9-mer table for R10.4.1 chemistry (`9mer_levels_v1.txt`, reported in normalized units).
2. **Simulator and classifiers.** Generate synthetic nanopore reads from known sequences, then test how well
   template matching (using a dynamic time warping algorithm) and a 1D CNN on raw traces can tell the sequences apart.

> **Important:** Part 2 is a simulation study. Results cannot be generalized to real data.

## Requirements

Python 3.10 or newer.

```
pip install numpy scipy matplotlib customtkinter torch
```

`requirements.txt` also lists the necessary packages.

## Part 1: the GUI

The kmer model `9mer_levels_v1.txt` should be in the same folder as the GUI
before running the app:

```
python gui_ctk.py
```

Features: user-defined DNA sequence converted to expected nanopore levels, a spline through the levels, a phase shift slider,
5'→3' / 3'→5' direction toggle, current level rescaling, GC content, supports upload of a different k-mer table, and allows export.

**Compare a base change.** Click any level in the plot. Each level represents one 9-mer sequence. The
column to the right of the plot offers the other three bases for the *first* base of that 9-mer.
The three alternative traces are laid over the original in different colors. Pick a base to
bold that trace and compare to the original. Click the same base again to
see all three, or press Close, click another level, or press Plot to clear. Changing one base changes
up to 9 levels.

The app is inspired by a MATLAB GUI used in the Biophysics Nanopore Laboratory at the
University of Washington. This version is a Python implementation created for this course.

The same mapping is available without a GUI:

```
python sequence_to_current.py --help
```

## Part 2: synthetic data and classifiers

### Pipeline

1. Pick class sequences (random, or `--similar N` to make classes that differ by only N bases).
2. Look up expected levels with a sliding 9-mer window.
3. Simulate the read: each level is held for a dwell time (geometric, mean 10 samples, max 60), with 0 to 3
   transition points, and Gaussian noise.
4. Z-score each read and resample it to a fixed length (256 points) so a CNN can read it.
5. Split 70/15/15 into train/validation/test, stratified by class.

Noise varies. Each 9-mer has its own noise sd (the median over all 9-mers is 0.25), and each read is scaled
by a random noise factor, so some reads are noisier than others.

### Commands

The main experiment is **barcode mode**: each read is a random sequence with a barcode (corresponding to a class)
inserted at a random position, so the model must find the barcode and use it for classification. Without
`--barcode-length`, the full sequence becomes the class/barcode.

```
# barcode task: 30-base barcodes hidden in 60-base reads
python data_generator.py --model 9mer_levels_v1.txt --barcode-length 30 --read-bases 60 --out data/bc30.csv
python dtw_algorithm.py --model 9mer_levels_v1.txt --data data/bc30.csv    # subsequence DTW (free start/end)
python train.py --data data/bc30.csv --pool max --blocks 4                # 1D CNN, finds the barcode anywhere

# plain task: the whole sequence is the class
python data_generator.py --model 9mer_levels_v1.txt --n-classes 5 --seq-length 60 --out data/plain.csv
python dtw_algorithm.py --model 9mer_levels_v1.txt --data data/plain.csv   # DTW template matching
python train.py --data data/plain.csv                                     # 1D CNN, flatten head

# training and validation accuracy per epoch (also prints each epoch)
python plot_training.py --data data/bc30.csv --pool max --blocks 4 --out training_max.png
python plot_training.py --data data/bc30.csv --pool flatten --blocks 3 --out training_flatten.png

python data_generator.py ... --similar 2              # classes differ by only 2 bases
python sweep.py --seeds 0 1 2 3 4                # all conditions x 5 seeds -> results.csv, results.md
python sweep.py --quick --methods dtw            # 1-minute smoke test (no PyTorch needed)
python sweep.py --conditions barcode30 barcode30_flatten --seeds 0 1 2 3 4   # max-pooling CNN vs the plain flatten CNN on barcodes
python sweep.py --reads-sweep 100 500 1000 --seeds 0 1 2 3 4                 # also run barcode30 at other dataset sizes (200 reads per class is the default)
python sweep.py --conditions barcode30 --length-sweep 30 60 90 120 --seeds 0 1 2 3 4   # vary the read length (30 = no flanks)
```

The full sweeps take a while (the experiments in the Results section took >30min), so
the results are included below in this README.

Datasets are plain text: `--out data/bc30.csv` creates `data/bc30.csv` (one row per read: read number, class
label, train/val/test split, split order, raw read length, barcode start, then the 256-point signal `x0` to
`x255`) and `data/bc30.json` (the class sequences, k, and every simulation setting). The data folder is created for 
organizational purposes. 

Defaults: 5 classes, 60-base sequences, 200 reads per class. Run any script with `--help` for all options.
`--pool max` uses global max pooling, so the network does not keep information about the barcode's location, 
rather it only cares for the barcode's presence or not.
The `barcode30_flatten` sweep condition is the control for this: the same barcode data, but the plain-sequence CNN
(flatten head, 3 blocks). It only assesses the CNN model.

**Length sweep.** `--length-sweep 30 60 90 120` repeats one condition (`--length-condition`, with a default of 
a barcode length of 30 nucleotides `barcode30`) at several read lengths. For a barcode condition, the barcode 
keeps its size and only the random flanks
grow (a 30-base read represents the barcode alone, so it has no flanks). For `--length-condition plain` the whole
sequence is the class and gets longer. Every read is still resampled to 256 points, so a longer read means fewer
points per base, which is a confounding variable. The 60-base row repeats the main `barcode30` condition with the same seeds.

### Classifiers

| Method | Input | Notes |
|---|---|---|
| DTW template | raw trace | template built from the known sequence, band 25 |
| Subsequence DTW | raw trace | barcode mode; a simple template-matching baseline |
| 1D CNN, flatten head | raw trace | 3 conv blocks (ReLU, max pooling), about 150k parameters; keeps where each pattern is |
| 1D CNN, global max pool | raw trace | 4 conv blocks, about 52k parameters; finds the barcode wherever it sits |

Both CNNs end in two linear layers that give one score per class; the softmax is applied inside the training
loss (cross-entropy).

Training uses Adam (lr 1e-3, batch 32), up to 30 epochs, early stopping on validation accuracy and the best
validation weights. The test split is used once, at the end.

## Results (simulated data)

In the following sub sections, the results are presented in table and graph format. 
Each row in the following tables is the mean ± standard deviation of test accuracy over 5 seeds (a seed changes the class
sequences, the simulated reads, the split and the network's start).

The commands to replicate the results are in the Commands section above (although not recommended as it is a lengthy process). 
Full per-run results are written to `results.csv` and the table to `results.md`.

### DTW vs CNN

*Investigated Question: How does a deep learning network (CNN) perform relative to a baseline algorithm (DTW) on simulated data?*

 Settings: 5 classes, 60-base
sequences (plain) or a 60-base read (barcode), 200 reads per class, 30 epochs maximum. (For reference, if a model
were to randomly guess classes, it would achieve a 20% accuracy on average.)


| Condition | DTW | 1D CNN |
|---|---|---|
| Plain, random sequences | 98.9 ± 0.8 % | 98.4 ± 1.1 % |
| Barcode, 30 bases | 71.5 ± 14.4 % | 87.1 ± 4.4 % |

The 1D CNN uses 4 convolution blocks and a global max pooling head for the barcode task, and 3 blocks
with a flatten head for plain sequences. The decision to modify the CNN architecture for barcode classification is explained in *CNN Architecture comparison*.

On plain random sequences both methods reach 98%. On barcodes hidden in random flanks, the CNN is
better for a 30-base barcode in a 60-base read.

![DTW vs CNN](figures/dtw_vs_cnn.png)
 
### CNN architecture comparison

*Investigated Question: Why use a global max pooling layer instead of a flatten layer for the barcode classification task?*

| CNN on barcode reads (30 nt barcode, 60-base read) | Test accuracy |
|---|---|
| 3 conv layers + flatten layer | 62.1 ± 7.9 % |
| 4 conv layers + global max pooling layer | 87.1 ± 4.4 % |

On barcode reads, the 4-layer CNN with global max pooling beats the 3-layer flatten CNN by about 25 points.
Part of the gain may come from the extra layer rather than the pooling alone.

![CNN architecture comparison](figures/cnn_pooling_vs_flatten.png)

### Dataset size

*Investigated Question: How does dataset size affect the performance of DTW and CNN on barcode reads?*

Barcode reads are 60 total bases in length with a 30 nt barcode randomly inserted in the sequence. 
Each dataset has 5 classes, so the total (shown in parentheses in the table and graph below) is 5 times the reads per class.

| Reads per class (total reads) | 100 (500) | 200 (1,000) | 500 (2,500) | 1000 (5,000) |
|---|---|---|---|---|
| DTW | 71.5 ± 8.2 % | 71.5 ± 14.4 % | 70.7 ± 11.6 % | 69.2 ± 10.6 % |
| 1D CNN | 68.3 ± 6.7 % | 87.1 ± 4.4 % | 93.7 ± 2.8 % | 96.7 ± 1.6 % |

The CNN improves steadily with more training data, while DTW stays flat at about 70%.

![Performance by dataset size](figures/dataset_size.png)

## Read length titration

Read length is varied from 30 to 120 bases. Each cell is the mean ± sd of the test accuracy over 5 runs.

### Sequences without barcodes

*Question Investigated: How does classification performance change if we increase the number of bases (for sequences without barcodes)?*

| Read length | 30 bases | 60 bases | 90 bases | 120 bases |
|---|---|---|---|---|
| DTW | 89.7 ± 5.8 % | 98.9 ± 0.8 % | 100.0 ± 0.0 % | 100.0 ± 0.0 % |
| 1D CNN | 98.8 ± 0.9 % | 98.4 ± 1.1 % | 98.1 ± 1.7 % | 99.2 ± 0.6 % |

Both methods achieve high accuracy across all read lengths. DTW is noticeably weaker than the CNN at 30 bases.

![DTW vs CNN: read length titration on sequences without barcodes](figures/plain_length.png)

### Sequences with a 30 nt barcode

*Investigated Question: How does classification performance change if we increase the number of bases in a DNA sequence containing
a barcode with fixed length (30 nt)?*

The 30 nt barcode sits at a random position inside a read of 30 to 120 bases, with random flanks making up the rest.
At 30 bases the read is just the barcode. 

| Barcode in a read of | 30 bases | 60 bases | 90 bases | 120 bases |
|---|---|---|---|---|
| DTW, 256 points | 64.5 ± 16.4 % | 71.5 ± 14.4 % | 68.0 ± 12.8 % | 61.6 ± 6.3 % |
| 1D CNN, 256 points | 98.9 ± 1.2 % | 87.1 ± 4.4 % | 67.1 ± 7.5 % | 49.6 ± 10.3 % |

The CNN's accuracy falls as the flanks grow, while on plain sequences it
stays at about 98%.

![CNN: plain vs barcode, by read length](figures/cnn_read_length_titration.png)

Takeaways:

- **The model struggles with classifying barcodes hidden within longer sequences.** With no flanks (30-base reads) the CNN reaches
  99%; at 120 bases it falls to about 50%. 
  DTW stays around 60 to 73% at every length.
- **Plain sequences do not get harder to classify with increasing length.** Both methods stay at 98 to 100% from 60 bases on; DTW is lower only at 30 bases (89.7%).
- **Results vary a lot between seeds** so a single run can be slightly misleading.
  For example, one run gave 90% for the barcode CNN against the 87% average.

These are simulated reads, and the DTW baseline uses a simple template built from the known sequence. A
stronger DTW baseline that actually uses training reads could change the ranking.

## Assumptions

- The 9-mer table is z-scored and has no standard-deviation column, so noise sd is assumed.
- Dwell times are geometric (mean 10 samples); levels are otherwise independent.
  Up to 3 transition samples sit on each step between levels.
- Per-k-mer noise sd is drawn once per 9-mer from a log-normal distribution (median 0.25, log-spread 0.3,
  fixed by the seed), and each read has its own noise multiplier (log-spread 0.2). These differences are an
  assumption, not measured.
- The DNA sequences are perfect: no synthesis errors (substitutions, insertions or
  deletions) are simulated.
- Not modelled: skipped or blended levels (a fast enzyme, or neighbouring levels with low contrast), gain/offset
  differences, spikes, baseline drift, homopolymer-specific effects, and
  differences between pores.

## Limitations and future work

- No real data yet. The planned next step is to test on real reads. Real data from a different pore
  would need its own k-mer table.
- The simulated traces are cleaner than real ones (real reads have more points per level and skip or blend levels),
  so the accuracies here are optimistic.
- The tables report mean ± sd over 5 seeds; a single run can differ by several points.
- The DTW baselines use simple templates; a kNN-DTW baseline may be a fairer comparison.
- The flatten and global max pool CNNs also differ in depth (3 against 4 blocks), so part of the improvement
  may come from the extra block rather than the pooling alone.

## Repository layout

```
Part 1 - sequence to expected current, and the GUI
sequence_to_current.py  core mapping: load table, clean sequence, sequence to levels, rescale, CLI
spline.py               spline through levels
plotting.py             plot themes and drawing (including the click-to-compare overlays)
gui_ctk.py              CustomTkinter GUI

Part 2a - synthetic data generation
time_simulator.py       read simulator (dwell, transitions, noise)
preprocessing.py        per-read z-score
data_generator.py       builds, splits, saves and loads datasets (plain and barcode mode)

Part 2b - classification
dtw_algorithm.py        DTW template matching, and subsequence DTW for barcodes
cnn_models.py           the 1D CNN (flatten or global max pooling head)
train.py                training and evaluation
plot_training.py        training and validation accuracy per epoch
sweep.py                repeat the experiments over several seeds, write results.csv / results.md

tests/                  unit tests (tests/test_<module>.py for each module)
9mer_levels_v1.txt      R10.4.1 9-mer level table
```

## Tests

Run from the project folder:

```
python -m unittest
```

This finds everything in `tests/`. To run one file: `python -m unittest tests.test_data_generator`.
PyTorch tests are skipped if torch is not installed.

## References and data
- Laszlo, A. H.; Derrington, I. M.; Gundlach, J. H. MspA Nanopore as a Single-Molecule Tool:
  From Sequencing to SPRNT. Methods 2016, 105, 75–89. https://doi.org/10.1016/j.ymeth.2016.03.026
- GUI concept: inspired by a MATLAB sequence designer app from the Biophysics Nanopore Laboratory,
  University of Washington.
- Kovaka, S. et al. Uncalled4 improves nanopore DNA and RNA modification detection via fast and accurate
  signal alignment. *Nature Methods* 22, 681–691 (2025). doi:10.1038/s41592-025-02631-4 
- Oxford Nanopore Technologies, R10.4.1 chemistry.
  9-mer level table `9mer_levels_v1.txt`: https://github.com/nanoporetech/kmer_models.git
- Libraries: NumPy, SciPy, Matplotlib, CustomTkinter, PyTorch.
