"""
Part 3 configuration. This is the ONLY file in transfer/ you are expected to tune.

Constraints enforced by the autograder:
  * Your model must have at most MAX_PARAMS parameters.
  * One full pretraining run must finish within the time limit stated in the writeup.
  * Only numpy (and your own mytorch code) may be used.
"""

# Your Andrew ID (lowercase, no @andrew.cmu.edu). It determines your personal
# target subject and seeds. The autograder rejects results.json if it doesn't match.
ANDREW_ID = ""

MAX_PARAMS = 50_000

MODEL = dict(
    channels=(32, 64, 64),
    kernel_sizes=(5, 5, 5),
    strides=(1, 2, 2),
)

# All training uses SGD with momentum (your mytorch/optim.py).
PRETRAIN = dict(lr=0.05, momentum=0.9, weight_decay=0.0,
                epochs=8, batch_size=64)

# Used for linear_probe / full fine-tuning on the target subject.
FINETUNE = dict(lr=0.01, momentum=0.9, weight_decay=0.0,
                epochs=30, batch_size=16)

# Used when training from scratch on the target subject's few labels.
SCRATCH = dict(lr=0.05, momentum=0.9, weight_decay=0.0,
               epochs=60, batch_size=16)
