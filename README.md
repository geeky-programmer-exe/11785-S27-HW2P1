Quick update on HW2P1: I've added a small fine-tuning task as a new final part.

Students finish the CNN parts in MyTorch and vectorize their Conv1d. Then they use their own code to train a model on phone sensor data from 29 people and adapt it to one held-out person picked by their Andrew ID. They compare training from scratch, retraining only the last layer, and fine-tuning the whole network with a few labels. Everything runs on a laptop CPU in about a minute, and the autograder re-runs part of it to check the submitted numbers.
