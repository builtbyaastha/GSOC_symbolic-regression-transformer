# Symbolic Regression using Transformers

## Overview

In this project, I tried to solve a symbolic regression problem using transformers. The idea is simple we are given some numerical data points, can a model figure out the mathematical equation behind it?

Instead of using traditional methods like genetic programming, I approached this as a sequence generation problem. The model takes input-output data points and tries to generate the corresponding equation token by token.

I used the Feynman dataset, which contains a collection of physics equations along with sampled data.

---

## What I Did

First, I processed the dataset by taking input-output pairs `(X, y)` for each equation. Since equations can have multiple variables, I simplified things by using only one variable to keep the setup consistent.

Then, I converted equations into tokens using prefix notation. This allowed me to treat equations like sequences (similar to language modeling). I also created a vocabulary of operators, variables, and constants, and padded sequences to make them the same length.

---

## Model

I built a simple transformer-based model using PyTorch.

* Numerical data `(X, y)` is flattened and passed through a linear layer
* Tokens are embedded using an embedding layer
* Both are combined and passed through a transformer encoder
* The model predicts the next token at each step

It’s not a very complex model, but enough to test the idea.

---

## Training

I trained the model using cross-entropy loss while ignoring `<PAD>` tokens. During training, I used teacher forcing, meaning the model sees the correct previous tokens while learning.

The training loss decreased steadily, which shows that the model was able to learn something from the data.

---

## Evaluation

For evaluation, I generated equations token by token using the trained model.

I measured performance using token-level accuracy. On individual samples, accuracy sometimes reached around **0.3–0.4**, but on average across multiple samples, it was around **0.08–0.15**.

---

## Observations

Even though the accuracy looks low, the model is not just guessing randomly.

It is able to generate valid tokens like variables, operators (`+`, `*`, `exp`, `sin`, etc.), and follow some structural patterns. The main issue is that token-level accuracy is very strict — even a small mistake makes the whole sequence count as incorrect.


---

## Limitations

* Small dataset size
* Simplified model
* Greedy decoding (no advanced search)
* No constraints on valid mathematical expressions
* Token accuracy does not reflect actual mathematical correctness

---

## Future Improvements

If I had more time, I would:

* Use a larger or synthetic dataset
* Try beam search instead of greedy decoding
* Add constraints to ensure valid equations
* Combine this with genetic programming (hybrid approach)
* Evaluate using numerical error instead of just token matching

---

## Tech Used

Python, PyTorch, NumPy, SymPy

---

## Final Thoughts

This project was mainly about exploring whether transformers can be used for symbolic regression. While the results are not perfect, the model does learn meaningful patterns and shows that this approach has potential.

With better data and improvements, this could be pushed much further.

---
