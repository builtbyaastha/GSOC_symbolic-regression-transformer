# Symbolic Regression using Transformers

This project is an attempt to explore whether transformer models can learn the structure of mathematical expressions and generate symbolic equations.

Instead of directly solving symbolic regression, the idea here is to use a transformer as a **candidate generator** that produces possible expressions, which can later be refined using other methods.

---

## What I did

I built a full pipeline starting from the dataset to final expression generation.

### 1. Dataset Preprocessing

I used a small subset of the AI-Feynman dataset. Each sample contains:
- input values (X)
- output values (y)
- the actual symbolic equation

I extracted and stored these in a clean format so they can be used later for training.

---

### 2. Tokenization (important part)

Instead of treating equations as plain text, I used **SymPy** to parse them.

Then I converted each expression into **prefix notation**, because it preserves structure better than normal infix expressions.

I also normalized:
- constants → `CONST_1`, `CONST_2`, ...
- variables → `VAR_x`, `VAR_y`, ...

This helps the model focus on structure instead of memorizing numbers.

Finally, I built a vocabulary and encoded everything into integer sequences.

---

### 3. Transformer Training

I trained a basic encoder-decoder transformer using PyTorch.

Initially, the model was just repeating the same token again and again. After debugging, I realized that I had missed **causal masking** in the decoder.

Because of that, the model could see future tokens during training, which completely broke learning.

After fixing the mask, the model started learning actual structure instead of collapsing.

---

### 4. Generation

To generate expressions, I used:
- beam search  
- temperature-based sampling  

This helped improve diversity, because greedy decoding was giving almost identical outputs.

---

### 5. Evaluation

Since the model outputs prefix tokens, converting them back into valid mathematical expressions is not straightforward.

So instead of focusing on numerical accuracy, I checked whether the generated expressions are **structurally valid**.

---

## Results

Some examples of generated expressions:

- add(VAR_omega_0, sub(VAR_x2, VAR_y2))  
- add(VAR_u, VAR_v, sqrt(sub(VAR_gamma)))  
- add(VAR_u, VAR_v, sqrt(sub(CONST_1)))  

These are not perfect, but they show that the model has learned:
- how operators combine  
- how variables interact  
- basic structure of symbolic expressions  

---

## What I learned

One important thing I realized is that small implementation details matter a lot.

For example, missing the causal mask completely broke the model, and fixing it made a huge difference.

Also, with a small dataset, the model tends to repeat patterns, so decoding strategies become very important.

---

## How this connects to the project idea

In a complete system, the transformer would act as a **proposal generator**, and the generated expressions can be refined using:
- genetic programming  
- optimization methods  

So this is more like the first step in a hybrid symbolic regression pipeline.

---

## Tech stack

- Python  
- PyTorch  
- SymPy  
- NumPy  

---

## Notes

The dataset used here is small, so the model is limited. The goal was not perfect equations, but to show that transformers can learn symbolic structure.

---

## Author

Aastha Sinha  
NSUT
