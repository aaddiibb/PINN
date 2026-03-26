# Physics-Informed Neural Network (PINN) for Ball Motion in PyTorch



## 1. What Is a PINN?
A **Physics-Informed Neural Network (PINN)** is a neural network that learns from two things at the same time:

- **Data** (for example, measurements from an experiment)
- **Physics rules** (for example, gravity laws)

A normal neural network only tries to match data points. A PINN tries to match data **and** stay physically reasonable.

Think of it like this:

- Data tells the model: "fit these observed points."
- Physics tells the model: "do not break the laws of nature while fitting them."

---

## 2. Problem This Project Solves
This project predicts the height of a ball over time, written as **h(t)**.

We want to estimate how high the ball is at each time value `t`, using:

- Noisy observed height data (simulated measurements)
- Known physics of vertical motion under gravity

So even if the measurements are noisy, the model should still learn a realistic trajectory.

---

## 3. Physics Intuition (No Heavy Math)
When you throw a ball upward:

- It starts moving up quickly
- Gravity slows it down
- It reaches a peak
- Then it falls back down

So the height curve is smooth and arch-shaped.

In this notebook, the exact motion rule used to generate reference data is:

```text
h(t) = h0 + v0*t - 0.5*g*t^2
```

Where:

- `h0` = initial height
- `v0` = initial upward velocity
- `g` = gravity acceleration

The PINN also enforces a physics derivative rule during training:

```text
dh/dt = v0 - g*t
```

This helps the network respect motion dynamics, not just memorize noisy points.

---

## 4. Step-by-Step Code Walkthrough

### 4.1 Data Generation (Exact + Noisy)
The notebook first creates synthetic data:

1. Build time points from `t_min` to `t_max`
2. Compute clean heights using the true physics formula
3. Add random noise to simulate measurement error

Result:

- `h_data_exact`: ideal physical heights
- `h_data_noisy`: noisy measured heights used for training

Why this is useful:

- It mimics real-world experiments where sensors are not perfect.

### 4.2 Neural Network Model
A small fully connected network (`PINNModel`) maps:

- Input: time `t`
- Output: predicted height `h(t)`

Typical architecture in this project:

- Linear layer
- `Tanh` activation
- Another hidden layer
- Output layer

Why `Tanh`:

- It is smooth and often works well for continuous physical functions.

### 4.3 Automatic Differentiation
The helper function uses PyTorch autograd to compute derivatives of network outputs with respect to time.

This is key for PINNs because we need derivatives like `dh/dt` from the model itself.

So the network is not just producing values. It is also tested on how its slope behaves.

### 4.4 Loss Functions
Training combines several losses.

#### A) Data Loss
Compares predicted height with noisy observed data.

- Goal: fit measured points
- Type in current code: Mean Squared Error (MSE)

#### B) Physics (ODE) Loss
Compares model derivative `dh/dt` with the expected physics derivative `v0 - g*t`.

- Goal: obey motion law
- Prevents unrealistic curves

#### C) Initial Condition Loss
Enforces the known starting condition:

- At `t = 0`, height should be `h0`

This anchors the trajectory at a physically correct starting point.

### 4.5 Training Loop
Each epoch does:

1. Forward pass
2. Compute all losses
3. Build weighted total loss
4. Backpropagation
5. Optimizer step
6. Print progress every few epochs

The total loss is a weighted sum:

```text
total = lambda_data*data_loss + lambda_ode*physics_loss + lambda_ic*ic_loss
```

Loss weights control the balance between fitting data and obeying physics.
![PINN Overview](S.png)

### 4.6 Evaluation and Plotting
After training:

1. The model predicts `h(t)` on a dense time grid
2. The notebook plots:
   - Noisy data points (red)
   - Exact analytical solution (black dashed)
   - PINN prediction (blue)

This visual check is very important. You can immediately see if the model is physically plausible.

---

## 5. Why Combine Physics + Data?
Using only data can fail when data is:

- Noisy
- Sparse
- Incomplete

Using only physics can fail when:

- Parameters are unknown
- Real system is slightly different from ideal theory

PINNs combine both strengths:

- Data keeps predictions tied to observations
- Physics keeps predictions realistic between observations

This usually improves stability and generalization.

---

## 6. Conceptual Diagram (Text-Based)
```text
            +------------------+
Time t ----> |   Neural Net     | ----> Predicted h(t)
            +------------------+
                     |\
                     | \__ Data Loss (match noisy measurements)
                     |
                     \____ Physics Loss (match gravity dynamics)
                      \
                       \___ IC Loss (enforce h(0) = h0)

All losses combine -> total loss -> optimizer updates network
```

---

## 7. Expected Output
During training, you will see logs like:

```text
Epoch 200/2000, Total Loss = ..., Data Loss = ..., ODE Loss = ..., IC Loss = ...
```

At the end, you should see a plot where:

- Red points are noisy observations
- Black dashed line is exact physical trajectory
- Blue line is PINN prediction

A good result means:

- Blue line is smooth
- Blue line follows the black dashed trend
- Blue line does not chase every noisy red point

---

## 8. Common Mistakes and How to Fix Them

### Mistake 1: Overfitting noisy data
Symptom:

- Prediction bends too much to pass through noisy points
- Poor physical smoothness

Fix ideas:

- Decrease `lambda_data`
- Increase `lambda_ode` and/or `lambda_ic`
- Reduce model size (fewer hidden units/layers)
- Use robust loss (for example, Huber loss) instead of plain MSE
- Add regularization (for example, weight decay)

### Mistake 2: Physics loss not working
Symptom:

- Training runs, but physics term does not improve

Fix ideas:

- Ensure time tensor used for physics has `requires_grad=True`
- Ensure derivative helper uses `create_graph=True`

### Mistake 3: Model predicts wrong initial value
Symptom:

- Curve starts at wrong height

Fix ideas:

- Increase initial condition loss weight `lambda_ic`
- Verify `h0` value is correct

### Mistake 4: `model` is not defined
Symptom:

- Error before optimizer creation

Fix ideas:

- Instantiate the model before `torch.optim.Adam(...)`

### Mistake 5: Loss weights are unbalanced
Symptom:

- One loss dominates and others become ineffective

Fix ideas:

- Tune `lambda_data`, `lambda_ode`, `lambda_ic` gradually
- Track all components in logs, not only total loss

---

## 9. How to Run
This project is in a notebook:

1. Open [f.ipynb](f.ipynb)
2. Run Cell 1
3. Inspect training logs and final plot
4. Tune noise level, model size, and loss weights to see behavior changes

---

## 10. Quick Beginner Summary
If you are new, remember this simple idea:

- A regular neural net learns from examples.
- A PINN learns from examples **plus** the laws of physics.

That is why PINNs are powerful for scientific and engineering problems where data is noisy but physics is known.
