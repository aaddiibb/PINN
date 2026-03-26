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






If you are new, remember this simple idea:

- A regular neural net learns from examples.
- A PINN learns from examples **plus** the laws of physics.

That is why PINNs are powerful for scientific and engineering problems where data is noisy but physics is known.
