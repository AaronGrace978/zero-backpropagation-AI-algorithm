# Thermodynamic Self-Assembling Graph Network

## State and observation

Let $i$ denote a live node at a sensor site, and $j$ a sender site from its bounded probe set $\mathcal P_i$. The sender is the current incumbent at $j$. A node holds a predictor $\theta_i$, a phase $\phi_i$, and fast and slow heat averages $H_i,B_i$. Each port holds conductance $w_{ij}$, an incoming-signal predictor $d_{ij}\in\mathbb R^2$, and two running moments $(q_{ij},s_{ij})$. Initially $\theta,d,q,s,w,H,B=0$. Phases and intrinsic frequencies are seeded independently of the environment. $w_{ij}=0$ denotes a dormant port. At most two ports per node can be bonded.

At transition $t$, the available sensor frame is $x=x_t\in[-1,1]^N$. The next frame $y=x_{t+1}$ is revealed after all node forecasts have been made. A dormant port can sample a neighboring sensor for discovery. It contributes no feature to the prediction and exerts no phase coupling. All quantities on the right use stored state at the beginning of a tick, except where a superscript $+$ or an explicit update order indicates otherwise.

## Prediction and local correction

Define $C(z)=\operatorname{clip}(z,-1,1)$, $P(z)=\operatorname{clip}(z,-2,2)$, and $\epsilon=0.012$. Site indices on $x$ and $y$ refer to the sensor associated with a node.

$$
z_i=(x_i,(w_{ij}x_j)_{j\in\mathcal P_i}),\qquad
p_i=C(\theta_i^\top z_i),\qquad e_i=y_i-p_i
$$

$$
u_{ij}=(x_i,x_j),\qquad
\widehat m_{ij}=C(d_{ij}^\top u_{ij}),\qquad
r^{\rm in}_{ij}=y_j-\widehat m_{ij}
$$

$$
\theta_i^+=P\!\left(\theta_i+
       0.24\,\frac{e_i z_i}{\epsilon+\|z_i\|_2^2}\right),\qquad
d_{ij}^+=P\!\left(d_{ij}+
       0.18\,\frac{r^{\rm in}_{ij}u_{ij}}
                     {\epsilon+\|u_{ij}\|_2^2}\right)\quad(w_{ij}>0)
$$

A receiver predicts the next incoming sensor message $\widehat m_{ij}$ using its own and the sender's current sensor values. Its own forecast $p_i$ is the value it publishes. Both corrections use normalized, projected residual updates. The learner consumes observed frames and computes no gradient through another node, time step, or graph objective.

## Friction and phase

With $W_i=\sum_j w_{ij}$, define friction $F_i$ using the sensor residual and the residuals on live incoming edges.

$$
F_i =
\begin{cases}
0.9 e_i^2 + 0.1\,\dfrac{\sum_j w_{ij}(r^{\rm in}_{ij})^2}{\max(\epsilon,W_i)} & W_i>0,\\
e_i^2 & W_i=0
\end{cases}
$$

$$
H_i^+=0.64H_i+0.36F_i,\qquad B_i^+=0.955B_i+0.045F_i
$$

Compare the receiver and sender forecasts for the same target $y_j$. Write $\Delta_{ij}=\phi_j-\phi_i$ and let $\operatorname{wrap}$ map angles to $[-\pi,\pi)$.

$$
A_{ij}=\exp\!\left(-\frac{(\widehat m_{ij}-p_j)^2}{0.24}\right),\qquad
\phi_i^+=\operatorname{wrap}\!\left(\phi_i+\omega_i+
  0.38\,\frac{\sum_j w_{ij}A_{ij}\sin(\Delta_{ij})}{\max(1,W_i)}\right)
$$

Intrinsic frequency $\omega_i$ is sampled once per site from $[0.095,0.125]$ radians per tick. The bounded sine coupling moves phases toward aligned senders through directed incoming edges. The same agreement $A_{ij}$ also increases the bond target.

## Bonding, discovery and cooling

Estimate the ability of a sender to explain the error left when its contribution is omitted. This calculation uses the pre-update predictor, without modifying the stored state.

$$
\begin{aligned}
r^{(-j)}_i &= y_i-C(\theta_i^\top z_i-\theta_{ij}w_{ij}x_j),\\
q_{ij}^+ &= 0.90q_{ij}+0.10\,x_j r^{(-j)}_i,\\
s_{ij}^+ &= 0.90s_{ij}+0.10\,x_j^2,\\
U_{ij} &= \frac{(q_{ij}^+)^2}{s_{ij}^++\epsilon}.
\end{aligned}
$$

$U_{ij}$ is a regularized one-variable residual reduction proxy. It does not establish causal influence on its own. In this benchmark the simulator supplies the true driving offset for evaluation.

$$
G_{ij}=\tfrac12+\tfrac14(1+\cos\Delta_{ij}),\qquad
T_{ij}=\min(1,U_{ij}/0.016)\,(0.35+0.65A_{ij})\,G_{ij}
$$

For a live edge the trial conductance is $\widetilde w_{ij}=0.83w_{ij}+0.17T_{ij}$. Prune it when $\widetilde w_{ij}<0.13$, clear $w_{ij},\theta_{ij},d_{ij}$, and retain probe moments. Otherwise set $w_{ij}^+=\widetilde w_{ij}$. In particular $T_{ij}=0$ gives geometric decay.

If there is capacity after pruning, the largest $U_{ij}$ among ports dormant at the start of the tick can create one bond when $U_{ij}\ge0.005$. Seed it with

$$
w_{ij}^+=0.65,\qquad
\theta_{ij}^+=P\!\left(\frac{q_{ij}^+}{0.65(s_{ij}^++\epsilon)}\right),\qquad d_{ij}^+=0.
$$

The no-phase ablation omits the sine term and sets $G_{ij}=1$. It retains same-target forecast agreement $A_{ij}$ and the residual evidence rule.

## Mitosis and selection

After the tick's local updates, a site with no active trial may split if its cooldown has elapsed and

$$
H_i^+\ge0.085,\qquad H_i^+-B_i^+\ge0.052.
$$

The initial and post-split cooldowns are 85 ticks. A split replaces the parent with two new lineages. The baseline child inherits the entire post-update rule and publishes the site forecast. The mutant inherits the state, shifts phase by $\pi$, and clears its lateral predictors and bonds. It seeds a single replacement bond using the attachment formula above, at

$$
j^*=\arg\max_{j\in\mathcal P_i}
\frac{\bigl(q_{ij}^+-s_{ij}^+\theta_{ij}^+w_{ij}^+\bigr)^2}{s_{ij}^++\epsilon}.
$$

Here the superscript $+$ inside the score refers to the **baseline child's** parameters before the mutant clears its own lateral rule. The score estimates remaining residual covariance using the updated coefficients. It can choose a port the baseline already uses.

For the next 24 ticks both children learn normally and accumulate squared error on their own sensor forecasts. After those forecasts have been scored, promote the mutant if $L_{\rm mutant}<0.95L_{\rm baseline}$, where $L=\sum_t e_i(t)^2$ over the same trial ticks. Retire the other child and keep the winning state. Children consume only local observations. A challenger cannot change the emitted forecast during its trial.

## Boundedness and cost

For bounded sensor input, forecasts remain in $[-1,1]$, residuals in $[-2,2]$, coefficients in $[-2,2]$, heat in $[0,4]$, and conductances in $[0,1]$. The normalization floor handles zero-energy features. These are arithmetic bounds for the default rules. Heat and conductance are algorithmic state variables inspired by thermodynamics.

With $S$ sensors and $K$ probe ports per sensor, time and preallocated storage are $O(SK)$ per step and $O(SK)$ total, respectively. The prototype stages synchronous updates in NumPy arrays, with separate slots for at most one challenger per site. Each node reads its own state and at most $K$ local ports. The implementation allocates no all-pairs adjacency or fixed computation layers. For fixed $K$ and fixed maximum degree, work and memory grow linearly with sensor count.
