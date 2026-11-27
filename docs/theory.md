# Models and Mathematics in Ink2Text AI

## Neural networks and vision

| Concept | Definition and formula | Example and project role |
| --- | --- | --- |
| Artificial neural network | A composition of trainable transformations. A layer computes `a = f(Wx + b)`. During backpropagation, the chain rule carries gradients of the loss to weights and biases. | If a feature gets weight 2 and bias −1, input 3 becomes 5 before activation. In Ink2Text AI, training adjusts spatial filters and sequence weights jointly to reduce CTC loss. |
| Convolution | For output channel `k`, cross-correlation computes `y[i,j,k] = b[k] + Σ_(u,v,c) w[u,v,c,k] x[i+u,j+v,c]`. Frameworks commonly call this a convolution. | A filter with opposite signs on its left and right sides has a large response where brightness changes horizontally. The CNN learns local patterns from the image rather than receiving hand-written stroke rules. |
| Feature extraction | Stacks of filters combine spatial patterns. The same learned kernel runs at each location. | Early maps may respond to edges. Later blocks combine several responses. The AI Processing Lab displays six genuine activations from the first block. |
| ReLU | `max(0,x)` introduces nonlinearity. Its gradient is 1 for positive inputs and 0 for negative inputs. | Values −3 and 2 become 0 and 2. Convolutional blocks and the feature projection use ReLU. |
| Max pooling | `y[i,j,c] = max x[u,v,c]` over each pooling window. | Pooling `[[1,3],[7,2]]` yields 7. The first two blocks halve height and width. The final pool halves height only to preserve the decoding time steps. |
| Batch normalization | `y = γ(x−μ)/sqrt(σ²+ε) + β`. Training uses batch statistics and inference uses running estimates. | A value equal to the batch mean yields β. The third convolutional block applies normalization before ReLU. |

For a 64 × 256 word, the three pools produce an 8 × 64 feature map, ignoring channels. The project permutes it into width × height × channels, flattens height and channels, and then projects each of the 64 time steps. The development canvas gives 32 time steps.

## Sequence modeling

Let `x_t` be the CNN features for a band of image columns, `h_(t−1)` the previous visible state, and `c_(t−1)` the previous memory. The LSTM concatenates the current input and previous state as `z_t`.

```text
f_t = sigmoid(W_f z_t + b_f)       forget fraction
i_t = sigmoid(W_i z_t + b_i)       write fraction
g_t = tanh(W_g z_t + b_g)          candidate memory
o_t = sigmoid(W_o z_t + b_o)       output fraction
c_t = f_t ⊙ c_(t−1) + i_t ⊙ g_t
h_t = o_t ⊙ tanh(c_t)
```

The sigmoid keeps each gate between zero and one. If the old memory is 0.6, forgetting keeps 0.5 of it, and the input gate adds 0.2 of a candidate of 0.5, the new memory is 0.4. Earlier strokes can affect the recognition of present strokes. The first neural experiment reads the word in one direction.

A **bidirectional LSTM** runs a forward and backward LSTM, then concatenates their states at each position, `h_t = [h_t^forward ; h_t^backward]`. The model can use strokes before and after an ambiguous mark. For example, a right-hand stroke can resolve the interpretation of two left-hand humps. The additional right-to-left pass increases parameter count and inference cost. It suits complete word crops because the whole input is available.

**Dropout** multiplies training activations by a Bernoulli mask and scales retained values by `1/(1−p)`. At `p=0.3`, a retained activation of 0.7 becomes 1.0, keeping the expected value at 0.7. The dropout variant applies it after the recurrent stack. Evaluation and inference disable dropout.

## Connectionist temporal classification

Each time step has logits `z_k` for every vocabulary character and the blank class. Softmax converts them to normalized scores `p(k) = exp(z_k) / Σ_j exp(z_j)`. Logits 1 and 0 produce scores of about 0.73 and 0.27. These scores concern individual time steps. This application does not use them as a calibrated probability that a word is correct.

CTC lets many paths describe a single word. Define `B(path)` as collapsing adjacent repeats, then removing blanks. The probability of a label `y` is `P(y|x) = Σ_(B(a)=y) Π_t p_t(a_t|x)`. CTC minimizes `−log P(y|x)`. A dynamic program sums alternatives without enumerating every path. If two valid paths have probabilities 0.24 and 0.16, their total is 0.40 and the loss is about 0.916.

In this project, index 0 is the blank in the network’s outputs and trailing zero is padding in dense labels. Label lengths distinguish actual characters from padding. A repeated target like `ee` needs at least three positions: `e blank e`. The minimum legal sequence length is the target length plus the number of adjacent repeated pairs.

Greedy decoding chooses the maximum-scoring class at each step and applies `B`. For example, `b b e e blank e` yields `bee`. Greedy decoding is fast. Multiple paths can combine into a sequence with more total probability, a case where CTC prefix beam search can help.

## Optimization and baseline

Adam uses moving averages of gradients and squared gradients. For gradient `g_t`, it updates `m_t=β1 m_(t−1)+(1−β1)g_t` and `v_t=β2 v_(t−1)+(1−β2)g_t²`. After bias correction, the update is `θ ← θ − α m̂_t/(sqrt(v̂_t)+ε)`. With a first-step gradient of 2 and learning rate 0.001, the initial step is close to 0.001. The neural runs monitor held-out validation loss, reduce learning rate after a plateau, and keep the best checkpoint.

**HOG** computes image gradients, approximating horizontal and vertical derivatives by neighboring-pixel differences. Gradient strength is `sqrt(g_x²+g_y²)` and angle is `atan2(g_y,g_x)`. Pixels vote by gradient strength into local orientation bins, then nearby cells are normalized together. A horizontal stroke has strong vertical gradients along its edges. The baseline uses nine bins and 8 × 8 cells on spatially centered 32 × 32 glyphs.

A **linear SVM** chooses a separating hyperplane using margins. One binary formulation minimizes `½||w||² + C Σ max(0,1−y_i(w·x_i+b))²`. The baseline uses a classifier for each character against the others. It estimates boundaries through horizontal projection onto occupied columns. In a connected word, two adjoining letters can become one occupied run, so a classifier given that run has no reliable way to output both letters. Its isolated glyphs originate from licensed fonts and have known labels by construction.

## Alignment and metrics

Levenshtein distance finds the fewest substitutions, deletions and insertions that transform one sequence into another. The recurrence is `D(i,j)=min(D(i−1,j)+1, D(i,j−1)+1, D(i−1,j−1)+[a_i≠b_j])`. The program backtracks the optimal path to get matched characters and gaps. For `cat → cart`, one inserted `r` gives distance 1.

**Character error rate** is `(S+D+I)/N` across all reference characters. `cat → cart` has CER 1/3. **Word error rate** uses word tokens and the same formula. It is 1 for that example. For one reference and a prediction of zero or one word, WER is the complement of exact word accuracy. If decoding returned extra word tokens, WER could exceed that relationship. Insertions can also make CER exceed 100%.

**Exact word accuracy** is the fraction of word images with exact text matches. **Precision** is `TP/(TP+FP)`. **Recall** is `TP/(TP+FN)`. **F1** is `2PR/(P+R)`. For the inserted `r`, precision suffers under micro-averaging while recall stays at 1. A substitution adds one false positive for the emitted character and one false negative for the reference. The aligned confusion matrix stores the count of each pair, including the gap for insertions and deletions. The program uses deterministic alignment tie-breaking, so an ambiguous pair of optimal alignments can distribute errors differently.

## References

- Marti and Bunke, *The IAM-database*, IJDAR, 2002. https://doi.org/10.1007/s100320200071
- Hochreiter and Schmidhuber, *Long Short-Term Memory*, Neural Computation, 1997. https://doi.org/10.1162/neco.1997.9.8.1735
- Schuster and Paliwal, *Bidirectional recurrent neural networks*, IEEE Transactions on Signal Processing, 1997. https://doi.org/10.1109/78.650093
- Graves et al., *Connectionist Temporal Classification*, ICML, 2006. https://doi.org/10.1145/1143844.1143891
- Shi, Bai and Yao, *An End-to-End Trainable Neural Network for Image-based Sequence Recognition*, TPAMI, 2017. https://arxiv.org/abs/1507.05717
- Dalal and Triggs, *Histograms of Oriented Gradients for Human Detection*, CVPR, 2005. https://doi.org/10.1109/CVPR.2005.177
- Kingma and Ba, *Adam*, ICLR, 2015. https://arxiv.org/abs/1412.6980
- Srivastava et al., *Dropout*, JMLR, 2014. https://jmlr.org/papers/v15/srivastava14a.html
