# Case B: a one-logit sigmoid detector, like our midterm EfficientNet-B0/ResNet-18 heads.
import numpy as np, torch, torch.nn as nn
from sklearn.datasets import load_digits
from lime.lime_tabular import LimeTabularExplainer

torch.manual_seed(0)
X, y = load_digits(n_class=2, return_X_y=True); X = X / 16.0      # binary task
net = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))  # ONE logit
opt = torch.optim.Adam(net.parameters(), lr=0.01)
Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
for _ in range(200):
    opt.zero_grad(); nn.functional.binary_cross_entropy_with_logits(net(Xt).squeeze(1), yt).backward(); opt.step()

def p_manip(a):                      # sigmoid(logit) = P(class 1), shape (N, 1)
    with torch.no_grad():
        return torch.sigmoid(net(torch.tensor(a, dtype=torch.float32))).numpy()
def two_col(a):                      # [P(class 0), P(class 1)], shape (N, 2)
    p = p_manip(a); return np.hstack([1 - p, p])

explainer = LimeTabularExplainer(X, discretize_continuous=False, random_state=0)
for name, fn in [("sigmoid output (N,1)", p_manip), ("[1-p, p] output (N,2)", two_col)]:
    try:
        exp = explainer.explain_instance(X[1], fn, num_features=3)
        print(name, "-> explained", exp.available_labels(), exp.as_list(label=1)[:1])
    except Exception as e:
        print(name, "->", type(e).__name__ + ":", e)
