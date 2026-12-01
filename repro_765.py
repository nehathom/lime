# Reproduces marcotcr/lime #765 / #735 with a small PyTorch softmax classifier.
import torch, torch.nn as nn
from sklearn.datasets import load_digits
from lime.lime_tabular import LimeTabularExplainer

torch.manual_seed(0)
X, y = load_digits(n_class=5, return_X_y=True)          # 5 classes, 64 pixel features
X = X / 16.0
net = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 5))   # K = 5 logits
opt = torch.optim.Adam(net.parameters(), lr=0.01)
Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y)
for _ in range(200):                                     # softmax + cross-entropy training
    opt.zero_grad(); nn.functional.cross_entropy(net(Xt), yt).backward(); opt.step()

def predict_proba(a):                                    # LIME needs an (N, K) probability matrix
    with torch.no_grad():
        return torch.softmax(net(torch.tensor(a, dtype=torch.float32)), dim=1).numpy()

explainer = LimeTabularExplainer(X, discretize_continuous=False, random_state=0)
exp = explainer.explain_instance(X[0], predict_proba, num_features=3)
p = predict_proba(X[:1])[0]
print("softmax:", p.round(3), "| argmax (predicted class):", p.argmax(),
      "| labels LIME explained:", exp.available_labels())
for call in ["exp.as_list(label=0)",
             "explainer.explain_instance(X[0], predict_proba, labels=(7,))"]:
    try:
        eval(call); print(call, "-> OK")
    except Exception as e:
        print(call, "->", type(e).__name__ + ":", e)
