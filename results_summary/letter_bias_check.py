import os; os.environ["HF_HUB_OFFLINE"]="1"; os.environ["HF_HOME"]="/workspace/.cache/huggingface"
import numpy as np, pandas as pd
from datasets import load_dataset
from scipy import stats
m = pd.read_csv("/workspace/nndl-xai/results/stitch/mmlu/prompts.csv")
subs = sorted(m.subject.unique())
# 5-shot example answer letters per subject (same as score_mmlu.build_prefix: dev rows 0-4)
shot = {s: np.bincount(load_dataset("cais/mmlu", s, split="dev").select(range(5))["answer"], minlength=4) for s in subs}
L = "ABCD"
correct_letter = (m.answer - m.rotation) % 4
print("correct-letter share overall", np.round(np.bincount(correct_letter, minlength=4)/len(m), 4))
rows = []
for s in subs:
    d = m[m.subject == s]; n = len(d)
    for j, name in ((0, "gemma"), (1, "qwen")):
        c = np.bincount(d[f"letter_{j}"], minlength=4); share = c / n
        chi = stats.chisquare(c).pvalue
        rows.append(dict(subject=s, model=name, n=n, shots="".join(L[a] for a in np.repeat(range(4), shot[s])),
                         top=L[share.argmax()], top_share=share.max(), chi_p=chi,
                         **{f"s{L[i]}": share[i] for i in range(4)}, **{f"k{L[i]}": shot[s][i] for i in range(4)},
                         shot_top_tie=(shot[s] == shot[s].max()).sum(), top_is_shot_mode=shot[s][share.argmax()] == shot[s].max()))
r = pd.DataFrame(rows)
for name, g in r.groupby("model"):
    print(f"\n=== {name}")
    print("top-letter share across subjects: median %.3f, max %.3f (%s), min %.3f" % (g.top_share.median(), g.top_share.max(), g.loc[g.top_share.idxmax(), "subject"], g.top_share.min()))
    print("subjects with top share >= 0.30:", (g.top_share >= .30).sum(), " >=0.35:", (g.top_share >= .35).sum(), " >=0.40:", (g.top_share >= .40).sum(), "of", len(g))
    print("subjects where letter shares differ from uniform (chi2 p<0.05/57 Bonferroni):", (g.chi_p < 0.05/57).sum())
    # link to shots: share of letter L vs number of shots with answer L (57 subjects x 4 letters)
    S = g[[f"s{x}" for x in L]].to_numpy().ravel(); K = g[[f"k{x}" for x in L]].to_numpy().ravel()
    rho = stats.spearmanr(K, S).correlation
    # permutation: shuffle which subject's shot counts go with which subject's shares
    Kmat = g[[f"k{x}" for x in L]].to_numpy(); Smat = g[[f"s{x}" for x in L]].to_numpy(); rng = np.random.default_rng(0)
    null = [stats.spearmanr(Kmat[rng.permutation(len(Kmat))].ravel(), Smat.ravel()).correlation for _ in range(2000)]
    p = (1 + np.sum(np.abs(null) >= abs(rho))) / 2001
    print("Spearman(shots with letter L, model share of L): rho=%.3f, permutation p=%.4f" % (rho, p))
    for k in range(6):
        sel = K == k
        if sel.any(): print(f"  letter appears {k}x in the 5 examples: mean model share {S[sel].mean():.3f} over {sel.sum()} subject-letters")
    exp = (g.shot_top_tie / 4).sum()
    print("most-picked letter is a most-common example letter in %d of 57 subjects (chance ~%.1f)" % (g.top_is_shot_mode.sum(), exp))
    print(g.sort_values("top_share", ascending=False).head(8)[["subject", "shots", "top", "top_share", "sA", "sB", "sC", "sD"]].round(3).to_string(index=False))
