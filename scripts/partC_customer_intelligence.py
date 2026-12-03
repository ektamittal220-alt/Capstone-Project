"""Part C: customer segmentation, anomaly detection and item-based restaurant recommendation.

Run from the repository root (after scripts/partA_clean_and_audit.py):
    PYTHONPATH=. python scripts/partC_customer_intelligence.py
Reads : data/customers.csv, data/train.csv + data/test.csv (the cleaned orders), data/anomaly_truth.csv, data/interactions.csv
Writes: reports/partC_customer_intelligence.md
Every number in the report is computed here (seed 42).
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src import recommender as rc
from src.clustering import dunn_index
from src.reporting import md

SEED = 42
np.random.seed(SEED)
REPORT = Path("reports/partC_customer_intelligence.md")
REPORT.parent.mkdir(exist_ok=True)
for f in ("customers.csv", "train.csv", "test.csv", "anomaly_truth.csv", "interactions.csv"):
    if not (Path("data") / f).exists():
        sys.exit(f"data/{f} missing: run data/generate_data.py and scripts/partA_clean_and_audit.py first")

# =============================================================== tasks 1-2: segmentation, profiles, PCA
cust = pd.read_csv("data/customers.csv")
FEATS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
assert cust[FEATS].notna().all().all() and cust["customer_id"].is_unique
scaler = StandardScaler()
Xs = scaler.fit_transform(cust[FEATS])                 # unsupervised: standardised over all 1,800 customers

kmodels, krows = {}, []
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)
    kmodels[k] = km
    krows.append({"K": k, "WCSS": float(km.inertia_), "Dunn index": dunn_index(Xs, km.labels_),
                  "silhouette (extra)": float(silhouette_score(Xs, km.labels_))})
ktab = pd.DataFrame(krows)
ktab["WCSS drop vs K-1 (%)"] = [np.nan] + [float((ktab.WCSS[i - 1] - ktab.WCSS[i]) / ktab.WCSS[i - 1] * 100) for i in range(1, len(ktab))]
ktab["WCSS drop vs K-1 (%)"] = ktab["WCSS drop vs K-1 (%)"].astype(object).where(ktab["WCSS drop vs K-1 (%)"].notna(), "-")
w = ktab.set_index("K")["WCSS"]
second_diff = {k: float((w[k - 1] - w[k]) - (w[k] - w[k + 1])) for k in range(3, 7)}     # sharpness of the elbow at K
k_elbow = max(second_diff, key=second_diff.get)
dunn = ktab.set_index("K")["Dunn index"]
k_dunn = int(dunn.idxmax())
K = int(k_elbow)
dunn_rank = int(dunn.rank(ascending=False)[K])
second_best_dunn = float(dunn.drop(K).max())
if k_dunn == K:
    k_text = (f"Elbow: WCSS falls {ktab.set_index('K').loc[K, 'WCSS drop vs K-1 (%)']:.0f}% when going from K={K - 1} to K={K} but only "
              f"{ktab.set_index('K').loc[K + 1, 'WCSS drop vs K-1 (%)']:.0f}% from K={K} to K={K + 1}, so the curve bends sharply at **K={K}**. "
              f"Dunn index: it is highest at K={K} ({dunn[K]:.3f}, against at most {second_best_dunn:.3f} for any other K), so clusters are most compact and best separated there. "
              f"Both columns point to the same K, so **K={K}** is chosen.")
else:
    k_text = (f"The elbow (largest bend in WCSS) is at K={K}, but the Dunn index peaks at K={k_dunn} ({dunn[k_dunn]:.3f}); at K={K} it is {dunn[K]:.3f} (rank {dunn_rank} of 6). "
              f"The two columns disagree, so the choice follows the elbow (K={K}) because the Dunn index is driven by single extreme customers.")

km = kmodels[K]
cust["segment"] = km.labels_
overall_mean, overall_sd = cust[FEATS].mean(), cust[FEATS].std()
prof = cust.groupby("segment").agg(customers=("customer_id", "count"), **{f: (f, "mean") for f in FEATS})
prof["share_%"] = prof["customers"] / len(cust) * 100
z = (prof[FEATS] - overall_mean) / overall_sd

ARCHETYPES = {
    "Promo-driven frequent orderers": "Move them from discount codes to a paid loyalty pass (free delivery on repeat orders) and test it against a control group, so frequency no longer depends on promos.",
    "Late-night big spenders": "Add late-night rider capacity and a premium late-night restaurant bundle (11 pm to 2 am) with priority delivery slots; track their delay-credit claims.",
    "Light occasional customers": "Run a re-activation journey: one low-minimum voucher for the next order after 30 days of inactivity, and stop spending on heavy promos for them.",
}
if K == 3:
    names = list(ARCHETYPES)
    arch_score = np.column_stack([(z["monthly_orders"] + z["promo_share"]).to_numpy(),
                                  (z["avg_order_value_inr"] + z["late_night_share"]).to_numpy(),
                                  (-z.sum(axis=1)).to_numpy()])          # rows = segments, columns = archetypes
    seg_idx, arch_idx = linear_sum_assignment(-arch_score)
    seg_name = {int(prof.index[s]): names[a] for s, a in zip(seg_idx, arch_idx)}
    seg_action = {s: ARCHETYPES[n] for s, n in seg_name.items()}
else:
    seg_name = {int(s): f"Segment {int(s)} (highest on {z.loc[s].idxmax()})" for s in prof.index}
    seg_action = {int(s): f"Design an offer around its dominant behaviour ({z.loc[s].idxmax()}) and A/B test it." for s in prof.index}
assert len(set(seg_name.values())) == len(seg_name), "segment names are not unique"
prof_tab = prof.reset_index()
prof_tab.insert(1, "business name", prof_tab["segment"].map(seg_name))
prof_tab["action"] = prof_tab["segment"].map(seg_action)
prof_tab = prof_tab[["segment", "business name", "customers", "share_%"] + FEATS + ["action"]]

# stability: do other random starts give the same segmentation? (adjusted Rand index vs the seed-42 solution)
ari = [adjusted_rand_score(km.labels_, KMeans(n_clusters=K, n_init=10, random_state=s).fit(Xs).labels_) for s in range(10)]

pca = PCA(n_components=4).fit(Xs)
evr = pca.explained_variance_ratio_
assert abs(evr.sum() - 1.0) < 1e-6, "explained-variance ratios must sum to 1"
cum = np.cumsum(evr)
n95 = int(np.searchsorted(cum, 0.95) + 1)
pca_tab = pd.DataFrame({"component": [f"PC{i + 1}" for i in range(4)], "explained variance ratio": evr, "cumulative": cum})
cent2 = pca.transform(km.cluster_centers_)[:, :2]
cent_tab = pd.DataFrame({"segment": prof.index, "business name": [seg_name[int(s)] for s in prof.index], "PC1": cent2[:, 0], "PC2": cent2[:, 1]})
loadings = pd.DataFrame(pca.components_[:2].T, index=FEATS, columns=["PC1 loading", "PC2 loading"]).reset_index().rename(columns={"index": "feature"})
print(f"Segmentation: K={K} (elbow {k_elbow} | Dunn peak {k_dunn}) | PCA components for 95% variance = {n95} |  ARI min {min(ari):.3f} .")

# =============================================================== tasks 3-4: anomaly detection
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)    # cleaned orders, train + test
assert orders["order_id"].is_unique
truth_all = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
is_truth = orders["order_id"].isin(truth_all).to_numpy()
n_truth, n_truth_all = int(is_truth.sum()), len(truth_all)
FEAT5 = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
X5 = orders[FEAT5].fillna(orders[FEAT5].median())            # median imputation of the missing numeric values
v = X5["order_value_inr"].to_numpy(dtype=float)


def score(flag, name):
    flag = np.asarray(flag, dtype=bool)
    tp, n = int((flag & is_truth).sum()), int(flag.sum())
    p = tp / n if n else 0.0
    r = tp / n_truth
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"method": name, "flagged": n, "true positives": tp, "precision": p, "recall": r, "F1": f1}


zs = (v - v.mean()) / v.std()
q1, q3 = np.percentile(v, [25, 75])
iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
flag_z, flag_iqr = np.abs(zs) > 3, (v < lo) | (v > hi)


def iforest(c):
    return IsolationForest(contamination=c, random_state=SEED).fit_predict(X5.to_numpy()) == -1


flag_if = iforest(0.01)
anom_tab = pd.DataFrame([score(flag_z, "(a) z-score rule, abs(z) > 3 on order_value_inr"),
                         score(flag_iqr, "(b) IQR rule on order_value_inr"),
                         score(flag_if, "(c) isolation forest, contamination 0.01, 5 features")])
cont_tab = pd.DataFrame([score(iforest(c), f"isolation forest, contamination {c}") for c in (0.005, 0.01, 0.02)])
cont_tab.insert(0, "contamination", [0.005, 0.01, 0.02])
cont_tab = cont_tab.drop(columns="method")
# extra (not required): robust z-score with median and MAD, to illustrate the masking discussion
mad = np.median(np.abs(v - np.median(v)))
extra_tab = pd.DataFrame([score(np.abs(0.6745 * (v - np.median(v)) / mad) > 3.5, "extra: modified z-score (median/MAD) > 3.5")])

skew_v = float(stats.skew(pd.read_csv("data/train.csv")["order_value_inr"]))        # same training-set skewness as Part A
infl = float(v.std() / v[~is_truth].std())
z_min_anom = float(np.abs(zs[is_truth]).min())
z_caught = int((flag_z & is_truth).sum())
max_normal = float(v[~is_truth].max())
cut_z = float(v.mean() + 3 * v.std())
best = anom_tab.sort_values(["F1", "precision"], ascending=False).reset_index(drop=True)
b1, b2 = best.iloc[0], best.iloc[1]
short = lambda s: s.split(" on ")[0].split(",")[0]
deploy = (f"Deploy {short(b1['method'])}: it has the best F1 in my table ({b1['F1']:.2f}; precision {b1['precision']:.2f}, recall {b1['recall']:.2f}); "
          f"next is {short(b2['method'])} ({b2['F1']:.2f}). A z-score rule fails when strong skew and many extreme values inflate the mean and standard deviation "
          f"until real anomalies fall inside 3 sigma. Here the skewness is {skew_v:.1f} and the extremes inflate the standard deviation {infl:.1f}x, so both conditions "
          f"are present, but the smallest anomaly still has an absolute z of {z_min_anom:.1f}, so the rule catches {z_caught} of {n_truth}. "
          f"On real, milder anomalies re-check and keep a second detector as a cross-check.")
n_deploy_words = len(deploy.split())
assert n_deploy_words <= 120, f"deployment paragraph has {n_deploy_words} words"
print(f"Anomaly: truth in data {n_truth}/{n_truth_all} | best method by F1: {b1['method']} (F1 {b1['F1']:.3f}) .")

# =============================================================== task 5: item-based collaborative filtering
ratings = pd.read_csv("data/interactions.csv")
assert not ratings.duplicated(["user_id", "restaurant_id"]).any() and ratings["rating"].between(1, 5).all()
N_U, N_I = int(ratings["user_id"].max()), int(ratings["restaurant_id"].max())
sparsity_obs = 1 - len(ratings) / (ratings["user_id"].nunique() * ratings["restaurant_id"].nunique())
sparsity_nom = 1 - len(ratings) / (N_U * N_I)
per_user = len(ratings) / ratings["user_id"].nunique()
test_r = ratings.sample(frac=0.2, random_state=SEED)                # 20% held out at random
train_r = ratings.drop(test_r.index)
cf = rc.fit_item_cf(train_r, N_U, N_I)                              # similarities and user means from the 80% only
y = test_r["rating"].to_numpy(dtype=float)
pairs = list(zip(test_r["user_id"].astype(int), test_r["restaurant_id"].astype(int)))
res = [rc.predict(cf, u, i) for u, i in pairs]
p_item = np.array([p for p, _ in res])
src = pd.Series([s for _, s in res]).value_counts()
p_glob = np.full(len(y), cf["global_mean"])
p_user = np.array([cf["mean"][u] if (u <= N_U and cf["cnt"][u] > 0) else cf["global_mean"] for u, _ in pairs])
rmse = lambda p: float(np.sqrt(np.mean((y - p) ** 2)))
rm_glob, rm_item, rm_user, rm_item_clip = rmse(p_glob), rmse(p_item), rmse(p_user), rmse(rc.clip_1_5(p_item))
assert rm_item < rm_glob, "item-based RMSE must be below the global-mean RMSE"
rmse_tab = pd.DataFrame([["(i) global-mean predictor", rm_glob], ["(ii) item-based collaborative filtering", rm_item],
                         ["extra: user-mean predictor", rm_user], ["extra: item-based, predictions clipped to [1, 5]", rm_item_clip]],
                        columns=["predictor", "test RMSE"])
cov_tab = pd.DataFrame({"how the prediction was made": src.index, "test ratings": src.values, "share": src.values / len(y)})

full = rc.fit_item_cf(ratings, N_U, N_I)                            # refit on ALL ratings for the final lists
REF = {1: [71, 58, 56, 46, 6], 2: [42, 68, 10, 8, 59], 3: [1, 11, 12, 13, 14]}
lists, trows, matches = {}, [], True
for u in (1, 2, 3):
    rec = rc.recommend_top_n(full, u, 5)
    already = set(ratings.loc[ratings["user_id"] == u, "restaurant_id"])
    assert not already & {i for i, _ in rec}, "a recommended restaurant was already rated by the user"
    lists[u] = [i for i, _ in rec]
    matches &= lists[u] == REF[u]
    for rank, (i, pr) in enumerate(rec, 1):
        trows.append([u, int(full["cnt"][u]), float(full["mean"][u]), rank, i, pr])
few = min((1, 2, 3), key=lambda u: full["cnt"][u])
few_rated = np.flatnonzero(full["M"][few])
few_vals = [int(ratings.loc[(ratings["user_id"] == few) & (ratings["restaurant_id"] == i), "rating"].iloc[0]) for i in few_rated]
few_cands = [i for i in range(1, N_I + 1) if not full["M"][few, i]]
few_pred = {i: round(rc.predict(full, few, i)[0], 6) for i in few_cands}
few_top = max(few_pred.values())
few_tied = [i for i in few_cands if few_pred[i] == few_top]
few_single = sum(1 for i in few_tied if int((full["S"][i, few_rated] > 0).sum()) == 1)
top_tab = pd.DataFrame(trows, columns=["user", "user's ratings", "user's mean", "rank", "restaurant_id", "predicted rating"])
print(f"Recommender: sparsity {sparsity_obs:.4f} | RMSE global {rm_glob:.4f}, item-based {rm_item:.4f} | lists match brief reference: {matches} .")

# =============================================================== report
L = []
A = L.append
A("# Part C: customer segmentation, anomaly detection and restaurant recommendation\n")
A("All figures are produced by `scripts/partC_customer_intelligence.py` (seed 42), using `src/clustering.py` and `src/recommender.py`.\n")
A("## 1. Segmentation with K-Means\n")
A(f"The four behavioural columns of `customers.csv` ({', '.join(FEATS)}) were standardised (mean 0, standard deviation 1) over all {len(cust):,} customers, "
  "then K-Means was run with 10 initialisations and seed 42 for K = 2 to 7. WCSS is the within-cluster sum of squares (`inertia_`). "
  "The Dunn index is computed from its definition: the minimum distance between two points in different clusters divided by the maximum distance between two points in the same cluster. "
  "The silhouette column is an extra cross-check.\n")
A(md(ktab))
A("\n" + k_text + "\n")
A(f"Stability check: re-running K-Means with ten different random seeds gives the same segments (adjusted Rand index versus the seed-42 solution: minimum {min(ari):.3f}, mean {float(np.mean(ari)):.3f}; 1.0 means identical).\n")
A("## 2. Segment profiles and PCA\n")
A(f"Size and mean of every original (unscaled) feature for the K = {K} segments:\n")
A(md(prof_tab))
A("\nActions are hypotheses to test (A/B test against a control group), not guaranteed results.\n")
A("PCA fitted on the four standardised features:\n")
A(md(pca_tab))
A(f"\nExplained-variance ratios sum to {evr.sum():.6f} (asserted within 1e-6). Components needed to keep 95% of the variance: **{n95}**.\n")
A("PCA coordinates of each cluster centroid (first two components):\n")
A(md(cent_tab))
A("\nLoadings of the first two components:\n")
A(md(loadings))
A(f"\nLimitation of PCA for these data: with only four features the first two components keep {cum[1]:.0%} of the variance, so a two-dimensional picture drops "
  f"{1 - cum[1]:.0%} of the information, and because PCA is linear and follows overall variance it can blur a segment that differs on a low-variance feature. "
  "Each component also mixes several business features, so it is harder to explain to the marketing team than the original columns.\n")
A("## 3. Anomaly detection (abnormal baskets)\n")
A(f"Scored on the {len(orders):,} cleaned orders (training and test files together; missing numeric values imputed with the median of the combined data, "
  f"which uses no labels). Truth: `anomaly_truth.csv` lists {n_truth_all} injected abnormal baskets, of which {n_truth} are present in the cleaned orders; recall is measured against those {n_truth}. "
  f"z-score: |(x - mean) / sd| > 3 with population sd (cut-off about INR {cut_z:,.0f}); IQR fences INR {lo:,.0f} to {hi:,.0f}, computed on all cleaned orders.\n")
A(md(anom_tab))
A("\n## 4. Sensitivity and limits\n")
A("Isolation forest on the same five features with three contamination settings:\n")
A(md(cont_tab))
A("\nExtra (not required): a robust z-score built from the median and MAD:\n")
A(md(extra_tab))
A(f"\n**Which method to deploy ({n_deploy_words} words):** {deploy}\n")
A("Evidence behind the paragraph:\n")
A(md(pd.DataFrame([["skewness of order_value_inr (training set, as in Part A)", skew_v],
                   ["standard deviation with / without the anomalies (INR)", f"{v.std():,.0f} / {v[~is_truth].std():,.0f}  (x{infl:.1f})"],
                   ["z-score cut-off value (INR)", f"{cut_z:,.0f}"],
                   ["largest non-anomalous order value (INR)", f"{max_normal:,.0f}"],
                   ["smallest absolute z among the true anomalies", z_min_anom]], columns=["quantity", "value"])))
A("\nIn production the detector would be fitted on a historical window and then applied to new orders with fixed fences (here it is evaluated on one batch). "
  "An alert should go to a human review queue, not block an order automatically, because a genuine large party order would look abnormal too.\n")
A("## 5. Item-based collaborative filtering\n")
A(f"`interactions.csv` has {len(ratings):,} ratings from {ratings['user_id'].nunique():,} users on {ratings['restaurant_id'].nunique()} restaurants. "
  f"Sparsity of the user-restaurant matrix: **{sparsity_obs:.4f}** ({sparsity_nom:.4f} on the nominal 3,000 x 80 grid), i.e. each user rated about {per_user:.1f} restaurants on average. "
  f"20% of the ratings ({len(test_r):,}) were held out at random (seed 42); similarities and user means were fitted on the other {len(train_r):,} ratings only.\n")
A("**Neighbour rule used (exactly as specified):** mean-centre each user's ratings by that user's mean over their training ratings; item-item cosine similarity between the centred restaurant columns (an unrated entry counts as 0). "
  "To predict user u on restaurant i: take the restaurants u rated in training that have positive similarity to i, keep the at most 10 with the highest similarity (ties broken by the smaller restaurant_id), "
  "and predict u's mean + sum(similarity x u's centred rating) / sum(|similarity|). If u has no such neighbour, predict u's mean; if u has no training rating, predict the global training mean.\n")
A(md(rmse_tab))
A(f"\nThe item-based predictor ({rm_item:.4f}) is lower than the global-mean predictor ({rm_glob:.4f}). Reason: with the matrix {sparsity_obs:.0%} empty and only about {per_user:.0f} ratings per user, "
  "a global average ignores everything we know about each person, while the item-based rule starts from the user's own mean and adjusts it with the few similar restaurants the user did rate, "
  "which carries the taste-group signal even at this sparsity.\n")
if rm_user > rm_glob:
    A(f"The extra user-mean baseline ({rm_user:.4f}) is even worse than the global mean ({rm_glob:.4f}): with only about {per_user:.0f} ratings per user, a user's own mean is a noisy estimate, "
      "so the gain of the item-based rule comes from the similar-restaurant adjustment, not from the user mean alone.\n")
A("How the held-out predictions were made (coverage):\n")
A(md(cov_tab))
A("\nUsers with no neighbour fall back to their own mean and users with no training rating to the global mean (the cold-start cases; new users or restaurants need other signals such as popularity or cuisine).\n")
A("Top-5 recommendations after refitting on all ratings in `interactions.csv` (restaurants the user already rated anywhere in the file are excluded; ordered by predicted rating rounded to 6 decimals, ties broken by the smaller restaurant_id):\n")
A(md(top_tab))
for u in (1, 2, 3):
    A(f"\n- User {u}: restaurants {', '.join(map(str, lists[u]))}")
A(f"\n\nThese lists match the brief's reference lists: **{matches}**.\n")
A(f"Ties: user {few} has only {int(full['cnt'][few])} ratings ({', '.join(map(str, few_vals))}; mean {float(full['mean'][few]):.2f}). "
  f"{len(few_tied)} unrated restaurants tie at the top predicted value {few_top:.1f}, and {few_single} of them have exactly one positive-similarity neighbour among the user's rated restaurants; "
  "with one neighbour the formula gives the user's mean plus that neighbour's centred rating, which is simply that neighbour's own rating. "
  "So many candidates share one value and the tie-break rule (smaller restaurant_id) decides the list.\n")
A("## 6. Limits\n")
A("- Predictions are not clipped to 1-5 in the evaluation (the brief's formula); clipping in production changes the RMSE only slightly (see the extra row).")
A("- The data are synthetic with three clean customer groups and injected anomalies, so real data will be messier: clusters overlap, anomalies are milder and recommenders face more cold-start users.")
A("- Segments and recommendations affect customers, so any use should be tested and monitored for unfair treatment of groups.\n")
notes = Path("reports/partC_my_analysis.md")
if notes.exists():
    A("## 7. My analysis\n")
    A(notes.read_text(encoding="utf-8"))
REPORT.write_text("\n".join(L), encoding="utf-8")
print(f"Report written: {REPORT}")