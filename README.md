# Machine Learning Applications Using Wine, Chickwts and USArrests Datasets

This Group 4 notebook implements a complete machine learning workflow across three distinct real-world analytical tasks, demonstrating classification, similarity-based recommendation, and clustering techniques.

## 🎯 Objectives

This notebook implements the complete machine learning workflow required for:

1. **Wine Classification** — using PCA, k-Nearest Neighbors (k-NN), and hyperparameter tuning.
2. **Agricultural Feed Recommendation** — using PCA and cosine similarity.
3. **Regional Crime Pattern Analysis** — using K-Means and Gaussian Mixture Models (GMM).

The workflow includes dataset inspection, data preparation, standardization, dimensionality reduction, model development, evaluation, visualization, and interpretation.


## 📂 Datasets

| Dataset | Description |
|---------|-------------|
| `wine.csv` | Chemical measurements of wines with a numeric target representing the wine class. |
| `chickwts.csv` | Chicken weights associated with different feed types. |
| `USArrests.csv` | Four crime-related variables and a State identifier for US states. |

---

## 🛠️ Technologies & Libraries

- **Python 3.x**
- **Jupyter Notebook**
- **pandas** — data manipulation
- **NumPy** — numerical operations
- **scikit-learn** — PCA, k-NN, K-Means, GMM, hyperparameter tuning
- **Matplotlib** / **Seaborn** — data visualisation


## 🔍 Data Preparation Findings

1. The datasets contain **no missing values**, so no missing-value imputation is required.
2. The **wine** dataset contains a numeric wine target representing the wine class. The remaining columns are chemical measurements used as predictors.
3. The **Chickwts** dataset contains a numerical `weight` variable and a categorical `feed` variable. The `rownames` column is an observation identifier rather than a useful predictive feature and is therefore excluded from the recommendation calculation.
4. The **USArrests** dataset contains four numerical crime-related variables and a State identifier. The state name is retained for interpretation and visualization but is not used as a clustering feature.
5. Numerical variables are **standardized** before PCA and distance-based analysis so that variables measured on different scales do not dominate the results.


## 🍷 Part A — Wine Classification

### Approach
The objective is to classify wine according to their chemical properties using a **k-Nearest Neighbors (k-NN)** classifier. Because the wine dataset contains several numerical chemical measurements with different scales, predictors are first **standardized**. **PCA** is then applied to reduce dimensionality while retaining at least **95%** of the information in the standardized data.

### Interpretation
- The optimized k-NN model selected **9 neighbors** with the **Euclidean** distance metric.
- The model achieved approximately **97.22% cross-validation accuracy** during hyperparameter tuning and **100% accuracy** on the held-out test set.
- The classification report shows perfect precision, recall, and F1-score for all three wine classes in this particular test split.
- This indicates that the chemical characteristics represented through the PCA components separated the three wine classes very effectively.


---

## 🐔 Part B — Agricultural Feed Recommendation

### Approach
The agricultural supply company wants to recommend feed products that have similar performance characteristics. The Chickwts dataset contains chicken weights associated with different feed types, with **weight** used as the performance measure.

### Interpretation
- The Chickwts dataset contains only one performance feature — chicken weight — so the recommendation system measures similarity based on weight performance.
- Average weights show that **sunflower** and **casein** feeds produced the highest average chicken weights, while **horsebean** produced the lowest.
- After standardization and PCA, **cosine similarity** is used to compare the feed groups. Feed types with similar positions on the principal component receive higher similarity scores.
- The recommendations are based on observed weight performance in the dataset.

---

## 🚔 Part C — Regional Crime Pattern Analysis (USArrests Clustering)

### Approach
The analysis aims to identify groups of states with similar crime characteristics by selecting key crime-related variables, standardizing the data, applying PCA for dimensionality reduction, determining the optimal number of clusters for both **K-Means** and **GMM**, and comparing the results.

### Interpretation
- **Assault, Rape, and Murder** were selected as the three most relevant crime variables based on their relationships with the other crime variables.
- PCA reduced these three variables to **two components** while retaining approximately **93.89%** of the variance.
- **K-Means** was evaluated using the **elbow method**, and a **three-cluster** solution was selected for practical interpretation.
- **GMM** was evaluated using **BIC**, with **two components** producing the lowest BIC.

The two clustering approaches provide complementary views of regional crime patterns:

1. **K-Means** provides hard cluster assignments.
2. **GMM** provides probabilistic (soft) assignments.

Overall, states can be grouped based on similar crime patterns, and both K-Means and GMM provide useful but slightly different perspectives on those patterns.

---

## 🏁 Final Conclusion

- **Wine classification:** PCA and hyperparameter-tuned k-NN produced strong classification performance.
- **Feed recommendation:** PCA and cosine similarity provided a way of identifying feeds with similar observed performance patterns.
- **Regional crime analysis:** Feature selection, PCA, K-Means, and Gaussian Mixture Models revealed different approaches to identifying groups of states with similar crime characteristics.

The analysis demonstrates that the **choice of machine learning technique should depend on the business objective**:
- **Classification** is appropriate when known target classes exist.
- **Similarity methods** are useful when recommending comparable observations.
- **Clustering** is appropriate when natural groups need to be discovered without predefined labels.

---

## 🚀 Installation & Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/Danielchirchir2026/Summative_Lab_DataVine_Analytics_Group_4.git
   cd Summative_Lab_DataVine_Analytics_Group_4
   ```

2. **(Optional) Create a virtual environment**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install the required libraries**
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn jupyter
   ```

---

## ▶️ How to Run

1. Launch Jupyter Notebook:
   ```bash
   jupyter notebook
   ```
2. Open **`Group-4_DataVine_Analytics_Summative_Lab.ipynb`**.
3. Run the cells in order (**Kernel → Restart & Run All**) to reproduce the full analysis.

---

## 🗂️ Project Structure

```
Summative_Lab_DataVine_Analytics_Group_4/
│
├── Group-4_DataVine_Analytics_Summative_Lab.ipynb   # Main analysis notebook
├── wine.csv                                         # Wine classification dataset
├── chickwts.csv                                     # Feed recommendation dataset
├── USArrests.csv                                    # Crime pattern dataset
└── README.md                                        # Project documentation
```

---

## 👥 Team — Group 4 (DataVine Analytics)

| Name | GitHub Username |
|------|-----------------|
| Daniel Chirchir | [@Danielchirchir2026](https://github.com/Danielchirchir2026) |
| Livingstone Talel | @limotalel |
| Patrick Patex | @patrick14837 |
| Daniel Tabut| @Kiprodan-dkt |

---


