# Decision Trees: Controlling Overfitting Through Tree Depth

**Name:** Asher Maqsood  
**Student ID:** 24074681
**Course:** Machine Learning  
**Repository:** https://github.com/asherawan102-ship-it/decision_tree

---

## 📋 Overview

This tutorial provides a comprehensive exploration of **Decision Tree Classification** and demonstrates how the maximum depth parameter controls model complexity and overfitting. Through systematic experimentation on a synthetic loan approval dataset, we show the progression from underfitting (depth 1-2) to optimal performance (depth 8) to overfitting (depth 20+).

**Key Question:** How does maximum tree depth control the bias-variance trade-off in decision tree classification?

---

## 🎯 Learning Objectives

By completing this tutorial, you will understand:

1. How decision trees make predictions through hierarchical questions
2. The impact of max_depth parameter on tree complexity
3. Why shallow trees underfit and deep trees overfit
4. How to interpret decision tree structure and rules
5. Feature importance analysis in tree-based models
6. The importance of pruning for preventing overfitting
7. When to use decision trees vs other classification algorithms

---

## 📂 Files in This Repository

```
ml_assignment/
├── README.md                           # This file
├── decision_trees.ipynb                # Google Colab notebook (full code)
└── images/                             # All visualization outputs
    ├── image_0.png                     # Loan data feature distributions
    ├── image_1.png                     # Accuracy vs depth curve (main result)
    ├── image_2.png                     # Tree structures (depths 1,2,4,10)
    ├── image_3.png                     # Optimal tree detailed view
    ├── image_4.png                     # Feature importance analysis
    ├── image_5.png                     # Confusion matrices (3 depths)
    ├── image_6.png                     # Learning curves
    └── image_7.png                     # Pruning comparison
```

---

## 🔬 Experimental Design

### Dataset: Synthetic Loan Approval

**Dataset Details:**
- **Samples:** 1,000 loan applications
- **Classes:** 2 (Approved, Rejected)
- **Features:** 6 financial and personal attributes
  1. **Credit_Score** (300-850)
  2. **Employment_Years** (0-40 years)
  3. **Existing_Loans** (0-5 loans)
  4. **Income** ($20,000-$150,000)
  5. **Loan_Amount** ($5,000-$500,000)
  6. **Age** (18-70 years)
- **Split:** 70% training (700 samples), 30% testing (300 samples)

**Why Synthetic Loan Data?**
- Realistic scenario everyone understands
- Demonstrates interpretability of decision trees
- Shows clear decision rules (e.g., "If Credit_Score > 569, then...")
- Perfect for teaching tree depth concepts

### Experiments Conducted

1. **Experiment 1:** Depth parameter sweep
   - Tested max_depth from 1 to 20
   - Measured training, test, and cross-validation accuracy
   - Identified underfitting, optimal, and overfitting regions

2. **Experiment 2:** Tree structure visualization
   - Plotted actual decision trees for depths 1, 2, 4, 10
   - Showed progression from simple to complex rules

3. **Experiment 3:** Feature importance analysis
   - Calculated Gini importance for each feature
   - Credit_Score dominates at 27.7%

4. **Experiment 4:** Confusion matrix analysis
   - Examined misclassification patterns for depths 1, 8, 20
   - Identified how depth affects classification errors

5. **Experiment 5:** Learning curves
   - Tested how training set size affects performance
   - Demonstrated convergence behavior for different depths

6. **Experiment 6:** Pruning comparison
   - Compared unpruned tree (depth 15) vs pruned tree (depth 8)
   - Showed overfitting reduction through depth control

---

## 📊 Key Results

### Main Findings

| Depth | Train Acc | Test Acc | CV Score | Leaves | Status | Description |
|-------|-----------|----------|----------|--------|--------|-------------|
| **1** | 66.9% | 69.3% | 68.7% | 2 | ❌ **Underfitting** | Only 1 question, too simple |
| **2** | 73.3% | 72.9% | 72.0% | 4 | ⚠️ **Still underfitting** | 2 questions, not enough |
| **3** | 84.9% | 83.3% | 78.3% | 8 | ✅ **Good** | Getting better |
| **4** | 86.7% | 83.7% | 83.0% | 13 | ✅ **Very good** | Balanced |
| **8** | 95.0% | 80.3% | 83.7% | 66 | ✅ **OPTIMAL** | Best CV score |
| **10** | 96.9% | 81.3% | 82.0% | 83 | ⚠️ **Starting overfit** | Gap widening |
| **15** | 100.0% | 81.0% | 82.0% | 104 | ⚠️ **Overfitting** | Perfect train! |
| **20** | 100.0% | 81.0% | 82.3% | 104 | ❌ **Severe overfit** | Memorizes data |

### Performance Summary

**Optimal Configuration:**
- **Best Depth:** 8
- **Test Accuracy:** 80.3%
- **Cross-Validation Score:** 83.7% (highest!)
- **Number of Leaves:** 66 (reasonable complexity)
- **Train-Test Gap:** 14.7% (acceptable)

**Key Insight:** Depth 8 achieves the best cross-validation score (83.7%) even though deeper trees get perfect training accuracy (100%). This proves that perfect training accuracy does NOT mean better generalization!

---

## 🎨 Visualizations

### 1. Loan Application Dataset: Feature Distributions
![Feature Distributions](images/image_0.png)

**Description:** Six histograms showing how each feature differs between approved (green) and rejected (red) loan applications.

**Key Observations:**
- **Credit_Score:** Clear separation - approved loans have higher scores (mostly 600-800), rejected have lower (mostly 600-700)
- **Employment_Years:** Approved applicants tend to have more employment years (peaks at 25 years)
- **Existing_Loans:** Most people have 2 existing loans; approved slightly fewer
- **Income:** Approved applicants have higher income distribution
- **Loan_Amount:** Both groups have similar loan amount distributions
- **Age:** Fairly balanced across both groups (peak around 45-50)

**Key Insight:** Credit_Score and Employment_Years show the clearest separation between classes, suggesting these will be important features in the tree!

---

### 2. Decision Tree Performance vs Maximum Depth (Main Result)
![Performance Curve](images/image_1.png)

**Description:** The central result showing training accuracy (blue), test accuracy (red), and cross-validation scores (green) across depths 1-20. Three zones are clearly marked:

**Three Distinct Zones:**

**Zone 1: Underfitting (Yellow, Depth 1-2)**
- Training accuracy: 67-73%
- Test accuracy: 69-73%
- Cross-validation: 69-72%
- **Problem:** Tree too shallow, asks too few questions
- **Analogy:** Trying to diagnose patients with only 1-2 yes/no questions

**Zone 2: Sweet Spot (Green, Depth 3-8)**
- Training accuracy: 85-95%
- Test accuracy: 80-83%
- Cross-validation: 78-84% (peaks at depth 8!)
- **Success:** Balanced complexity, captures patterns without memorizing
- **Optimal depth marked at 8** with orange dashed line

**Zone 3: Overfitting (Pink, Depth 10-20)**
- Training accuracy: 97-100% (perfect!)
- Test accuracy: 81% (plateaus, doesn't improve!)
- Cross-validation: 82% (stable but not improving)
- **Problem:** Tree too deep, memorizes training noise
- **Evidence:** Training reaches 100% but test stuck at 81%

**Key Insight:** The 19% gap between training (100%) and test (81%) at depth 20 is the smoking gun for overfitting. The optimal depth 8 minimizes this gap while maximizing CV score!

---

### 3. Decision Tree Structures: From Simple to Complex
![Tree Structures](images/image_2.png)

**Description:** Four actual decision tree diagrams showing the progression of complexity. This is the most unique visualization - you can see the actual decision rules!

**Depth = 1 [UNDERFITTING] (Top-Left):**
- **Structure:** 1 question, 2 leaf nodes
- **Rule:** "If Credit_Score ≤ 569.333, predict Rejected; else Approved"
- **Train Acc:** 66.9% | **Test Acc:** 69.3%
- **Color:** Orange (underfitting)
- **Problem:** Only 1 question can't capture loan complexity

**Depth = 2 [UNDERFITTING] (Top-Right):**
- **Structure:** 3 questions, 4 leaf nodes
- **Rules:** 
  - First: Credit_Score threshold
  - Then: Splits by Existing_Loans
- **Train Acc:** 73.3% | **Test Acc:** 72.9%
- **Color:** Orange (still underfitting)
- **Problem:** 2 questions still too simple

**Depth = 4 [OPTIMAL] (Bottom-Left):**
- **Structure:** More complex tree, 13 leaf nodes
- **Rules:** Multiple conditions combining:
  - Credit_Score thresholds
  - Employment_Years checks
  - Income levels
  - Existing_Loans count
- **Train Acc:** 86.7% | **Test Acc:** 83.7%
- **Color:** Green (optimal zone)
- **Success:** Enough questions to be accurate, not so many to overfit

**Depth = 10 [OVERFITTING] (Bottom-Right):**
- **Structure:** Very complex, 83 leaf nodes
- **Rules:** Extremely specific conditions
- **Train Acc:** 96.9% | **Test Acc:** 81.3%
- **Color:** Red (overfitting)
- **Problem:** So many specific questions it memorizes individual cases

**Key Insight:** Watch the visual progression! The tree goes from "too simple" (1-2 splits) to "just right" (balanced structure) to "too complex" (overwhelmingly detailed). You can literally SEE overfitting happen!

---

### 4. Optimal Decision Tree (Depth = 8) - Detailed View
![Optimal Tree](images/image_3.png)

**Description:** Large, detailed visualization of the optimal tree with depth 8. Shows all 66 leaf nodes and the complete decision path.

**Tree Statistics:**
- **Train Accuracy:** 95.0%
- **Test Accuracy:** 80.3%
- **Number of Leaves:** 66
- **Status:** OPTIMAL (green title)

**How to Read This Tree:**
- **Root node (top):** First question "Credit_Score ≤ 569.333?"
- **Blue boxes:** Predict "Approved"
- **Orange boxes:** Predict "Rejected"
- **Each node shows:**
  - Feature and threshold: e.g., "Credit_Score ≤ 569.333"
  - Gini impurity: Measure of class mixing
  - Samples: Number of training examples
  - Value: [rejected_count, approved_count]
  - Class: Final prediction

**Example Decision Path:**
```
START → Credit_Score > 569? 
  → YES → Employment_Years > 23.7?
    → YES → Existing_Loans ≤ 2.5?
      → YES → APPROVED ✓
```

**Key Insight:** This tree has enough depth to capture complex patterns (66 leaves) but not so much that it overfits. The decision rules are interpretable - you can explain to a loan officer WHY an application was rejected!

---

### 5. Feature Importance in Loan Approval Decision Tree
![Feature Importance](images/image_4.png)

**Description:** Horizontal bar chart showing which features matter most in making loan approval decisions.

**Rankings:**

1. **Credit_Score: 27.7%** (red bar, longest)
   - Most important feature by far
   - Used in many decision nodes
   - Strong predictor of loan repayment ability

2. **Employment_Years: 21.7%** (turquoise)
   - Second most important
   - Indicates job stability
   - Longer employment = more reliable income

3. **Existing_Loans: 21.3%** (blue)
   - Nearly as important as employment
   - Measures debt burden
   - More existing loans = higher risk

4. **Income: 14.8%** (coral)
   - Moderate importance
   - Surprisingly not #1!
   - May correlate with credit score

5. **Loan_Amount: 7.9%** (mint green)
   - Low importance
   - Size of loan matters less than ability to pay

6. **Age: 6.6%** (yellow)
   - Least important
   - Age discrimination avoided
   - Experience captured by employment years

**Key Insight:** The top 3 features (Credit_Score, Employment_Years, Existing_Loans) account for 70.7% of the tree's decision-making! This means loan approval mostly depends on creditworthiness, job stability, and current debt load.

---

### 6. Confusion Matrices: Different Tree Depths
![Confusion Matrices](images/image_5.png)

**Description:** Three confusion matrices showing how classification errors change with tree depth.

**Depth = 1 [UNDERFITTING] (Left - Orange/Brown):**
```
Actual Rejected:  139 correct | 6 false approved
Actual Approved:  86 false rejected | 69 correct
```
- **Accuracy:** 69.3%
- **Problem:** Approves too few (only 69/155 actual approvals caught)
- **Error pattern:** High false rejection rate (86 people)
- **Analysis:** Too conservative, rejects many qualified applicants

**Depth = 8 [OPTIMAL] (Middle - Green):**
```
Actual Rejected:  125 correct | 20 false approved
Actual Approved:  39 false rejected | 116 correct
```
- **Accuracy:** 80.3%
- **Balanced:** Both classes predicted reasonably well
- **Error pattern:** More balanced error distribution
- **Analysis:** Best trade-off between false positives and false negatives

**Depth = 20 [OVERFITTING] (Right - Dark Red):**
```
Actual Rejected:  117 correct | 28 false approved
Actual Approved:  29 false rejected | 126 correct
```
- **Accuracy:** 81.0%
- **Problem:** Only 0.7% better than optimal, but way more complex!
- **Error pattern:** More false approvals (28 vs 20)
- **Analysis:** Complex tree doesn't significantly improve results

**Key Insight:** The optimal depth (8) provides the best balance of accuracy and simplicity. Depth 20 is marginally better (81.0% vs 80.3%) but has 66 leaves vs 104 leaves - not worth the complexity!

---

### 7. Learning Curves: Effect of Training Set Size
![Learning Curves](images/image_6.png)

**Description:** Three panels showing how training and validation accuracy change as training set size increases.

**Depth = 1 [UNDERFITTING] (Left Panel):**
- **Training score (blue):** Starts at 79%, drops to 67%
- **Validation score (red):** Flat around 66%
- **Gap:** Small (both low)
- **Diagnosis:** HIGH BIAS - model too simple
- **Evidence:** More data doesn't help; curves converge at low accuracy
- **Solution:** Increase depth!

**Depth = 8 [OPTIMAL] (Middle Panel):**
- **Training score (blue):** Stays high 96-100%
- **Validation score (red):** Starts low (76%), rises to 83%
- **Gap:** Moderate (~15%)
- **Diagnosis:** BALANCED - good generalization
- **Evidence:** Validation improves with more data
- **Success:** This is what we want - curves converging at high accuracy!

**Depth = 20 [OVERFITTING] (Right Panel):**
- **Training score (blue):** Perfect 100% always
- **Validation score (red):** Flat around 80-82%
- **Gap:** Large (~18-20%) and persistent
- **Diagnosis:** HIGH VARIANCE - memorizes training data
- **Evidence:** Gap doesn't close even with more data
- **Solution:** Reduce depth or prune!

**Key Insight:** Learning curves visually diagnose the problem:
- Converging at LOW accuracy = underfitting (add complexity)
- Converging at HIGH accuracy = optimal (perfect!)
- Large persistent gap = overfitting (reduce complexity)

---

### 8. Tree Pruning: Unpruned vs Pruned (Optimal Depth)
![Pruning Comparison](images/image_7.png)

**Description:** Side-by-side comparison of an unpruned (depth 15) and pruned (depth 8) decision tree.

**UNPRUNED TREE (Left - Red):**
- **Max Depth:** 15 levels deep
- **Number of Leaves:** 104 decision endpoints
- **Train Accuracy:** 1.000 (100% - perfect!)
- **Test Accuracy:** 0.810 (81%)
- **Gap:** 19% (huge!)
- **Status:** OVERFITTING
- **Problem:** Memorizes training examples, doesn't generalize

**PRUNED TREE (Right - Green):**
- **Max Depth:** 8 levels deep (47% reduction!)
- **Number of Leaves:** 66 decision endpoints (37% reduction!)
- **Train Accuracy:** 0.950 (95%)
- **Test Accuracy:** 0.803 (80.3%)
- **Gap:** 14.7% (acceptable)
- **Status:** OPTIMAL
- **Success:** Simpler, more interpretable, nearly same test accuracy

**Pruning Benefits:**
- ✅ **Simpler:** 66 leaves vs 104 leaves (37% fewer)
- ✅ **Shallower:** 8 levels vs 15 levels (47% reduction)
- ✅ **Better generalization:** 14.7% gap vs 19% gap
- ✅ **Nearly same accuracy:** 80.3% vs 81.0% (0.7% difference)
- ✅ **More interpretable:** Fewer rules to explain
- ✅ **Faster predictions:** Shorter decision paths

**Key Insight:** Pruning removes 37% of the tree complexity while losing only 0.7% test accuracy. This is the definition of a better model - simpler yet equally effective!

---

## 🔑 Key Concepts Explained

### 1. How Decision Trees Work

**Algorithm (Simplified):**

1. **Start at root** with all training data
2. **Find best question** to split data (maximize information gain)
3. **Split data** into two groups based on answer
4. **Repeat recursively** for each group until:
   - Maximum depth reached, OR
   - All samples in node have same class, OR
   - No more informative questions possible

**Example Decision Path:**
```
Question 1: Is Credit_Score > 569?
  → NO → REJECT ❌
  → YES → Question 2: Employment_Years > 23.7?
      → NO → Question 3: Income > 50,000?
          → NO → REJECT ❌
          → YES → APPROVE ✓
      → YES → APPROVE ✓
```

**Information Gain (Gini Impurity):**
- Measures "purity" of a node
- Gini = 0: All samples same class (pure)
- Gini = 0.5: 50/50 mix (impure)
- Tree chooses splits that decrease Gini most

### 2. The Max_Depth Parameter

**max_depth controls how many questions the tree can ask:**

**depth=1:** Only 1 question
```
If Credit_Score > 569 → Approved
Else → Rejected
```

**depth=3:** Up to 3 questions
```
If Credit_Score > 569:
    If Employment_Years > 20:
        If Income > 60000:
            → Approved
```

**depth=20:** Up to 20 questions (extremely specific!)
```
If Credit_Score > 569:
    If Employment_Years > 20:
        If Income > 60000:
            If Age > 35:
                If Loan_Amount < 200000:
                    If Existing_Loans < 2:
                        ... 14 more questions ...
                            → Approved
```

**Rule:** Higher depth = More questions = More complexity

### 3. Why Trees Overfit

**Perfect Training Accuracy Trap:**

At depth 20, tree achieves 100% training accuracy by creating extremely specific rules:

```
Rule 47: If Credit_Score=723 AND Employment_Years=15.2 
         AND Income=87,543 AND Age=42 
         AND Loan_Amount=156,789 AND Existing_Loans=1
         → APPROVED
```

**Problem:** This rule perfectly classifies ONE training example, but will NEVER match a new applicant (exact values extremely rare)!

**Solution:** Limit depth to force generalization:
```
Rule 5: If Credit_Score > 700 AND Employment_Years > 10
        → APPROVED (matches many applicants!)
```

### 4. Interpretability: Decision Trees' Superpower

**Unlike "black box" models (neural nets, SVMs), trees are glass box:**

**You can explain ANY prediction:**
```
Application #47 was REJECTED because:
1. Credit_Score (625) < 700 (needs 700+)
2. Existing_Loans (4) > 3 (too many loans)
3. Employment_Years (2.5) < 5 (needs 5+ years)

Recommendation: Improve credit score, pay off loans
```

**Business value:**
- Explain rejections to applicants (legally required!)
- Identify which factors matter most
- Audit for fairness/bias
- Trust the model's decisions

### 5. Gini Impurity vs Entropy

**Two ways to measure node purity:**

**Gini Impurity (used in our code):**
```
Gini = 1 - (p_approved² + p_rejected²)

Example: Node with 60 approved, 40 rejected
Gini = 1 - (0.6² + 0.4²) = 1 - (0.36 + 0.16) = 0.48
```

**Entropy (alternative):**
```
Entropy = -p_approved*log(p_approved) - p_rejected*log(p_rejected)
```

**Both measure same thing (usually give similar trees):**
- Gini: Slightly faster to compute
- Entropy: Slightly more theoretical grounding
- **In practice:** Doesn't matter much!

---

## 📈 Understanding the Results

### The Depth-Complexity Relationship

**Depth 1-2: Underfitting**
- **Problem:** Too few questions, oversimplifies
- **Analogy:** Diagnosing diseases with only "Do you have fever?"
- **Result:** Low training AND test accuracy (both ~70%)
- **Visual:** Tiny tree, barely any branches
- **Fix:** Increase depth!

**Depth 3-8: Sweet Spot**
- **Success:** Enough questions to capture patterns
- **Analogy:** Thorough medical diagnosis (10-15 questions)
- **Result:** Good training (85-95%) and test (80-84%) accuracy
- **Visual:** Balanced tree structure
- **Optimal:** depth=8 has best CV score!

**Depth 10-20: Overfitting**
- **Problem:** Too many questions, memorizes
- **Analogy:** Asking 50 questions per patient (overkill!)
- **Result:** Perfect training (100%), mediocre test (81%)
- **Visual:** Huge, bushy tree
- **Fix:** Reduce depth or prune!

### Why Credit_Score Dominates (27.7%)

**Feature importance isn't just correlation - it's split importance:**

1. **Used in first split (root):** Credit_Score immediately separates data well
2. **Used in many nodes:** Tree asks about credit score multiple times
3. **High information gain:** Splitting on credit score reduces Gini most
4. **Strong predictor:** Credit score summarizes financial responsibility

**Other features important but secondary:**
- Employment_Years: Indicates stability
- Existing_Loans: Measures current debt burden
- Income: Matters but often correlated with credit score

### The Train-Test Gap: Overfitting Indicator

**Watch the gap between training and test accuracy:**

```
Depth 1:  Train=67%,  Test=69%   → Gap=2%  (underfit)
Depth 8:  Train=95%,  Test=80%   → Gap=15% (optimal)
Depth 20: Train=100%, Test=81%   → Gap=19% (overfit)
```

**Rules of thumb:**
- Gap < 5%: Probably underfitting
- Gap 10-15%: Healthy (acceptable variance)
- Gap > 20%: Definitely overfitting!

---

## 🛠️ Practical Guidelines

### Step-by-Step Tree Building Workflow

**Step 1: Start with default tree**
```python
from sklearn.tree import DecisionTreeClassifier

tree = DecisionTreeClassifier(random_state=42)
tree.fit(X_train, y_train)
```

**Step 2: Visualize and evaluate**
```python
from sklearn.tree import plot_tree

plt.figure(figsize=(20, 10))
plot_tree(tree, filled=True, feature_names=features)
plt.show()

print(f"Depth: {tree.get_depth()}")
print(f"Leaves: {tree.get_n_leaves()}")
print(f"Train: {tree.score(X_train, y_train):.3f}")
print(f"Test: {tree.score(X_test, y_test):.3f}")
```

**Step 3: Test different depths**
```python
for depth in [1, 3, 5, 10, 15, 20, None]:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
    tree.fit(X_train, y_train)
    
    train_score = tree.score(X_train, y_train)
    test_score = tree.score(X_test, y_test)
    
    print(f"Depth {depth}: Train={train_score:.3f}, "
          f"Test={test_score:.3f}, Gap={train_score-test_score:.3f}")
```

**Step 4: Use cross-validation**
```python
from sklearn.model_selection import cross_val_score

best_depth = None
best_score = 0

for depth in range(1, 21):
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
    scores = cross_val_score(tree, X_train, y_train, cv=5)
    
    if scores.mean() > best_score:
        best_score = scores.mean()
        best_depth = depth

print(f"Optimal depth: {best_depth} (CV score: {best_score:.3f})")
```

**Step 5: Train final model**
```python
final_tree = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
final_tree.fit(X_train, y_train)

# Evaluate
test_accuracy = final_tree.score(X_test, y_test)
print(f"Final test accuracy: {test_accuracy:.3f}")
```

### Hyperparameter Tuning Guide

**Besides max_depth, consider:**

1. **min_samples_split** (default: 2)
   - Minimum samples required to split a node
   - Higher = simpler tree (less overfitting)
   - Try: 5, 10, 20

2. **min_samples_leaf** (default: 1)
   - Minimum samples required in a leaf
   - Higher = smoother decision boundaries
   - Try: 2, 5, 10

3. **max_leaf_nodes** (default: None)
   - Maximum number of leaf nodes
   - Alternative to max_depth
   - Try: 10, 20, 50

4. **min_impurity_decrease** (default: 0.0)
   - Minimum impurity decrease to split
   - Higher = fewer splits (simpler tree)
   - Try: 0.001, 0.01, 0.1

**Grid search example:**
```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'max_depth': [3, 5, 7, 10, 15],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 5]
}

grid = GridSearchCV(DecisionTreeClassifier(random_state=42), 
                   param_grid, cv=5, scoring='accuracy')
grid.fit(X_train, y_train)

print(f"Best params: {grid.best_params_}")
print(f"Best CV score: {grid.best_score_:.3f}")
```

### When to Use Decision Trees

**✅ Decision Trees Excel When:**
- Need interpretable model (explain predictions)
- Mixed feature types (numerical + categorical)
- Non-linear relationships
- Feature interactions important
- Don't want to scale features
- Quick prototyping needed
- Handling missing values (sklearn can handle)

**❌ Avoid Decision Trees When:**
- Small datasets (< 100 samples) - high variance
- Need best possible accuracy (use Random Forest/XGBoost)
- Linear relationships (use logistic regression)
- High-dimensional sparse data (use linear models)
- Need probability estimates (trees give step functions)

### Common Mistakes to Avoid

❌ **Mistake 1: Not limiting depth**
```python
# BAD - will overfit
tree = DecisionTreeClassifier()  # No max_depth!

# GOOD - control complexity
tree = DecisionTreeClassifier(max_depth=5)
```

❌ **Mistake 2: Trusting training accuracy**
```python
# BAD - train accuracy misleading
train_acc = tree.score(X_train, y_train)  # 100%!
print("Perfect model!")  # No, it's overfit!

# GOOD - always check test/CV
test_acc = tree.score(X_test, y_test)  # 75%
cv_scores = cross_val_score(tree, X, y, cv=5)
print(f"CV score: {cv_scores.mean():.3f}")
```

❌ **Mistake 3: Ignoring class imbalance**
```python
# BAD - ignores imbalanced classes
tree = DecisionTreeClassifier()

# GOOD - handle imbalance
tree = DecisionTreeClassifier(class_weight='balanced')
# Or use SMOTE, or adjust decision threshold
```

❌ **Mistake 4: Not visualizing the tree**
```python
# BAD - train blindly
tree.fit(X_train, y_train)
# Hope it worked?

# GOOD - visualize and inspect
tree.fit(X_train, y_train)
plot_tree(tree, feature_names=features, filled=True)
print(f"Depth: {tree.get_depth()}, Leaves: {tree.get_n_leaves()}")
```

❌ **Mistake 5: Using single tree in production**
```python
# SUBOPTIMAL - single tree high variance
tree = DecisionTreeClassifier(max_depth=10)

# BETTER - use ensemble
from sklearn.ensemble import RandomForestClassifier
forest = RandomForestClassifier(n_estimators=100, max_depth=10)
# Or XGBoost, GradientBoosting, etc.
```

---

## 📚 References

[1] Breiman, L., Friedman, J., Olshen, R., & Stone, C. (1984). *Classification and Regression Trees*. Chapman & Hall/CRC. [The CART algorithm book]

[2] Quinlan, J. R. (1986). Induction of decision trees. *Machine Learning*, 1(1), 81-106. [ID3 algorithm - information gain]

---