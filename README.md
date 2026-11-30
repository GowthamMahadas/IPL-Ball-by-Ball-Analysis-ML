# 🏏 IPL Data Analysis, Batter Clustering & Score Prediction

An end-to-end Python data analytics and machine learning project built on **260,920 IPL ball-by-ball deliveries** (`deliveries.csv`) in Jupyter Notebook (`IPL_Analysis_Simple-v3.ipynb`).

## What This Project Covers
1. **Data Cleaning:** Fills missing values, standardizes legacy IPL franchise names (e.g., *Delhi Daredevils* → *Delhi Capitals*, *Kings XI Punjab* → *Punjab Kings*, *Royal Challengers Bangalore* → *Royal Challengers Bengaluru*, *Deccan Chargers* → *Sunrisers Hyderabad*), and filters to regular 1st and 2nd innings.
2. **Feature Engineering:** Adds `over_num` (1–20), `match_phase` (*Powerplay 1–6*, *Middle 7–15*, *Death 16–20*), `is_legal_ball`, and `is_bowler_wicket` (excluding run-outs and non-bowler dismissals).
3. **Exploratory Data Analysis (EDA):**
   - Run rate progression across Overs 1–20.
   - Franchise run rates by match phase (for teams with $\ge 50$ matches).
   - Top 10 run-scorers and top 10 wicket-takers alongside common dismissal modes.
4. **Batter Clustering (K-Means):** Groups batters facing $\ge 500$ balls into 4 clusters using scaled **Strike Rate**, **Boundary %**, and **Dot Ball %**.
5. **First-Innings Score Prediction (Linear Regression):** Trains an 80/20 match-split regression model on mid-innings snapshots (`current_score`, `wickets_lost`, `balls_bowled`, `runs_last_5`) and plots **Actual vs. Predicted** 20-over scores on a line chart.

## Key Findings
- **Innings Tempo:** Scoring averages **7.85 RPO** in the Powerplay and **7.79 RPO** in the Middle Overs before rising to **9.96 RPO** in the Death Overs.
- **Phase Leaders ($\ge 50$ matches):** **Sunrisers Hyderabad** leads the Powerplay (**8.00 RPO**), **Punjab Kings** leads the Middle Overs (**7.95 RPO**), and **Royal Challengers Bengaluru** leads the Death Overs (**10.53 RPO**).
- **Top Performers & Dismissals:** **Virat Kohli** leads run-scoring (**8,004 runs**, SR **131.97**), **Yuzvendra Chahal** leads bowler wickets (**205**, economy **7.98**), and **caught** dismissals make up **62.3%** of all wickets.
- **Score Prediction Baseline:** Linear Regression achieves a test **MAE of 13.25 runs** and **$R^2$ of 0.638** overall (with an **MAE of 13.56 runs** at Over 12, where mean predicted runs **163.1** track mean actual runs **163.9**).

## Tech Stack
- **Python** (`pandas`, `numpy`)
- **Visualization** (`matplotlib`, `seaborn`)
- **Machine Learning** (`scikit-learn`: `StandardScaler`, `KMeans`, `LinearRegression`, `train_test_split`, `mean_absolute_error`, `r2_score`)

## Dataset
- **Source:** [Kaggle IPL Complete Dataset](https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset-20082020)
- **File Used:** `deliveries.csv` (260,920 ball-by-ball deliveries across 1,095 matches)

## How to Run
1. Clone the repository and open `IPL_Analysis_Simple-v3.ipynb` in Jupyter Notebook or VS Code.
2. Download `deliveries.csv` from the [Kaggle IPL Complete Dataset]((https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset-20082020)) and place it in the project root directory.
3. Run all cells sequentially from top to bottom.
