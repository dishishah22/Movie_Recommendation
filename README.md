# Movie Recommendation System 🚀

A machine learning-based movie recommendation system built in Python. This project implements both **Content-Based** and **Collaborative Filtering** techniques to provide personalized movie suggestions through an interactive command-line interface (CLI).

This project is a practical demonstration of core data science concepts, including data handling, feature extraction, model building, and data visualization.



## ✨ Features

* **Dual Recommendation Models**:
    * **Content-Based Filtering**: Recommends movies by analyzing their genres. If you like a sci-fi thriller, it will suggest other movies with a similar "content DNA."
    * **Collaborative Filtering**: Suggests movies by finding users with similar tastes based on their past ratings.
* **Interactive CLI**: A simple, user-friendly command-line interface to get recommendations and interact with the system.
* **Data Visualization**: Generates and displays charts on movie data, such as top-rated movies and rating distributions.
* **Customizable & Savable Plots**: Allows for on-the-fly customization of chart dimensions, colors, and titles, with the option to save the visualizations in multiple formats (e.g., `.png`, `.pdf`).

---
## 🔧 How It Works

### 1. Content-Based Filtering
This model works with the features of the movies themselves. Movie genres are converted into a numerical format using a **TF-IDF Vectorizer**, and then **Cosine Similarity** is calculated to find movies with the most similar genre profiles.

### 2. Collaborative Filtering
This model leverages the "wisdom of the crowd" by analyzing user ratings. It uses the **Singular Value Decomposition (SVD)** algorithm to find latent features in the user-rating data and predict what a user might like.

---
## 🛠️ Tech Stack

* **Language**: Python 3
* **Data Handling**: Pandas, NumPy
* **Machine Learning**: Scikit-learn, Scikit-surprise
* **Data Visualization**: Matplotlib

---
## ⚙️ Setup and Installation

Follow these steps to set up and run the project on your local machine.

### Prerequisites
* Python 3.7+
* pip (Python package installer)

### Installation Steps

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/your-username/your-repository-name.git](https://github.com/your-username/your-repository-name.git)
    cd your-repository-name
    ```

2.  **Download the Dataset:**
    * This project uses the "MovieLens Latest Small" dataset. Download it from [this link](https://grouplens.org/datasets/movielens/latest/).
    * Unzip the folder and place `movies.csv` and `ratings.csv` into the root directory of the project.

3.  **Create a Virtual Environment (Recommended):**
    ```bash
    # For Windows
    python -m venv venv
    .\venv\Scripts\activate

    # For macOS/Linux
    python3 -m venv venv
    source venv/bin/activate
    ```

4.  **Install the dependencies:**
    A `requirements.txt` file is included for easy installation.
    ```bash
    pip install -r requirements.txt
    ```

---
## ▶️ How to Run

Once the setup is complete, run the main script from your terminal:

```bash
python recommendation_system.py
