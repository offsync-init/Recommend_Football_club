# Football Club Compatibility & Recommendation System

A Neural Network-based football club recommendation system designed to help new football enthusiasts discover and choose a football club that aligns with their personal preferences, interests, and viewing habits.

The project uses **synthetically generated user–club interaction data** to train a deep learning model that estimates the compatibility and relevance between individual users and football clubs.

Rather than recommending clubs based solely on popularity or historical performance, the system attempts to identify clubs that best match an individual's football preferences.

## Project Overview

Choosing a football club to support can be overwhelming for someone new to football. With numerous clubs competing across domestic leagues and European competitions, identifying a club that matches an individual's interests can be difficult.

This project approaches the problem as a **user–club compatibility prediction task**.

The system generates synthetic user profiles and club-related features, establishes compatibility scores between users and clubs, and trains a Neural Network to learn the underlying relationships.

For every user, the model evaluates 20 football clubs and generates an individual compatibility score for each club.

### Core Concept

- One user is evaluated against 20 different football clubs.
- Each user–club combination represents an individual recommendation entry.
- The model predicts a compatibility/relevance score for every combination.
- Clubs are ranked according to their predicted compatibility scores.
- The highest-scoring clubs become the recommended options.

## Methodology

The project follows a structured machine learning pipeline:

1. Synthetic dataset generation.
2. User profile and football club feature engineering.
3. User–club compatibility score generation.
4. Data preprocessing and encoding.
5. Neural Network development.
6. Model regularization and training.
7. Compatibility score prediction.
8. Ranking and recommendation generation.

## Dataset

The dataset is synthetically generated to simulate relationships between football enthusiasts and football clubs.

It contains information describing user preferences and club characteristics, allowing the model to learn patterns associated with user–club compatibility.

### User Features

User-related features represent individual football preferences, potentially including:

- Preferred football competition.
- Domestic versus European football preference.
- Geographical preferences.
- Club characteristics and playing-style preferences.
- Football viewing interests.
- Other preference-related attributes.

### Club Features

Club-related features represent characteristics used to evaluate compatibility with user preferences.

These features allow the model to distinguish between clubs and identify which characteristics align with a particular user's interests.

### User–Club Relationships

The dataset establishes relationships between users and clubs.

Each user is paired with 20 clubs, producing 20 compatibility entries per user.

For example:

| User ID | Club ID | Compatibility |
|---|---|---|
| 1 | Club A | 0.87 |
| 1 | Club B | 0.42 |
| 1 | Club C | 0.73 |
| 1 | Club D | 0.91 |
| ... | ... | ... |
| 1 | Club T | 0.65 |

The compatibility values serve as the target variable during model training.

**Important:** These are synthetic compatibility labels, not real-world user feedback or objectively measured football preferences.

## Neural Network Architecture

A feedforward Neural Network was implemented using TensorFlow and Keras to learn the relationship between user preferences, club characteristics, and compatibility scores.

The model learns non-linear interactions between the input features and predicts a compatibility score for each user–club pair.

### Model Design

The architecture incorporates:

- Input layer to receive processed user and club features.
- Fully connected Dense layers with ReLU activation.
- Dropout regularization to reduce neuron co-dependence.
- L2 regularization to penalize excessively large weights.
- Output layer to generate the predicted compatibility score.

### Preventing Overfitting

Several regularization techniques were incorporated into the training process:

**1. Dropout Regularization**

Dropout randomly deactivates a proportion of neurons during training, encouraging the network to learn more robust representations rather than relying heavily on particular neurons.

**2. L2 Regularization**

L2 regularization penalizes large model weights through an additional loss term, discouraging unnecessarily complex weight configurations.

**3. Early Stopping**

Early stopping monitors validation performance and terminates training when the model stops improving, helping prevent unnecessary training and overfitting.

## Recommendation Process

After training, the model can evaluate a user's compatibility with all available clubs.

The recommendation pipeline follows these steps:

1. Receive or construct the user's preference profile.
2. Process and encode the user features.
3. Combine the user representation with individual club features.
4. Generate 20 user–club input combinations.
5. Pass the combinations through the trained Neural Network.
6. Obtain predicted compatibility scores.
7. Rank clubs in descending order of predicted compatibility.
8. Return the highest-ranked clubs as recommendations.

### Example Output

| Rank | Football Club | Predicted Compatibility |
|---:|---|---:|
| 1 | Club A | 0.94 |
| 2 | Club D | 0.89 |
| 3 | Club C | 0.82 |
| 4 | Club T | 0.76 |
| 5 | Club B | 0.71 |

*Illustrative output; actual predictions depend on the trained model.*

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| Pandas | Dataset manipulation |
| NumPy | Numerical computations |
| Scikit-learn | Data preprocessing |
| TensorFlow | Deep Learning framework |
| Keras | Neural Network implementation |
| Matplotlib | Data visualization |

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd <repository-name>
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

Install the required dependencies:

```bash
pip install numpy pandas scikit-learn tensorflow matplotlib
```

## Running the Project

Execute the notebooks or Python scripts in the appropriate order:

1. Synthetic dataset generation.
2. Exploratory data analysis and preprocessing.
3. Neural Network training.
4. Model evaluation.
5. User–club compatibility prediction.
6. Recommendation ranking.

Refer to the repository structure for the actual implementation and execution order.

## Limitations

Despite implementing a Neural Network-based recommendation approach, the project has several limitations:

- **Synthetic data:** The model learns from artificially generated relationships rather than real-world football supporter behaviour.
- **Synthetic labels:** Predicted compatibility reflects patterns learned from the generated scoring mechanism, not independently verified user preferences.
- **Generalization:** Performance on synthetic data does not establish performance on real football enthusiasts.
- **Cold-start recommendations:** New users can be evaluated using their preference profiles, but the quality of recommendations depends on the representativeness of the synthetic training data.
- **Limited club universe:** Recommendations are restricted to the 20 clubs represented in the current dataset.

## Future Improvements

Potential extensions include:

- Incorporating real football club statistics and characteristics.
- Collecting actual user preferences and feedback.
- Implementing a feedback-driven recommendation mechanism.
- Exploring collaborative filtering and hybrid recommendation approaches.
- Developing a web-based interface for user interaction.
- Integrating a football data API to maintain updated club information.
- Evaluating recommendation quality using real user feedback and ranking metrics such as Precision@K and NDCG@K.

## Project Objective

The primary objective is to explore how Neural Networks can model non-linear relationships between user preferences and item characteristics to generate personalized recommendations.

This project demonstrates the application of synthetic data generation, feature engineering, deep learning, regularization techniques, and recommendation ranking in a practical recommendation-system use case.