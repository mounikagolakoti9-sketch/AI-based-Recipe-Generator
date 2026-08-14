# AI Recipe Generator Through Ingredients
# Technologies: Pandas, NumPy, Scikit-learn, Streamlit

import pandas as pd
import numpy as np
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# 1. Load Dataset
# --------------------------------------------------

DATASET_PATH = "Cleaned_Indian_Food_Dataset.csv"

df = pd.read_csv(DATASET_PATH)

# Remove empty rows
df = df.dropna(subset=["Cleaned-Ingredients"])

# Convert ingredients to string
df["Cleaned-Ingredients"] = (
    df["Cleaned-Ingredients"]
    .fillna("")
    .astype(str)
)


# --------------------------------------------------
# 2. TF-IDF Vectorization
# --------------------------------------------------

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english"
)

ingredient_vectors = vectorizer.fit_transform(
    df["Cleaned-Ingredients"]
)


# --------------------------------------------------
# 3. Recipe Recommendation Function
# --------------------------------------------------

def recommend_recipes(user_ingredients, top_n=5):

    # Convert input to lowercase
    user_ingredients = user_ingredients.lower()

    # Convert user input into TF-IDF vector
    user_vector = vectorizer.transform([user_ingredients])

    # Calculate similarity
    similarity_scores = cosine_similarity(
        user_vector,
        ingredient_vectors
    ).flatten()

    # Get top recipe indexes
    top_indices = similarity_scores.argsort()[-top_n:][::-1]

    results = []

    for index in top_indices:

        recipe = df.iloc[index]

        results.append({
            "Recipe": recipe.get(
                "TranslatedRecipeName",
                "Unknown Recipe"
            ),

            "Ingredients": recipe.get(
                "TranslatedIngredients",
                recipe["Cleaned-Ingredients"]
            ),

            "Cooking Time": recipe.get(
                "TotalTimeInMins",
                "Not Available"
            ),

            "Cuisine": recipe.get(
                "Cuisine",
                "Indian"
            ),

            "Instructions": recipe.get(
                "TranslatedInstructions",
                "Not Available"
            ),

            "Similarity": round(
                similarity_scores[index] * 100,
                2
            )
        })

    return results


# --------------------------------------------------
# 4. Streamlit Web Interface
# --------------------------------------------------

st.set_page_config(
    page_title="AI Recipe Generator",
    page_icon="🍛",
    layout="wide"
)

st.title("🍛 AI Smart Recipe Generator")

st.write(
    "Enter the ingredients you have and get "
    "recommended Indian recipes."
)


# --------------------------------------------------
# 5. User Input
# --------------------------------------------------

ingredients = st.text_input(
    "🥕 Enter your ingredients",
    placeholder="Example: tomato, onion, rice, chilli"
)


# Number of recommendations
top_n = st.slider(
    "Number of recipes",
    min_value=1,
    max_value=10,
    value=5
)


# --------------------------------------------------
# 6. Generate Recommendations
# --------------------------------------------------

if st.button("🔍 Find Recipes"):

    if ingredients.strip() == "":
        st.warning(
            "Please enter at least one ingredient."
        )

    else:

        recipes = recommend_recipes(
            ingredients,
            top_n
        )

        st.subheader("🍽️ Recommended Recipes")

        for i, recipe in enumerate(recipes, 1):

            st.markdown(
                f"## {i}. {recipe['Recipe']}"
            )

            st.write(
                f"*Match:* {recipe['Similarity']}%"
            )

            st.write(
                f"*Cooking Time:* "
                f"{recipe['Cooking Time']} minutes"
            )

            st.write(
                f"*Cuisine:* {recipe['Cuisine']}"
            )

            st.write(
                "*Ingredients:*"
            )

            st.write(
                recipe["Ingredients"]
            )

            st.write(
                "*Instructions:*"
            )

            st.write(
                recipe["Instructions"]
            )

            st.divider()
            